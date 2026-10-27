// Protocol-v2 session serving for a tensor-parallel model (2 or 4 ranks),
// shared by the DeepSeek-V4-0731 harness and the DeepSeek-V4.1 server. One
// persistent ModelSession per rank carries the logical slots of a
// model-specific state store (`States`, e.g. deepseek_v4_state::SessionStates:
// slot selection, reset, checkpoints, exact rollback). Rank 0 serves the
// JSON-lines protocol (SessionEngine in session_backend_service.hpp) and sends
// every state change to every follower over a ControlLink (SessionStar,
// LoopbackLink) before applying it locally; each follower replays the same
// calls (follow()) so all ranks stay in collective lockstep, and checks that
// it produced the same token (greedy or sampled) and position. Every reply
// (bank hello, joint READY/completion, command completion) is read from and
// checked for each follower; health replies combine to the most constrained
// host. A sampled step carries the sampling parameters (three words), so the
// followers draw with the same parameters from bit-identical logits.
//
// States must provide (see v4_session_state.hpp): fork(t, s, p), slot_count(), capacity(s),
// active(), select(s), reset(s, full), best(s, p), restore(p),
// wanted(p) -> std::optional<Kind>, next_boundary(from, to), checkpoint(Kind),
// hint(s, p, Kind), lost(s), exact_rollback(), and the describe() statistics
// (checkpoint_bytes, checkpoint_limit, interval, aux_bytes, scratch_bytes).
#pragma once

#include "memory_guard.hpp"
#include "session_backend_service.hpp"
#include "cursor_backend_service.hpp"
#include "adaptive_spec.hpp"
#include "speculation.hpp"
#include "tp2_link.hpp"
#include "resident_protocol.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace mirage::tp2_serving {

enum class SessionStdioMode { serial_v2, cursor_v3, cursor_v4 };

// Checkpoint kinds on the link (the state store's enum values).
inline constexpr std::int64_t checkpoint_turn = 1, checkpoint_shared_prefix = 2;

// The DSpark drafter's view of one committed row set (ReplicaHooks::draft;
// docs/plans/deepseek-v41-dspark-drafter.md §5.1): the rows at positions
// [anchor - rows + 1, anchor] of `slot` were just committed (the model clamps
// rows to its window and takes the last ones). `token` is the token the target
// drew at the anchor (the next input) when `want`; otherwise the token fed at
// the anchor, a stand-in: only the window update matters then and the drafts
// are discarded. The reply holds the drafts for anchor + 2, anchor + 3, ... and
// their confidence logits c_i (for drafts[i]); count 0 = no drafts.
// `sampling` (V2 coupled drafts, bank feature dspark_coupled): the sampling words
// of the request whose token `token` is (the words of the RUN / VERIFY frame that
// drew it, so every rank passes the same ones); the drafter then draws drafts[i]
// with the target's sampling rule at position anchor + 2 + i. nullopt: greedy
// drafts (a greedy request, want == false, or the feature not negotiated).
// D2: 16 (the verify span's rows): a draft step may return up to 15 drafts,
// the verify's token row plus the drafts fill one span, and one VERIFY frame
// carries them (resident_protocol::max_verify_rows); the k rule never asks for
// more (DsparkSchedule::max_k).
inline constexpr std::size_t max_draft_rows = 16;
static_assert(DsparkSchedule::max_k + 1 <= max_draft_rows);
static_assert(DsparkSchedule::max_k + 1 <= resident_protocol::max_verify_rows);
struct ReplicaDraftRequest final {
  std::size_t slot{};
  std::uint64_t anchor{};
  std::int64_t token{};
  std::size_t rows{};
  bool want{};
  std::optional<SamplingWords> sampling{};
};
struct ReplicaDraft final {
  std::size_t count{};
  std::array<std::int64_t, max_draft_rows> drafts{};
  std::array<float, max_draft_rows> confidence{};
};

// The running request's stop rule as the engine states it before a run that
// wants a token (SlotModel::set_stop_rule): from that run's result on at most
// `remaining` more results are consumed, none after the first in `eos`. The
// default consumes everything (no stop known).
struct DecodeReach final {
  std::span<const std::int64_t> eos{};
  std::size_t remaining{std::numeric_limits<std::size_t>::max()};
};

// J1 (docs/plans/deepseek-v41-dspark-drafter.md, J1): one bank's rows of a joint
// verify (ReplicaHooks::joint_verify): `inputs` = [t, d_1 .. d_k] at the
// bank's session position `position` (k >= 0), drawn with `sampling`
// (nullopt: greedy) at positions position + j + 1.
struct ReplicaJointVerifyBank final {
  std::size_t slot{};
  std::uint64_t position{};
  std::span<const std::int64_t> inputs;
  std::optional<SamplingWords> sampling;
};

struct ReplicaHooks final {
  // Pipeline opt-in: one reply after the follower's complete local + remote
  // work, owned exclusively by complete_bank(). Requires resident four-bank
  // snapshots and a fail-stop callback; legacy protocols remain unchanged.
  bool require_command_completion{false};
  std::function<void()> command_abort;
  // Memory Rule H4 observation after a slot's run (this rank's MemAvailable
  // and one health round trip of the link): every multi-token run, and every
  // Nth single-token step (1: every step; the V4.1 TP group uses 16, so a
  // peer's cancel is seen at most 16 tokens later while the guards' own
  // 200 ms sampling covers each host). Per token the round trip sits on rank
  // 0's critical path.
  std::uint32_t health_observe_every{1};
  // The cursor service runs a yielded decode cursor one step ahead while the
  // frontend turns around (SessionBackendInfo::run_ahead_decode).
  bool run_ahead_decode{false};
  // D3 (cursor stdio): tokens per advance the cursor service offers the frontend
  // (SessionBackendInfo::max_output_tokens; 0 = one per advance, the default).
  std::size_t cursor_max_output_tokens{0};
  std::function<MemoryGuard::Snapshot()> memory_snapshot;
  std::function<model_service::JointDecodeResult(std::span<const ReplicaJointRow>)> joint_step;
  std::function<void()> joint_abort;
  std::size_t max_joint_rows{0};
  // Opt-in resident bank. Omitted hooks retain the legacy wire protocol.
  std::function<ReplicaStateSnapshot(std::size_t)> state_snapshot;
  // The session position and whether its last step failed (the runtime then
  // requires a full reset).
  std::function<std::uint64_t()> position;
  std::function<bool()> poisoned;
  // One forward of `token` at the session position. Returns the greedy token
  // when want_token, else -1 (the model may then skip terminal output work).
  std::function<std::int64_t(std::int64_t token, bool want_token)> step;
  // One state-only prefill chunk of 2..max_run_tokens tokens (empty: the
  // model runs one token per forward).
  std::function<void(std::span<const std::int64_t> tokens)> chunk;
  std::size_t max_run_tokens{1};
  // Draw from the last step's logits at the (already advanced) position
  // (empty: greedy only).
  std::function<std::int64_t(const SamplingWords& words, std::uint64_t position)> draw;
  // The frontend's sampling parameters as words (empty or nullopt: greedy).
  std::function<std::optional<SamplingWords>(const model_service::SamplingParams&)> encode;
  // Optional layer-major prefill of a multi-token prompt body (the prompt
  // without its last token, which stays an ordinary step) at the session
  // position P, run identically on both ranks (session_prefill).
  // `checkpoints` are the (position, kind) pairs the state store wants in
  // (P, P + tokens.size()] (one wanted at P is taken before the hook); the
  // hook captures and registers them. The Engram look-back context before P
  // is the model's own state (state.engram.token_cache). With the hook,
  // max_run_tokens is the prefill capacity.
  std::function<void(std::span<const std::int64_t> tokens,
                     std::span<const std::pair<std::uint64_t, std::int64_t>> checkpoints)>
      prefill;
  // Speculative verify (optional; docs/plans/deepseek-v41-speculative-decode.md
  // §8.1). verify: one forward of `inputs` (2 .. max_verify_rows rows: the next
  // input, then draft tokens) at the session position; its rows stay
  // provisional (the position is then start + rows). Returns the tokens drawn
  // from rows 0 .. J-1, J >= 1 the rows both ranks computed exactly (row 0
  // always), each the token step() + draw() return at that row's position
  // (sampling words as for draw(); nullopt: greedy). commit: keep rows 0 ..
  // accepted-1 of that verify (position = start + accepted), drop the rest.
  std::function<std::vector<std::int64_t>(std::span<const std::int64_t> inputs,
                                          const std::optional<SamplingWords>& sampling)>
      verify;
  std::function<void(std::size_t accepted)> commit;
  std::size_t max_verify_rows{0};  // < 2: no speculation
  // Optional: exactly once after each successful verify on BOTH ranks,
  // (accepted bound before caller stop/truncation, verify rows, first draft hit).
  // Inputs must be rank-invariant; AdaptiveSpec uses them for k / SPEC_FAULT.
  std::function<void(std::size_t accepted, std::size_t rows, bool draft_hit)> on_verify_stats;
  // The DSpark drafter (optional; all four or none; needs verify/commit). Every
  // rank runs them on the frames rank 0 flags with session_draft and on the
  // paired state operations, so its drafter state follows the target's.
  // draft: the draft step over a committed row set (ReplicaDraftRequest).
  std::function<ReplicaDraft(const ReplicaDraftRequest&)> draft;
  // Positions >= `position` leave `slot`'s window (truncate, rollback; 0 empties it).
  std::function<void(std::size_t slot, std::uint64_t position)> draft_truncate;
  // `to` takes `from`'s window below `position` (fork; 0 empties it).
  std::function<void(std::size_t from, std::size_t to, std::uint64_t position)> draft_fork;
  // `slot`'s window empties (reset).
  std::function<void(std::size_t slot)> draft_clear;
  // M14 (MIRAGE_V41_FOLLOWER_AHEAD=1; optional, needs the four draft hooks):
  // the draft step of a DSpark verify runs on every rank right after the
  // verify, over its `bound` accepted rows, instead of after rank 0's COMMIT
  // (followers then never wait for that frame before the drafter's
  // collectives). Advertised as the bank feature draft_ahead; every rank must
  // agree (the hello). A COMMIT keeping fewer rows (a stop, cancel, switch,
  // truncate, sampling change, close) undoes it: draft_save(slot, first, rows)
  // runs before the early step and keeps what a draft step over positions
  // [first, first + rows) of `slot` overwrites in the drafter state (ring rows
  // and slot map entries); draft_restore(slot) puts it back exactly (then the
  // draft step over the kept rows runs as without the flag).
  bool draft_ahead{false};
  // V2 (MIRAGE_V41_DSPARK_COUPLED=1; optional, needs the four draft hooks and
  // draw): a sampled request's draft steps get its sampling words
  // (ReplicaDraftRequest::sampling), so the drafter draws coupled drafts.
  // Advertised as the bank feature dspark_coupled; every rank must agree (the
  // hello), since a coupled Markov step runs other collectives than a greedy one.
  bool draft_coupled{false};
  std::function<void(std::size_t slot, std::uint64_t first, std::size_t rows)> draft_save;
  // V4b (rank 0 only, optional, wire-free): the slot's next verify inputs as
  // far as they are known once a draft step produced drafts: `tokens` =
  // [the token fed at `position`, d_1 .. d_k] (k = every draft, capped at
  // max_verify_rows - 1). The serve warms the Engram row cache with them
  // (MIRAGE_V41_ENGRAM_WARM); whatever the next step feeds, it submits its own
  // rows as before, so this never changes a result.
  std::function<void(std::uint64_t position, std::span<const std::int64_t> tokens)> warm;
  std::function<void(std::size_t slot)> draft_restore;
  // G1 (MIRAGE_V41_GO_WORD=1; optional, needs draft_ahead; docs/plans/
  // deepseek-v41-g1-go-word.md): after every DSpark VERIFY rank 0 broadcasts
  // one word over the TP collective (word_begin(word) enqueues the broadcast on
  // every rank: rank 0's word, the followers pass 0 and receive); word_ready()
  // polls it on a follower (nullopt until it landed; never blocks). The word
  // says whether rank 0's next frame is the predicted verify of the same slot,
  // and its k; the followers then run that verify from their own drafts before
  // the frame and check the frame afterwards. Advertised as the bank feature
  // go_word; every rank must agree (the hello).
  bool go_word{false};
  // G1 diagnostics (MIRAGE_V41_G1_TRACE=<dir>; empty: off): every rank appends
  // one line per frame it sends (rank 0) or handles (followers), per word and
  // per go run, with the bank sequence and the positions (64 MB cap).
  std::string trace_path;
  std::function<void(std::int64_t word)> word_begin;
  std::function<std::optional<std::int64_t>()> word_ready;
  // J1 (MIRAGE_V41_JOINT_VERIFY=2|3; optional, both or none, needs the DSpark
  // drafter hooks and a resident bank; advertised as the bank feature
  // joint_verify, which every rank must agree on): joint_verify runs ONE
  // verify forward over the rows of 2.. banks (at most max_verify_rows rows in
  // all), each bank's rows provisional at its own position (the bank's
  // position is then position + rows), and returns per bank the tokens drawn
  // from its rows 0 .. J_b - 1 (J_b >= 1, as verify); the active bank is not
  // changed. joint_commit: bank b (the last joint_verify's order) keeps rows
  // 0 .. kept[b] - 1 (position + kept[b]), the rest are dropped.
  std::function<std::vector<std::vector<std::int64_t>>(std::span<const ReplicaJointVerifyBank>)> joint_verify;
  std::function<void(std::span<const std::size_t> kept)> joint_commit;
  // Model-defined commands (session_model): rank 0 calls
  // SessionReplica::send_model and acts locally; rank 1 runs `extension` with
  // the assembled command.
  std::function<void(const Command& command)> extension;
  // Error/log prefix ("V4", "V4.1").
  std::string label{"TP2"};
};

template <class States>
class SessionReplica final {
 public:
  using Kind = typename std::decay_t<decltype(std::declval<States&>().wanted(0))>::value_type;

  // `link`: rank 0's link to the followers (null on a follower and on a single rank).
  SessionReplica(States& states, ControlLink* link, ReplicaHooks hooks)
      : states_(states), link_(link), hooks_(std::move(hooks)), drafts_(states.slot_count()),
        ahead_(states.slot_count()), activity_(states.slot_count()), live_(states.slot_count()) {
    require(static_cast<bool>(hooks_.position) && static_cast<bool>(hooks_.poisoned) &&
                static_cast<bool>(hooks_.step) && hooks_.max_run_tokens >= 1 &&
                (hooks_.max_run_tokens == 1 || static_cast<bool>(hooks_.chunk) ||
                 static_cast<bool>(hooks_.prefill)),
            "session replica hooks differ");
    const auto draft_hooks = static_cast<int>(static_cast<bool>(hooks_.draft)) +
                             static_cast<int>(static_cast<bool>(hooks_.draft_truncate)) +
                             static_cast<int>(static_cast<bool>(hooks_.draft_fork)) +
                             static_cast<int>(static_cast<bool>(hooks_.draft_clear));
    require(draft_hooks == 0 || (draft_hooks == 4 && can_speculate() && hooks_.state_snapshot),
            "DSpark drafter hooks require all four, the verify path and a resident bank");
    // D2: a verify span's rows must fit one VERIFY frame (the wire bound) and
    // the resident frame's committed-rows bound (max_run_tokens).
    require(hooks_.max_verify_rows <= resident_protocol::max_verify_rows,
            "the verify span exceeds the wire's row bound (resident_protocol::max_verify_rows)");
    require(!hooks_.state_snapshot || !can_speculate() || hooks_.max_verify_rows <= hooks_.max_run_tokens,
            "the verify span exceeds the resident frame's committed-rows bound (max_run_tokens)");
    require(static_cast<bool>(hooks_.draft_save) == static_cast<bool>(hooks_.draft_restore) &&
                (!hooks_.draft_save || draft_hooks == 4) &&
                (!hooks_.draft_ahead || static_cast<bool>(hooks_.draft_save)),
            "DSpark early draft steps need the draft hooks and draft_save/draft_restore");
    require(!hooks_.draft_coupled || (draft_hooks == 4 && static_cast<bool>(hooks_.draw)),
            "DSpark coupled drafts need the draft hooks and the sampler (draw)");
    require(!hooks_.go_word || (hooks_.draft_ahead && static_cast<bool>(hooks_.word_begin) &&
                                static_cast<bool>(hooks_.word_ready) && hooks_.max_joint_rows == 0),
            "G1 go word needs draft_ahead, the word hooks and no joint decode");
    require(static_cast<bool>(hooks_.joint_verify) == static_cast<bool>(hooks_.joint_commit) &&
                (!hooks_.joint_verify || (draft_hooks == 4 && hooks_.state_snapshot)),
            "J1 joint verify hooks need both, the DSpark drafter hooks and a resident bank");
    if (hooks_.require_command_completion)
      // TP2 x PP2: four banks; TP4 pipeline stages (module A2): 1..4 banks.
      require(hooks_.state_snapshot && hooks_.command_abort && states_.slot_count() >= 1 && states_.slot_count() <= 4 &&
                  !hooks_.max_joint_rows && !hooks_.verify && !hooks_.commit && !hooks_.draft,
              "command completion requires four resident banks and scalar execution");
    if (hooks_.max_joint_rows || hooks_.joint_step || hooks_.joint_abort)
      require(hooks_.state_snapshot && hooks_.joint_step && hooks_.joint_abort &&
                  hooks_.max_joint_rows >= 2 && hooks_.max_joint_rows <= 8,
              "joint replica hooks differ");
  }

  ~SessionReplica() {
    if (trace_ != nullptr) std::fclose(trace_);
  }
  SessionReplica(const SessionReplica&) = delete;
  SessionReplica& operator=(const SessionReplica&) = delete;

  [[nodiscard]] States& states() noexcept { return states_; }
  [[nodiscard]] const States& states() const noexcept { return states_; }
  [[nodiscard]] std::uint64_t position() const { return hooks_.position(); }
  [[nodiscard]] std::uint64_t steps() const noexcept { return steps_; }
  [[nodiscard]] bool can_sample() const noexcept { return static_cast<bool>(hooks_.draw); }
  [[nodiscard]] bool can_speculate() const noexcept {
    // Resident banks may speculate when verify/commit hooks are present; the
    // bank hello advertises resident_protocol::speculate (see initial_bank).
    return hooks_.max_verify_rows >= 2 && static_cast<bool>(hooks_.verify) &&
           static_cast<bool>(hooks_.commit);
  }
  // Speculation counters (both ranks): verify forwards, rows run, rows kept; rows
  // the hook returned (usable: rows >= 1 hit resident-only Experts), and
  // verifies whose first drafted input equals t_0 (drafter right about row 1).
  [[nodiscard]] std::uint64_t verifies() const noexcept { return verifies_; }
  [[nodiscard]] std::uint64_t verify_rows() const noexcept { return verify_rows_; }
  [[nodiscard]] std::uint64_t kept_rows() const noexcept { return kept_rows_; }
  [[nodiscard]] std::uint64_t usable_rows() const noexcept { return usable_rows_; }
  [[nodiscard]] std::uint64_t draft_hits() const noexcept { return draft_hits_; }
  [[nodiscard]] const ReplicaHooks& hooks() const noexcept { return hooks_; }
  // DSpark (docs/plans/deepseek-v41-dspark-drafter.md §5): this rank holds the
  // drafter; the negotiated bank says every rank does (feature bit dspark); rank
  // 0 turned drafting on (enable_dspark after negotiate()).
  [[nodiscard]] bool can_draft() const noexcept {
    return static_cast<bool>(hooks_.draft) && static_cast<bool>(hooks_.draft_truncate) &&
           static_cast<bool>(hooks_.draft_fork) && static_cast<bool>(hooks_.draft_clear);
  }
  [[nodiscard]] bool dspark_available() const noexcept {
    return bank_ && (bank_->features & resident_protocol::dspark) != 0 && can_draft();
  }
  [[nodiscard]] bool dspark_enabled() const noexcept { return dspark_on_; }
  // M14: every rank runs a DSpark verify's draft step right after the verify
  // (the negotiated bank's feature draft_ahead; ReplicaHooks::draft_ahead).
  [[nodiscard]] bool draft_ahead() const noexcept {
    return dspark_available() && (bank_->features & resident_protocol::draft_ahead) != 0 &&
           static_cast<bool>(hooks_.draft_save);
  }
  // V2: a sampled request's draft steps draw coupled drafts (the negotiated
  // bank's feature dspark_coupled; ReplicaHooks::draft_coupled).
  [[nodiscard]] bool draft_coupled() const noexcept {
    return dspark_available() && (bank_->features & resident_protocol::dspark_coupled) != 0 &&
           hooks_.draft_coupled;
  }
  // G1: rank 0 broadcasts the next verify's go word and the followers run that
  // verify from it (the negotiated bank's feature go_word; ReplicaHooks::go_word).
  [[nodiscard]] bool go_word() const noexcept {
    return draft_ahead() && (bank_->features & resident_protocol::go_word) != 0 && hooks_.go_word &&
           static_cast<bool>(hooks_.word_begin) && static_cast<bool>(hooks_.word_ready);
  }
  // Rank 0: go / no-go words issued. Followers: verifies run from a go word,
  // frames that arrived while waiting for the word.
  [[nodiscard]] std::uint64_t go_words() const noexcept { return go_words_; }
  [[nodiscard]] std::uint64_t nogo_words() const noexcept { return nogo_words_; }
  [[nodiscard]] std::uint64_t word_runs() const noexcept { return word_runs_; }
  [[nodiscard]] std::uint64_t held_frames() const noexcept { return held_frames_; }
  // Rank 0 (ReplicaSlotModel::end_request): the slot's request ended, so the
  // predicted verify cannot follow: the armed word is settled as no-go now
  // (after any deferred draft step), not when the next request's frames come.
  void end_request(std::size_t slot) noexcept {
    end_decode(slot);
    if (!armed_ || armed_->slot != slot) return;
    try {
      flush_deferred();
      issue_word(0);
    } catch (...) {
      word_failed_ = true;
    }
  }
  // Early draft steps run, and those a shorter COMMIT undid (restore + redraft).
  [[nodiscard]] std::uint64_t early_drafts() const noexcept { return early_drafts_; }
  [[nodiscard]] std::uint64_t redrafts() const noexcept { return redrafts_; }
  // V4b (rank 0, MIRAGE_V41_DRAFT_DEFER): a DSpark verify on a draft_ahead
  // bank returns t_0 before its early draft step; the step runs at the next
  // replica call (every public entry flushes first) or flush_deferred(), which
  // the cursor service calls right after writing a command's events. The
  // frontend's turnaround of t_0 then overlaps the draft step. The followers
  // run their early step at once (M14) and wait in its collectives; the wire
  // and every result are unchanged. Needs a caller that flushes after each
  // write (serve_leader's cursor modes), else a follower would wait until the
  // next command.
  void set_defer_draft(bool on) noexcept { defer_draft_ = on; }
  [[nodiscard]] bool defer_draft() const noexcept { return defer_draft_; }
  [[nodiscard]] bool draft_deferred() const noexcept { return deferred_; }
  [[nodiscard]] std::uint64_t deferred_drafts() const noexcept { return deferred_drafts_; }
  void flush_deferred() {
    if (!deferred_) return;
    deferred_ = false;  // before the step: a failure must not re-run it
    draft_early();
    if (pending_ && pending_->early) warm_next(pending_->early->drafts);
  }
  [[nodiscard]] std::uint64_t warmed() const noexcept { return warmed_; }
  // V2: draft steps that received sampling words (coupled drafts).
  [[nodiscard]] std::uint64_t coupled_drafts() const noexcept { return coupled_drafts_; }
  // Rank 0, after negotiate(): from now on every RUN / PREFILL / COMMIT carries
  // session_draft (every rank runs the draft step over the committed rows) and
  // dspark_inputs() offers the drafts; fails closed unless every rank
  // advertised the drafter and the verify path.
  void enable_dspark(const DsparkScheduleConfig& config) {
    require(bank_.has_value(), "DSpark needs a negotiated resident bank");
    require(dspark_available() && can_speculate(),
            "DSpark needs the drafter and the verify path on every rank (feature bit dspark)");
    require(!dspark_on_, "DSpark already enabled");
    schedule_.emplace(config);
    dspark_on_ = true;
  }
  [[nodiscard]] const DsparkSchedule* dspark_schedule() const noexcept {
    return schedule_ ? &*schedule_ : nullptr;
  }
  [[nodiscard]] std::uint64_t dspark_verifies() const noexcept { return dspark_verifies_; }
  [[nodiscard]] std::uint64_t dspark_kept() const noexcept { return dspark_kept_; }
  [[nodiscard]] std::array<std::uint64_t, DsparkSchedule::max_k + 1> dspark_k_histogram() const noexcept {
    return dspark_k_hist_;
  }
  // DSpark counters: verifies drafted by DSpark, committed tokens per such
  // verify, the chosen k histogram (k = 0: the drafts were not worth a verify),
  // per draft position the agreement of d_j with t_{j-1} (tested until the
  // first mismatch), and the T(k) estimates (rank 0).
  void describe_dspark(std::ostream& out) const {
    out << "dspark_verifies=" << dspark_verifies_ << " dspark_kept=" << dspark_kept_ << " tokens_per_verify="
        << (dspark_verifies_ ? static_cast<double>(dspark_kept_) / static_cast<double>(dspark_verifies_) : 0.0)
        << " k_hist=[";
    for (std::size_t k = 0; k < dspark_k_hist_.size(); ++k) out << (k ? "," : "") << dspark_k_hist_[k];
    out << "] agree=[";
    for (std::size_t j = 1; j <= DsparkSchedule::max_k; ++j)
      out << (j > 1 ? "," : "") << dspark_agree_[j] << '/' << dspark_tested_[j];
    out << "] carries=" << carries_ << " carried_rows=" << carried_rows_ << " settles=" << settles_
        << " early_drafts=" << early_drafts_ << " redrafts=" << redrafts_
        << " concurrent_caps=" << concurrent_caps_ << " coupled_drafts=" << coupled_drafts_;
    if (deferred_drafts_ != 0 || warmed_ != 0)
      out << " deferred_drafts=" << deferred_drafts_ << " engram_warms=" << warmed_;
    if (chain_tested_ != 0)
      out << " chain=" << chain_shape_ << '/' << chain_tested_ << " chain_k=" << chain_k_;
    if (go_words_ != 0 || nogo_words_ != 0) out << " go_words=" << go_words_ << '/' << go_words_ + nogo_words_;
    if (word_runs_ != 0 || held_frames_ != 0) out << " word_runs=" << word_runs_ << " held_frames=" << held_frames_;
    if (joint_verifies_ != 0 || joint_banks_ != 0)
      out << " joint_verifies=" << joint_verifies_ << " joint_banks=" << joint_bank_count_
          << " joint_rows=" << joint_rows_ << " joint_passenger_kept=" << joint_passenger_kept_
          << " joint_ms=" << (joint_verifies_ ? joint_ms_ / static_cast<double>(joint_verifies_) : 0.0);
    if (schedule_) { out << ' '; schedule_->describe(out); }
  }
  // Rank 0: a pending verify of one slot keeps every row its request will
  // consume (DecodeReach) when another slot's work commits it, instead of only
  // the rows served so far; the slot model serves the rest without a forward
  // (take_pending) or settles them (settle). Off: every switch commits the
  // served rows (the behaviour before M9c). Default on.
  void set_carry(bool on) noexcept { carry_ = on; }
  [[nodiscard]] bool carry() const noexcept { return carry_; }
  // Carried rows of `slot` the engine has not consumed yet (0: in sync).
  [[nodiscard]] std::size_t carried(std::size_t slot) const {
    const auto& ahead = ahead_.at(slot);
    return ahead ? ahead->inputs.size() - ahead->next : 0;
  }
  [[nodiscard]] std::uint64_t carries() const noexcept { return carries_; }
  [[nodiscard]] std::uint64_t settles() const noexcept { return settles_; }
  // Rank 0: another slot did token work within the schedule's concurrency
  // window (DsparkScheduleConfig::concurrent_window events).
  [[nodiscard]] bool concurrent(std::size_t slot) const {
    const auto window = schedule_ ? schedule_->config().concurrent_window : DsparkScheduleConfig{}.concurrent_window;
    for (std::size_t other = 0; other < activity_.size(); ++other)
      if (other != slot && activity_[other] != 0 && events_ - activity_[other] < window) return true;
    return false;
  }
  // With chunked prefill a run of up to the chunk capacity is one state-only
  // chunk (plus the last token as an ordinary step when a token is due).
  [[nodiscard]] std::size_t max_run_tokens() const {
    return hooks_.prefill ? hooks_.max_run_tokens
                          : std::min<std::size_t>(hooks_.max_run_tokens, session_max_values);
  }
  std::size_t max_joint_rows() const noexcept {
    return bank_ && bank_->version == 2 && !joint_failed_ ? bank_->max_joint_rows : 0;
  }
  std::optional<model_service::JointStateSnapshot> joint_state(std::size_t slot) const {
    if (!hooks_.state_snapshot) return std::nullopt;
    const auto s = hooks_.state_snapshot(slot);
    return model_service::JointStateSnapshot{s.generation, s.position, s.max_positions,
                                             !joint_failed_ && !hooks_.poisoned()};
  }
  void validate_joint(std::span<const model_service::JointDecodeRow> rows) const {
    require_negotiated();
    require(bank_ && bank_->version == 2 && hooks_.joint_step && !pending_, "joint execution unavailable");
    validate_inventory();
    const auto encoded = joint_inputs(rows);
    static_cast<void>(resident_protocol::encode(*bank_,
        resident_joint_protocol::command(*bank_, {encoded.data(), rows.size()})));
  }
  model_service::JointDecodeResult run_joint(std::span<const model_service::JointDecodeRow> rows) {
    validate_joint(rows); // All rows, including the last, before any selection.
    const auto encoded = joint_inputs(rows);
    const auto input = std::span<const ReplicaJointRow>(encoded.data(), rows.size());
    const auto incoming = states_.active();
    try {
      for (const auto& row : input) {
        select(row.slot);
        if (const auto kind = states_.wanted(row.position)) {
          send(session_checkpoint, 0, {static_cast<std::int64_t>(*kind)});
          states_.checkpoint(*kind);
          complete_bank();
        }
      }
      select(incoming);
      validate_joint(rows); // Checkpoint phase must preserve the entire inventory.
      const auto sequence = bank_->sequence, at = position();
      const auto command = resident_joint_protocol::command(*bank_, input);
      transmit(command.opcode, command.flags, command.position, command.values);
      joint_inflight_ = true;
      if (link_) {
        const auto expected = resident_joint_protocol::ready(sequence, input.size(), incoming);
        for_each_follower([&](std::size_t follower) {
          const auto reply = link_->receive_reply_from(follower);
          require(reply.opcode == session_joint_ready && reply.flags == 0 && reply.position == at &&
                      reply.values == std::vector<std::int64_t>(expected.begin(), expected.end()),
                  "joint READY of " + follower_name(follower) + " differs");
        });
      }
      auto result = hooks_.joint_step(input);
      finish_joint(input, result);
      if (link_) {
        const auto expected = resident_joint_protocol::completion(sequence, incoming, result);
        for_each_follower([&](std::size_t follower) {
          const auto reply = link_->receive_reply_from(follower);
          require(reply.opcode == session_joint_reply && reply.flags == 0 && reply.position == at &&
                      reply.values == expected,
                  "joint completion of " + follower_name(follower) + " differs");
        });
      }
      joint_inflight_ = false;
      if (on_token_step) for (std::size_t i = 0; i < input.size(); ++i) on_token_step();
      return result;
    } catch (...) { fail_joint(); throw; }
  }
  void fail_joint() noexcept {
    if (joint_failed_) return;
    joint_failed_ = true;
    joint_inflight_ = false;
    try { if (hooks_.joint_abort) hooks_.joint_abort(); } catch (...) {}
  }
  // Called after every step that produced a token.
  std::function<void()> on_token_step;

  void describe(std::ostream& out) const {
    out << hooks_.label << " session slots=" << states_.slot_count()
        << " main_positions=" << states_.capacity(0);
    if (states_.slot_count() > 1) {
      // Rule H: each side slot costs its parked prefix and its checkpoints.
      const auto per_slot = states_.aux_bytes() + states_.checkpoint_limit(1) * states_.checkpoint_bytes();
      out << " side_slots=" << states_.slot_count() - 1 << " side_positions=" << states_.capacity(1)
          << " per_slot_bytes=" << per_slot << " aux_prefix_bytes=" << states_.aux_bytes()
          << " swap_scratch_bytes=" << states_.scratch_bytes();
    }
    out << " rollback=" << (states_.exact_rollback() ? "exact" : "recompute")
        << " checkpoint_bytes=" << states_.checkpoint_bytes()
        << " checkpoints=" << states_.checkpoint_limit(0);
    if (states_.slot_count() > 1) out << "+" << states_.checkpoint_limit(1);
    out << " interval=" << states_.interval() << std::endl;
  }

  // ---- rank 0 -------------------------------------------------------------
  void negotiate() {
    CompletionScope completion_scope(*this);
    if (!hooks_.state_snapshot) return;
    require(!bank_, "resident bank already negotiated");
    auto bank = initial_bank();
    const auto hello = resident_protocol::hello(bank);
    if (link_) {
      link_->send(session_bank_hello, 0, 0, hello);
      for_each_follower([&](std::size_t follower) {
        const auto reply = link_->receive_reply_from(follower);
        require(reply.opcode == session_bank_hello_reply && reply.flags == 0 &&
                    reply.position == 0 && reply.values == hello,
                "resident hello reply of " + follower_name(follower) + " differs");
      });
    }
    bank_ = std::move(bank);
  }

  void select(std::size_t slot) {
    CompletionScope completion_scope(*this);
    resolve_for(slot);
    if (slot == states_.active()) { complete_bank(); return; }
    send(session_select, 0, {static_cast<std::int64_t>(slot)});
    states_.select(slot);
    last_token_ = bank_ ? bank_->states[slot].last_drawn_token : -1;
    complete_bank();
  }

  // `zero_all`: zero every buffer (as after a failed step) even when the
  // session is healthy.
  void reset(std::size_t slot, bool zero_all = false) {
    CompletionScope completion_scope(*this);
    resolve_for(slot);
    ahead_.at(slot).reset();
    end_decode(slot);
    const bool full = zero_all || hooks_.poisoned();
    send(session_reset, full ? session_full_reset : 0U, {static_cast<std::int64_t>(slot)});
    states_.reset(slot, full);
    draft_reset(slot);
    last_token_ = -1;
    complete_bank();
  }

  // Start `target` from `source`'s state: the source's best checkpoint at or
  // below `position` (none, or a lost source: the target is emptied). Returns
  // that position; the engine replays the source's history above it.
  std::uint64_t fork(std::size_t target, std::size_t source, std::uint64_t position) {
    CompletionScope completion_scope(*this);
    resolve_for(target);
    ahead_.at(target).reset();
    end_decode(target);
    require(position <= consumed_limit(source), "fork position exceeds the source's consumed rows");
    const auto from = states_.lost(source) ? 0 : states_.best(source, position);
    send(session_fork, 0,
         {static_cast<std::int64_t>(target), static_cast<std::int64_t>(source), static_cast<std::int64_t>(from)});
    states_.fork(target, source, from);
    draft_fork(source, target, from);
    last_token_ = -1;
    complete_bank();
    return from;
  }

  // Restore the slot's best checkpoint at or below `position` (the engine
  // replays the rest). Returns the restored position (0: the slot was emptied).
  std::uint64_t truncate(std::size_t slot, std::uint64_t position) {
    CompletionScope completion_scope(*this);
    resolve_for(slot);
    select(slot);
    require(position < this->position() && position <= consumed_limit(slot), "rollback target differs");
    ahead_.at(slot).reset();  // the carried rows lie above the target
    end_decode(slot);
    const auto restored = states_.best(slot, position);
    send(session_truncate, 0, {static_cast<std::int64_t>(restored)});
    states_.restore(restored);
    draft_truncate(slot, restored);
    last_token_ = -1;
    complete_bank();
    return restored;
  }

  // `tokens` at the slot's position: state-only prefill pieces split at wanted
  // checkpoint positions (the engine's rollback point, periodic positions),
  // then the last token as an ordinary step when a token is wanted.
  std::int64_t run(std::size_t slot, std::span<const std::int64_t> tokens, bool want_token,
                   const std::optional<SamplingWords>& sampling) {
    CompletionScope completion_scope(*this);
    resolve_for(slot);
    select(slot);
    require(!ahead_.at(slot), "session run on a slot with carried rows (settle first)");
    require(!tokens.empty() && tokens.size() <= max_run_tokens() &&
                position() <= states_.capacity(slot) && tokens.size() <= states_.capacity(slot) - position(),
            "session run exceeds its slot");
    const auto body = want_token ? tokens.first(tokens.size() - 1) : tokens;
    if (hooks_.prefill && body.size() > 1) {
      for (std::size_t offset = 0; offset < body.size();)
        offset += layer_major(body.subspan(offset));
      return want_token ? step(tokens.back(), true, sampling) : -1;
    }
    for (std::size_t offset = 0;;) {
      if (const auto kind = states_.wanted(position())) {
        send(session_checkpoint, 0, {static_cast<std::int64_t>(*kind)});
        states_.checkpoint(*kind);
        complete_bank();
      }
      if (offset == body.size()) break;
      const auto at = position();
      const auto count =
          static_cast<std::size_t>(states_.next_boundary(at, at + (body.size() - offset)) - at);
      state_only(body.subspan(offset, count));
      offset += count;
    }
    return want_token ? step(tokens.back(), true, sampling) : -1;
  }

  // A synchronous observation at the current (possibly provisional) position.
  // Never resolve a pending verify or change steps, tokens, or close proof here.
  // Every follower answers; the result is the most constrained host: the
  // smallest available bytes, refuse or cancel when any follower says so.
  [[nodiscard]] std::optional<MemoryGuard::Snapshot> peer_memory() {
    CompletionScope completion_scope(*this);
    require_negotiated();
    complete_bank();
    if (!link_) return std::nullopt;
    const auto at = position();
    transmit(session_health, 0, at, {});
    complete_bank();
    std::optional<MemoryGuard::Snapshot> combined;
    for_each_follower([&](std::size_t follower) {
      const auto reply = link_->receive_reply_from(follower);
      require(reply.opcode == session_health_reply && reply.flags == 0 && reply.position == at &&
                  reply.values.size() == 3 && reply.values[0] >= 0 &&
                  (reply.values[1] == 0 || reply.values[1] == 1) &&
                  (reply.values[2] == 0 || reply.values[2] == 1),
              "session health reply of " + follower_name(follower) + " differs");
      const MemoryGuard::Snapshot health{static_cast<std::uint64_t>(reply.values[0]),
                                         reply.values[1] != 0, reply.values[2] != 0};
      if (!combined) combined = health;
      else combined = MemoryGuard::Snapshot{std::min(combined->available, health.available),
                                            combined->refuse || health.refuse,
                                            combined->cancel || health.cancel};
    });
    return combined;
  }

  std::optional<MemoryGuard::Snapshot> local_memory() {
    CompletionScope completion_scope(*this);
    if (hooks_.memory_snapshot) return hooks_.memory_snapshot();
    return std::nullopt;
  }

  void close() {
    CompletionScope completion_scope(*this);
    resolve();
    send(session_close, 0, {});
    complete_bank();
  }

  // ---- speculative verify (rank 0) ----------------------------------------
  // One verify forward of `inputs` (the slot's next input, then the draft) at
  // the slot's position: a checkpoint wanted there is taken first, and the rows
  // are capped at the slot's capacity and at the next wanted checkpoint
  // boundary, so checkpoints land where sequential steps would put them.
  // Returns t_0; the rows the acceptance rule keeps are served by
  // take_pending() while the caller feeds exactly the drafted inputs, and are
  // committed (with the unused rows dropped) by the first other call.
  // `dspark`: the inputs are the drafts dspark_inputs() returned for this slot
  // and token (the VERIFY frame then carries session_draft and every follower
  // checks them against its own drafter's). `reach`: the request's stop rule
  // (the rows another slot's work may commit beyond the served ones: carry).
  std::int64_t verify(std::size_t slot, std::span<const std::int64_t> inputs,
                      const std::optional<SamplingWords>& sampling, bool dspark = false, DecodeReach reach = {}) {
    CompletionScope completion_scope(*this);
    const auto begin = Clock::now();
    select(slot);
    require(!ahead_.at(slot), "speculative verify on a slot with carried rows (settle first)");
    require(can_speculate() && inputs.size() >= 2 && position() + 1 <= states_.capacity(slot),
            "speculative verify differs");
    require(!dspark || dspark_on_, "DSpark verify without DSpark enabled");
    if (const auto kind = states_.wanted(position())) {
      send(session_checkpoint, 0, {static_cast<std::int64_t>(*kind)});
      states_.checkpoint(*kind);
    }
    const auto at = position();
    std::size_t rows = std::min({inputs.size(), hooks_.max_verify_rows,
                                 static_cast<std::size_t>(states_.capacity(slot) - at)});
    rows = std::min<std::size_t>(rows, states_.next_boundary(at, at + rows) - at);
    if (rows < 2) return step(inputs[0], true, sampling);
    const auto used = inputs.first(rows);
    if (dspark) require(drafts_match(slot, at, used), "DSpark drafts differ from the slot's draft step");
    const bool sample = sampling.has_value();
    const bool check = last_token_ >= 0;
    payload_.assign(1, static_cast<std::int64_t>(rows));
    payload_.insert(payload_.end(), used.begin(), used.end());
    if (check) payload_.push_back(last_token_);
    if (sample) payload_.insert(payload_.end(), sampling->begin(), sampling->end());
    // G1: the armed verify's word, go(k) iff this verify is the predicted one
    // (the same slot and sampling, its COMMIT kept every accepted row, DSpark
    // drafts: then every follower holds these inputs already).
    if (armed_)
      issue_word(dspark && armed_->kept_ok && slot == armed_->slot && sampling == armed_->sampling ? rows - 1 : 0);
    // Resident banks must envelope VERIFY; legacy peers still get the raw opcode.
    chain_rows_ = rows;
    transmit(session_verify,
             (check ? session_check_greedy : 0U) | (sample ? session_sample : 0U) | (dspark ? session_draft : 0U),
             at, payload_);
    const bool arm_chain = dspark && draft_ahead() && schedule_;
    if (arm_chain) chain_.emplace(Chain{slot, frames_, 0, 0, std::nullopt, *schedule_});
    last_token_ = -1;
    drafts_.at(slot).reset();  // the slot's state moves: provisional rows
    auto drawn = hooks_.verify(used, sampling);
    require(!drawn.empty() && drawn.size() <= rows, "verify returned no rows");
    pending_.emplace(Pending{slot, std::vector<std::int64_t>(used.begin(), used.end()), std::move(drawn), 0, 1,
                             dspark, 0.0});
    pending_->sampling = sampling;
    observe_verify();
    pending_->reach = reach_rows(*pending_, reach);
    if (arm_chain) chain_->bound = pending_->bound;
    if (dspark && go_word()) armed_ = Armed{bank_->sequence, slot, pending_->bound, sampling, false};
    note_activity(slot);
    ++steps_;
    complete_bank();
    pending_->ms = ms_since(begin);  // T(k)'s step part: the draft step is timed on its own
    if (dspark && draft_ahead()) {
      if (defer_draft_) {
        deferred_ = true;  // V4b: flush_deferred() runs it
        ++deferred_drafts_;
      } else {
        draft_early();
        warm_next(pending_->early->drafts);
      }
    }
    if (on_token_step) on_token_step();
    return pending_->drawn[0];
  }
  // Rank 0 with DSpark on: the verify inputs [token, d_1 .. d_k] for the slot's
  // next step when `token` (the token the engine feeds next) is the one the
  // slot's last draft step anchored on, k by the throughput rule under the
  // replica's caps (max_verify_rows, the slot's capacity, the next checkpoint
  // boundary). Returns the input count (0: no verify; the ordinary step, which
  // still runs the draft step). A pending verify of the slot is committed first
  // (its draft step then produced the drafts this call reads).
  std::size_t dspark_inputs(std::size_t slot, std::int64_t token, std::vector<std::int64_t>& inputs) {
    CompletionScope completion_scope(*this);
    inputs.clear();
    if (!dspark_on_) return 0;
    select(slot);
    require(!ahead_.at(slot), "DSpark inputs on a slot with carried rows (settle first)");
    plain_choice_.reset();
    const auto at = position();
    const auto& drafts = drafts_.at(slot);
    if (!drafts || drafts->anchor + 1 != at || drafts->token != token || drafts->count == 0 ||
        at + 1 > states_.capacity(slot))
      return 0;
    std::size_t rows = std::min({hooks_.max_verify_rows, static_cast<std::size_t>(states_.capacity(slot) - at),
                                 drafts->count + 1});
    rows = std::min<std::size_t>(rows, states_.next_boundary(at, at + rows) - at);
    if (rows < 2) return 0;
    // M9c: while another slot interleaves, k is capped (concurrent_k; 0 = the
    // plain step, the draft steps still run so the window stays complete).
    auto k_cap = rows - 1;
    if (schedule_->config().concurrent_k < k_cap && concurrent(slot)) {
      k_cap = schedule_->config().concurrent_k;
      ++concurrent_caps_;
    }
    const auto k = k_cap == 0 ? 0
                              : schedule_->choose({drafts->drafts.data(), drafts->count},
                                                  {drafts->confidence.data(), drafts->count}, k_cap);
    // V4b measurement: k by the T(k) table of the last verify's transmit under
    // the caps a follower knows (rows, capacity; no boundary or concurrency cap).
    if (chain_ && chain_->slot == slot && chain_->frames + 1 == frames_) {
      const auto known = std::min({hooks_.max_verify_rows, static_cast<std::size_t>(states_.capacity(slot) - at),
                                   drafts->count + 1});
      chain_->k_snap = known < 2 ? 0
                                 : chain_->table.choose({drafts->drafts.data(), drafts->count},
                                                        {drafts->confidence.data(), drafts->count}, known - 1);
    }
    ++dspark_k_hist_.at(k);
    if (k == 0) {
      plain_choice_ = std::pair{slot, at};  // T(0) times this plain step (step())
      return 0;
    }
    inputs.push_back(token);
    inputs.insert(inputs.end(), drafts->drafts.begin(), drafts->drafts.begin() + static_cast<std::ptrdiff_t>(k));
    return inputs.size();
  }
  // ---- J1: joint verify (rank 0) -------------------------------------------
  // Every rank holds the joint verify hooks (feature bit joint_verify).
  [[nodiscard]] bool joint_verify_available() const noexcept {
    return dspark_available() && (bank_->features & resident_protocol::joint_verify) != 0 &&
           static_cast<bool>(hooks_.joint_verify) && static_cast<bool>(hooks_.joint_commit);
  }
  // Rank 0, after enable_dspark(): joint verifies of up to `banks` banks
  // (2 .. min(slots, max_verify_rows)); fails closed unless every rank
  // advertised the feature.
  void enable_joint_verify(std::size_t banks) {
    require(dspark_on_, "J1 joint verify needs DSpark enabled first");
    require(joint_verify_available(), "J1 joint verify needs the joint verify hooks on every rank (feature bit 256)");
    require(banks >= 2 && banks <= states_.slot_count() && banks <= hooks_.max_verify_rows,
            "J1 joint verify bank count differs");
    joint_banks_ = banks;
  }
  [[nodiscard]] std::size_t joint_verify_banks() const noexcept { return joint_banks_; }
  [[nodiscard]] std::uint64_t joint_verifies() const noexcept { return joint_verifies_; }
  [[nodiscard]] std::uint64_t joint_passenger_rows() const noexcept { return joint_passenger_kept_; }
  // Rank 0 (ReplicaSlotModel): the slot's request just received `result` from
  // a run that wanted a token, under the stop rule `reach` (set for that run)
  // and `sampling`: the request may consume reach.remaining - 1 more results
  // and feeds `result` next, unless it ended (an EOS, the budget). Such a
  // slot can ride along another slot's verify (a passenger: its rows are
  // computed in the same forward and carried, M9c).
  void note_decode(std::size_t slot, const std::optional<SamplingWords>& sampling, DecodeReach reach,
                   std::int64_t result) {
    auto& live = live_.at(slot);
    live.reset();
    if (result < 0 || reach.remaining <= 1 ||
        std::find(reach.eos.begin(), reach.eos.end(), result) != reach.eos.end())
      return;
    live = Live{sampling, std::vector<std::int64_t>(reach.eos.begin(), reach.eos.end()), reach.remaining - 1, result};
  }
  // The slot's request ended or its state changes otherwise (no passenger).
  void end_decode(std::size_t slot) noexcept {
    if (slot < live_.size()) live_[slot].reset();
  }
  // One joint verify for `slot`'s next step (the engine feeds `token`, under
  // `sampling` and `reach`) with every other slot whose request decodes
  // concurrently and has drafts at its position (passengers, at most
  // joint_verify_banks() - 1): each bank's rows are [its next input, its
  // drafts]; per bank k by the throughput rule capped at max_verify_rows /
  // banks - 1 (the row budget of the span). Every bank keeps the accepted rows
  // its request consumes (reach): `slot` returns t_0 and carries the rest,
  // each passenger carries all of its kept rows; take_pending serves them
  // without a forward. Returns nullopt (nothing sent) without a passenger.
  std::optional<std::int64_t> joint_verify(std::size_t slot, std::int64_t token,
                                           const std::optional<SamplingWords>& sampling, DecodeReach reach) {
    CompletionScope completion_scope(*this);
    if (joint_banks_ < 2 || !dspark_on_) return std::nullopt;
    select(slot);  // commits a pending verify (another slot's: carried)
    require(!ahead_.at(slot), "J1 joint verify on a slot with carried rows (settle first)");
    if (position() + 1 > states_.capacity(slot)) return std::nullopt;
    // Passengers in slot order.
    std::array<std::size_t, joint_bank_limit> order{};
    std::size_t banks = 1;
    order[0] = slot;
    for (std::size_t other = 0; other < states_.slot_count() && banks < joint_banks_; ++other)
      if (other != slot && passenger(other)) order[banks++] = other;
    if (banks < 2) return std::nullopt;
    const auto begin = Clock::now();
    const auto cap = hooks_.max_verify_rows / banks;  // rows per bank
    std::array<JointBank, joint_bank_limit> rows{};
    // Passengers first (each selected for its checkpoint and boundary), the
    // primary last: the JOINT_VERIFY runs with `slot` active.
    for (std::size_t b = 1; b < banks; ++b) {
      const auto other = order[b];
      select(other);
      const auto& live = *live_.at(other);
      const auto& carried = ahead_.at(other);
      rows[b] = joint_bank(other, carried ? carried->drawn.back() : live.next, live.sampling, cap);
      const auto used = carried ? carried->inputs.size() - carried->next : 0;
      rows[b].reach = DecodeReach{live.eos, live.remaining - used};
    }
    select(slot);
    rows[0] = joint_bank(slot, token, sampling, cap);
    rows[0].reach = reach;
    // [n, per bank: slot, rows, check, last, sample, 3 words, inputs]
    payload_.assign(1, static_cast<std::int64_t>(banks));
    std::array<ReplicaJointVerifyBank, joint_bank_limit> calls{};
    for (std::size_t b = 0; b < banks; ++b) {
      const auto& r = rows[b];
      const auto last = r.slot == slot ? last_token_ : bank_->states[r.slot].last_drawn_token;
      const auto words = r.sampling.value_or(SamplingWords{});
      payload_.insert(payload_.end(), {static_cast<std::int64_t>(r.slot), static_cast<std::int64_t>(r.inputs.size()),
                                       last >= 0 ? 1 : 0, last >= 0 ? last : -1, r.sampling ? 1 : 0, words[0],
                                       words[1], words[2]});
      payload_.insert(payload_.end(), r.inputs.begin(), r.inputs.end());
    }
    transmit(session_joint_verify, session_draft, position(), payload_);
    last_token_ = -1;
    for (std::size_t b = 0; b < banks; ++b) {
      drafts_.at(rows[b].slot).reset();
      calls[b] = {rows[b].slot, rows[b].position, rows[b].inputs, rows[b].sampling};
    }
    auto drawn = hooks_.joint_verify({calls.data(), banks});
    require(drawn.size() == banks, "J1 joint verify returned another bank count");
    for (std::size_t b = 0; b < banks; ++b) {
      rows[b].drawn = std::move(drawn[b]);
      rows[b].bound = observe_joint(rows[b].inputs, rows[b].drawn);
      rows[b].kept = reach_rows(rows[b].bound, rows[b].drawn, rows[b].reach);
    }
    ++steps_;
    complete_bank();
    commit_joint({rows.data(), banks}, true);
    // Carry: the primary returns t_0 now, every other kept row waits for the
    // engine's matching feed (take_pending); a passenger's rows extend its own.
    for (std::size_t b = 0; b < banks; ++b) {
      auto& r = rows[b];
      const auto first = b == 0 ? 1U : 0U;
      if (r.kept <= first) continue;
      auto& carried = ahead_.at(r.slot);
      if (!carried) carried.emplace();
      carried->inputs.insert(carried->inputs.end(), r.inputs.begin() + first, r.inputs.begin() + r.kept);
      carried->drawn.insert(carried->drawn.end(), r.drawn.begin() + first, r.drawn.begin() + r.kept);
      carried->end = r.position + r.kept;
      if (b != 0) joint_passenger_kept_ += r.kept;
    }
    ++joint_verifies_;
    joint_bank_count_ += banks;
    joint_ms_ += ms_since(begin);
    note_activity(slot);
    if (on_token_step) on_token_step();
    return rows[0].drawn[0];
  }
  // The token a sequential step would return for `token` at the slot's
  // position, when it is the next drafted input the last verify already ran
  // and accepted (the caller fed exactly t_{served-1}); nullopt otherwise.
  // Carried rows of the slot (committed when another slot's work resolved the
  // verify) are served the same way, in order.
  // D3: take_pending(slot, token) would serve a row now (no state change, no flush).
  [[nodiscard]] bool pending_ready(std::size_t slot, std::int64_t token) const {
    if (const auto& ahead = ahead_.at(slot)) return token == ahead->inputs[ahead->next];
    return pending_ && pending_->slot == slot && pending_->served < pending_->bound &&
           token == pending_->inputs[pending_->served];
  }
  [[nodiscard]] std::optional<std::int64_t> take_pending(std::size_t slot, std::int64_t token) {
    flush_deferred();
    if (auto& ahead = ahead_.at(slot)) {
      if (token != ahead->inputs[ahead->next]) return std::nullopt;
      const auto result = ahead->drawn[ahead->next++];
      if (ahead->next == ahead->inputs.size()) ahead.reset();
      note_activity(slot);
      if (on_token_step) on_token_step();
      return result;
    }
    if (!pending_ || pending_->slot != slot || pending_->served >= pending_->bound ||
        token != pending_->inputs[pending_->served])
      return std::nullopt;
    const auto result = pending_->drawn[pending_->served++];
    note_activity(slot);
    if (on_token_step) on_token_step();
    return result;
  }
  // Rank 0: the engine diverged from the slot's carried rows (another token, a
  // multi-token run, a state-only run): restore the slot to the rows it
  // consumed. `history`: the slot's tokens as fed by the engine (its length is
  // the consumed position). The best checkpoint at or below it is restored and
  // the rest replayed as state-only runs: exact, as the engine's own rollback.
  // A no-op without carried rows.
  void settle(std::size_t slot, std::span<const std::int64_t> history) {
    CompletionScope completion_scope(*this);
    if (!ahead_.at(slot)) return;
    const auto at = consumed_limit(slot);
    require(history.size() == at, "carried rows: the slot history differs from the consumed rows");
    ahead_.at(slot).reset();
    ++settles_;
    const auto restored = truncate(slot, at);
    for (auto offset = static_cast<std::size_t>(restored); offset < at;) {
      const auto count = std::min<std::size_t>(max_run_tokens(), at - offset);
      static_cast<void>(run(slot, history.subspan(offset, count), false, std::nullopt));
      offset += count;
    }
  }
  // Commit the last verify's served rows (rank 1 replays it); a no-op without one.
  // resolve_for(slot): the work that follows concerns `slot`; when the pending
  // verify belongs to another slot (an interleaved request) and carry is on,
  // every row its request will consume is committed (DecodeReach) and the
  // unserved ones are kept for take_pending: a switch then costs no accepted
  // rows (M9c: committing only the served rows dropped ~all of them when the
  // engine interleaved requests token by token).
  void resolve_for(std::size_t slot) {
    flush_deferred();
    if (pending_ && carry_ && pending_->slot != slot && max_joint_rows() == 0 &&
        pending_->reach > pending_->served) {
      const auto owner = pending_->slot;
      const auto first = pending_->served, end = pending_->reach;
      Ahead ahead;
      ahead.inputs.assign(pending_->inputs.begin() + static_cast<std::ptrdiff_t>(first),
                          pending_->inputs.begin() + static_cast<std::ptrdiff_t>(end));
      ahead.drawn.assign(pending_->drawn.begin() + static_cast<std::ptrdiff_t>(first),
                         pending_->drawn.begin() + static_cast<std::ptrdiff_t>(end));
      pending_->served = end;
      resolve();
      ahead.end = position();
      ahead_.at(owner) = std::move(ahead);
      ++carries_;
      carried_rows_ += end - first;
      return;
    }
    resolve();
  }
  void resolve() {
    CompletionScope completion_scope(*this);  // flushes a deferred draft step
    require_negotiated();
    if (!pending_) return;
    const auto begin = Clock::now();
    const auto kept = pending_->served;
    payload_.assign(1, static_cast<std::int64_t>(kept));
    payload_.insert(payload_.end(), pending_->drawn.begin(),
                    pending_->drawn.begin() + static_cast<std::ptrdiff_t>(kept));
    const bool draft = dspark_on_;
    const auto early = std::move(pending_->early);
    require(!early || (draft && states_.active() == pending_->slot), "DSpark early draft step without DSpark");
    const bool redraft = early && kept != early->rows;
    transmit(session_commit, (draft ? session_draft : 0U) | (redraft ? session_redraft : 0U), position(),
             payload_);
    const auto last = pending_->drawn[kept - 1];
    const bool dspark = pending_->dspark;
    const auto k = pending_->inputs.size() - 1;
    const auto verify_ms = pending_->ms;
    const auto sampling = pending_->sampling;
    pending_.reset();
    hooks_.commit(kept);
    kept_rows_ += kept;
    last_token_ = last;
    if (dspark) {
      dspark_kept_ += kept;
      if (schedule_) schedule_->observe_step(k, verify_ms + ms_since(begin));
    }
    if (early) finish_early(*early, last, kept, sampling);
    else if (draft) run_draft(last, kept, true, sampling);
    if (draft && (!early || kept != early->rows)) warm_next(drafts_.at(states_.active()));
    complete_bank();
  }

  // A model-defined command to rank 1 (the caller then acts locally). Rank 0
  // forgets its last drawn token exactly as rank 1 does on receipt, so the
  // next step's greedy check stays consistent on both ranks.
  void send_model(std::uint32_t flags, std::span<const std::int64_t> values) {
    flush_deferred();
    require(!hooks_.state_snapshot, "resident model extension requires run_model");
    resolve();
    transmit(session_model, flags, position(), values);
    last_token_ = -1;
    drafts_.at(states_.active()).reset();
  }

  // Synchronous extension boundary: the caller may capture a local result.
  // Resident extensions must preserve state; errors propagate to pair abort.
  void run_model(std::uint32_t flags, std::span<const std::int64_t> values,
                 const std::function<void()>& local) {
    CompletionScope completion_scope(*this);
    require(static_cast<bool>(local), "model extension callback missing");
    resolve();
    transmit(session_model, flags, position(), values);
    last_token_ = -1;
    drafts_.at(states_.active()).reset();
    local();
    complete_bank();
  }

  // ---- followers: replay rank 0's commands until close; returns the step
  // count (the close proof all ranks must agree on). --------------------------
  std::uint64_t follow(ControlLink& link, const MemoryGuard* guard = nullptr) {
    CompletionScope completion_scope(*this);
    follower_link_ = &link;
    try {
    if (hooks_.state_snapshot) {
      require(!bank_, "resident bank already negotiated");
      auto bank = initial_bank();
      const auto hello = resident_protocol::hello(bank);
      const auto command = receive_long(link, hello.size());
      require(command.opcode == session_bank_hello && command.flags == 0 &&
                  command.position == 0 && command.values == hello, "resident hello differs");
      link.reply(session_bank_hello_reply, 0, 0, hello);
      bank_ = std::move(bank);
      // This rank's own T(k) and draft-step walls for the periodic report
      // (measurement only: k is rank 0's choice).
      if (dspark_available() && !schedule_) schedule_.emplace(DsparkScheduleConfig{});
    }
    for (;;) {
      complete_bank();
      Command command;
      bool decoded = false;
      bool held_from = false;
      if (await_) {
        await_word(link, guard);  // answers HEALTH, holds the rest, runs a go word's verify
        continue;
      } else if (!held_.empty()) {  // G1: frames that arrived while waiting for the word
        command = std::move(held_.front().command);
        decoded = held_.front().decoded;  // raw frames decode here, in order, after their predecessors ran
        held_.pop_front();
        held_from = true;
        if (decoded) {
          trace_frame('R', command, bank_->sequence, "replay-ahead");
          validate_checkpoint(command);
        }
      } else if (!inbox_.empty()) {  // G1: received in an earlier wait, not yet looked at
        command = std::move(inbox_.front());
        inbox_.pop_front();
        held_from = true;
      } else {
        command = receive_long(link, bank_ ? resident_protocol::bound(*bank_)
                                           : std::numeric_limits<std::size_t>::max());
      }
      if (bank_ && !decoded) {
        try {
          command = resident_protocol::decode(*bank_, command);
        } catch (const std::exception& error) {
          if (!go_word()) throw;
          throw std::runtime_error(describe_decode_failure("replay", command, error));
        }
        trace_frame('R', command, bank_->sequence, held_from ? "replay" : "recv");
        // Local checkpoint lookup must also agree before entering a state hook.
        validate_checkpoint(command);
        if (command.opcode == session_joint_run) {
          const auto sequence = bank_->sequence;
          const auto incoming = bank_->active;
          const auto decoded = resident_joint_protocol::decode(command.values, bank_->max_joint_rows);
          std::array<ReplicaJointRow, model_service::max_joint_rows> inputs{};
          for (std::size_t i = 0; i < decoded.count; ++i) inputs[i] = decoded.values[i].input;
          // No missing follower-only checkpoint wish may slip through READY.
          for (const auto& row : decoded.span()) {
            states_.select(row.input.slot);
            require(!states_.wanted(row.input.position), "joint checkpoint wishes differ");
          }
          states_.select(incoming);
          validate_inventory();
          require(!hooks_.poisoned(), "joint follower state poisoned");
          if (guard) require(!guard->sample().refuse, "joint follower refuses new work");
          const auto ready = resident_joint_protocol::ready(sequence, decoded.count, incoming);
          link.reply(session_joint_ready, 0, command.position, ready);
          bank_ = resident_protocol::transition(*bank_, command).post;
          const auto rows = std::span<const ReplicaJointRow>(inputs.data(), decoded.count);
          joint_inflight_ = true;
          const auto result = hooks_.joint_step(rows);
          finish_joint(rows, result);
          const auto completion = resident_joint_protocol::completion(sequence, incoming, result);
          link.reply(session_joint_reply, 0, command.position, completion);
          joint_inflight_ = false;
          continue;
        }
        remember_command(command.opcode, bank_->sequence);
        bank_ = resident_protocol::transition(*bank_, command).post;
      }
      const auto& values = command.values;
      if (command.opcode == session_close) {
        require(values.empty() && position() == command.position,
                "TP2 ranks disagree on the final session position");
        complete_bank();
        return steps_;
      }
      if (command.opcode == session_reset) {
        require(values.size() == 1 && values[0] >= 0 &&
                    (command.flags & ~session_full_reset) == 0,
                "session reset differs");
        states_.reset(static_cast<std::size_t>(values[0]),
                      (command.flags & session_full_reset) != 0);
        draft_reset(static_cast<std::size_t>(values[0]));
        last_token_ = -1;
        complete_bank();
        continue;
      }
      require(frame_position() == command.position, "TP2 ranks disagree on the session position");
      if (command.opcode == session_health) {
        require(values.empty() && command.flags == 0, "session health request differs");
        require(guard != nullptr || hooks_.memory_snapshot, "session health requires a Worker memory guard");
        const auto memory = hooks_.memory_snapshot ? hooks_.memory_snapshot() : guard->sample();
        require(memory.available <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
                "session health available bytes exceed the wire range");
        const std::array<std::int64_t, 3> reply{static_cast<std::int64_t>(memory.available),
                                                memory.refuse, memory.cancel};
        link.reply(session_health_reply, 0, position(), reply);
        complete_bank();
        continue;
      }
      if (command.opcode == session_select) {
        require(values.size() == 1 && values[0] >= 0 && command.flags == 0,
                "session select differs");
        states_.select(static_cast<std::size_t>(values[0]));
        last_token_ = bank_ ? bank_->states[states_.active()].last_drawn_token : -1;
        complete_bank();
        continue;
      }
      if (command.opcode == session_fork) {
        require(values.size() == 3 && values[0] >= 0 && values[1] >= 0 && values[2] >= 0 &&
                    command.flags == 0,
                "session fork differs");
        states_.fork(static_cast<std::size_t>(values[0]), static_cast<std::size_t>(values[1]),
                     static_cast<std::uint64_t>(values[2]));
        draft_fork(static_cast<std::size_t>(values[1]), static_cast<std::size_t>(values[0]),
                   static_cast<std::uint64_t>(values[2]));
        last_token_ = -1;
        complete_bank();
        continue;
      }
      if (command.opcode == session_truncate) {
        require(values.size() == 1 && values[0] >= 0 && command.flags == 0,
                "session truncate differs");
        states_.restore(static_cast<std::uint64_t>(values[0]));
        draft_truncate(states_.active(), static_cast<std::uint64_t>(values[0]));
        last_token_ = -1;
        complete_bank();
        continue;
      }
      if (command.opcode == session_checkpoint) {
        require(values.size() == 1 && values[0] >= 0 && values[0] <= 2 && command.flags == 0,
                "session checkpoint differs");
        // Frontend hints belong to rank 0. Its validated position/kind is
        // authoritative on both ranks, including resident-v2 scalar work.
        states_.checkpoint(static_cast<Kind>(values[0]));
        complete_bank();
        continue;
      }
      if (command.opcode == session_model) {
        require(static_cast<bool>(hooks_.extension), "session model command has no handler");
        hooks_.extension(command);
        last_token_ = -1;
        drafts_.at(states_.active()).reset();
        complete_bank();
        continue;
      }
      if (command.opcode == session_prefill) {
        require(static_cast<bool>(hooks_.prefill) && !values.empty() && values[0] >= 0 &&
                    static_cast<std::uint64_t>(values[0]) * 2 + 1 < values.size() &&
                    (command.flags & ~session_draft) == 0,
                "session prefill differs (both ranks need the same prefill setting)");
        const auto count = static_cast<std::size_t>(values[0]);
        checkpoints_.clear();
        for (std::size_t index = 0; index < count; ++index)
          checkpoints_.emplace_back(static_cast<std::uint64_t>(values[1 + 2 * index]),
                                    values[2 + 2 * index]);
        const auto body = std::span<const std::int64_t>(values).subspan(1 + 2 * count);
        drafts_.at(states_.active()).reset();
        hooks_.prefill(body, checkpoints_);
        last_token_ = -1;
        if (command.flags & session_draft) run_draft(body.back(), body.size(), false);
        ++steps_;
        complete_bank();
        continue;
      }
      if (command.opcode == session_verify) {
        if (go_) {  // G1: this verify already ran from the go word
          check_go_verify(command);
          ++steps_;
          complete_bank();
          if (go_word()) arm_await();
          continue;
        }
        const bool vcheck = (command.flags & session_check_greedy) != 0;
        const bool vsample = (command.flags & session_sample) != 0;
        const bool vdraft = (command.flags & session_draft) != 0;
        require(can_speculate() && !values.empty() && values[0] >= 2 &&
                    static_cast<std::size_t>(values[0]) <= hooks_.max_verify_rows &&
                    values.size() == 1U + static_cast<std::size_t>(values[0]) + (vcheck ? 1U : 0U) +
                                         (vsample ? 3U : 0U) &&
                    (command.flags & ~(session_check_greedy | session_sample | session_draft)) == 0 && !pending_,
                "session verify differs (both ranks need the same speculation setting)");
        const auto rows = static_cast<std::size_t>(values[0]);
        const auto inputs = std::span<const std::int64_t>(values).subspan(1, rows);
        if (vcheck) require(values[1 + rows] == last_token_, "TP2 ranks drew different tokens");
        // DSpark: rank 0's drafts must equal this rank's (rank-identical inputs
        // and arithmetic); k is rank 0's choice (its own step times).
        if (vdraft) {
          require(dspark_available(), "session verify carries DSpark drafts without the drafter");
          require(drafts_match(states_.active(), command.position, inputs), "DSpark drafts differ between ranks");
        }
        drafts_.at(states_.active()).reset();
        std::optional<SamplingWords> words;
        if (vsample) {
          words.emplace();
          std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(1 + rows + (vcheck ? 1 : 0)), 3, words->begin());
        }
        last_token_ = -1;
        const auto verify_begin = Clock::now();
        auto drawn = hooks_.verify(inputs, words);
        require(!drawn.empty() && drawn.size() <= rows, "verify returned no rows");
        pending_.emplace(Pending{states_.active(), std::vector<std::int64_t>(inputs.begin(), inputs.end()),
                                 std::move(drawn), 0, 0, vdraft, ms_since(verify_begin)});
        pending_->sampling = words;
        observe_verify();
        // M14: the draft step now, over the bound this rank computed (rank 0
        // does the same in verify()); the COMMIT is checked against it.
        if (vdraft && draft_ahead()) draft_early();
        ++steps_;
        complete_bank();
        if (vdraft && go_word()) arm_await();  // G1: rank 0's word says what follows
        continue;
      }
      if (command.opcode == session_commit) {
        if (go_ && !go_->commit_checked) {  // G1: the go run committed these rows already
          check_go_commit(command);
          complete_bank();
          continue;
        }
        require(pending_.has_value() && !values.empty() && values[0] >= 1 &&
                    static_cast<std::size_t>(values[0]) <= pending_->bound &&
                    values.size() == 1U + static_cast<std::size_t>(values[0]) &&
                    (command.flags & ~(session_draft | session_redraft)) == 0,
                "session commit differs");
        const auto kept = static_cast<std::size_t>(values[0]);
        require(std::equal(values.begin() + 1, values.end(), pending_->drawn.begin()),
                "TP2 ranks drew different tokens");
        // M14: rank 0 ran the same early draft step (its bound is this rank's:
        // same drawn tokens, same rule) and undoes it exactly when this rank
        // does; checked before the commit and any drafter collective.
        const auto early = std::move(pending_->early);
        require(!early || (command.flags & session_draft) != 0,
                "DSpark early draft step without a drafting COMMIT");
        require(((command.flags & session_redraft) != 0) == (early && kept != early->rows),
                "DSpark early draft step differs between ranks (session_redraft)");
        const auto last = pending_->drawn[kept - 1];
        const bool dspark = pending_->dspark;
        const auto k = pending_->inputs.size() - 1;
        const auto verify_ms = pending_->ms;
        const auto sampling = pending_->sampling;
        const auto commit_begin = Clock::now();
        pending_.reset();
        hooks_.commit(kept);
        kept_rows_ += kept;
        if (dspark) {
          dspark_kept_ += kept;
          if (schedule_) schedule_->observe_step(k, verify_ms + ms_since(commit_begin));
        }
        last_token_ = last;
        if (early) finish_early(*early, last, kept, sampling);
        else if (command.flags & session_draft) run_draft(last, kept, true, sampling);
        complete_bank();
        continue;
      }
      if (command.opcode == session_joint_verify) {
        // J1: the forward over every listed bank's rows (rank 0's inputs; the
        // drafts checked against this rank's drafter; the transition checked
        // each bank's last drawn token), provisional until the JOINT_COMMIT;
        // the acceptance bounds as rank 0 computes them.
        require(joint_verify_available() && !pending_ && !joint_pending_ && command.flags == session_draft,
                "session joint verify differs (every rank needs the joint verify feature)");
        std::array<resident_protocol::JointVerifyBank, joint_bank_limit> decoded{};
        const auto n = resident_protocol::decode_joint_verify(values, states_.slot_count(), decoded);
        JointPending pending;
        pending.count = n;
        std::array<ReplicaJointVerifyBank, joint_bank_limit> calls{};
        for (std::size_t b = 0; b < n; ++b) {
          const auto& d = decoded[b];
          auto& r = pending.rows[b];
          r.slot = d.slot;
          r.position = hooks_.state_snapshot(d.slot).position;
          r.inputs.assign(d.inputs.begin(), d.inputs.end());
          if (d.sample) r.sampling = SamplingWords{d.words[0], d.words[1], d.words[2]};
          require(!d.sample || can_sample(), "session follower cannot sample");
          if (r.inputs.size() >= 2)
            require(drafts_match(d.slot, r.position, r.inputs), "DSpark drafts differ between ranks (joint verify)");
          drafts_.at(d.slot).reset();
          calls[b] = {r.slot, r.position, r.inputs, r.sampling};
        }
        last_token_ = -1;
        auto drawn = hooks_.joint_verify({calls.data(), n});
        require(drawn.size() == n, "J1 joint verify returned another bank count");
        for (std::size_t b = 0; b < n; ++b) {
          pending.rows[b].drawn = std::move(drawn[b]);
          pending.rows[b].bound = observe_joint(pending.rows[b].inputs, pending.rows[b].drawn);
        }
        joint_pending_.emplace(std::move(pending));
        ++joint_verifies_;
        joint_bank_count_ += n;
        ++steps_;
        complete_bank();
        continue;
      }
      if (command.opcode == session_joint_commit) {
        require(joint_pending_.has_value() && command.flags == session_draft, "session joint commit differs");
        std::array<resident_protocol::JointCommitBank, joint_bank_limit> decoded{};
        const auto n = resident_protocol::decode_joint_commit(values, states_.slot_count(), decoded);
        auto pending = std::move(*joint_pending_);
        joint_pending_.reset();
        require(n == pending.count, "session joint commit differs");
        for (std::size_t b = 0; b < n; ++b) {
          auto& r = pending.rows[b];
          const auto& d = decoded[b];
          require(d.slot == r.slot && d.kept <= r.bound && d.kept <= r.drawn.size() &&
                      std::equal(d.drawn.begin(), d.drawn.end(), r.drawn.begin()),
                  "TP2 ranks drew different tokens (joint commit)");
          r.kept = d.kept;
        }
        commit_joint({pending.rows.data(), n}, false);
        continue;
      }
      if (command.opcode == session_chunk) {
        require(static_cast<bool>(hooks_.chunk) && !values.empty() && command.flags == 0,
                "session chunk differs (both ranks need the same prefill chunk setting)");
        hooks_.chunk(values);
        last_token_ = -1;
        ++steps_;
        complete_bank();
        continue;
      }
      const bool check = (command.flags & session_check_greedy) != 0;
      const bool sample = (command.flags & session_sample) != 0;
      const bool want = (command.flags & session_want_greedy) != 0;
      const bool draft = (command.flags & session_draft) != 0;
      require(command.opcode == session_run && (command.flags & ~15U) == 0 &&
                  values.size() == 1U + (check ? 1U : 0U) + (sample ? 3U : 0U) &&
                  (!sample || want),
              "session follower command differs");
      if (check) require(values[1] == last_token_, "TP2 ranks drew different tokens");
      require(!sample || can_sample(), "session follower cannot sample");
      drafts_.at(states_.active()).reset();
      auto token = hooks_.step(values[0], want);
      std::optional<SamplingWords> drawn_with;
      if (sample) {
        SamplingWords words{};
        std::copy_n(values.begin() + (check ? 2 : 1), 3, words.begin());
        token = hooks_.draw(words, position());
        drawn_with = words;
      }
      last_token_ = want ? token : -1;
      if (draft) run_draft(want ? token : values[0], 1, want, drawn_with);
      ++steps_;
      complete_bank();
    }
    } catch (...) {
      if (hooks_.max_joint_rows) fail_joint();
      throw;
    }
  }

 private:
  // J1: one bank of a joint verify (both ranks; reach rank 0 only).
  static constexpr std::size_t joint_bank_limit = 8;
  struct JointBank final {
    std::size_t slot{};
    std::uint64_t position{};
    std::vector<std::int64_t> inputs, drawn;
    std::optional<SamplingWords> sampling;
    DecodeReach reach{};
    std::size_t bound{}, kept{};
  };
  // DSpark: the last draft step's output per slot, valid while the slot's
  // position is anchor + 1 (any state change of the slot resets it).
  struct Drafts final {
    std::uint64_t anchor{};
    std::int64_t token{};
    std::size_t count{};
    std::array<std::int64_t, max_draft_rows> drafts{};
    std::array<float, max_draft_rows> confidence{};
  };
  // M14: a verify's early draft step (draft_early) over its first `rows`
  // (= bound) rows and the drafts it produced, until the COMMIT.
  struct Early final {
    std::size_t rows{};
    std::optional<Drafts> drafts{};
  };
  void fail_command() noexcept {
    if (!hooks_.require_command_completion || command_failed_) return;
    command_failed_ = true;
    if (link_) link_->abort();
    if (follower_link_) follower_link_->abort();
    try { hooks_.command_abort(); } catch (...) {}
  }
  struct CompletionScope {
    SessionReplica& owner;
    int exceptions{std::uncaught_exceptions()};
    // V4b: a deferred early draft step runs before any other replica work.
    explicit CompletionScope(SessionReplica& replica) : owner(replica) { owner.flush_deferred(); }
    ~CompletionScope() { if (std::uncaught_exceptions() > exceptions) owner.fail_command(); }
  };
  // Health and negotiation own their replies; passive bank checks never read.
  void remember_command(std::uint32_t opcode, std::uint64_t sequence) {
    if (!hooks_.require_command_completion || opcode == session_health) return;
    require(!command_pending_, "command completion already outstanding");
    command_pending_ = std::pair{sequence, opcode};
  }
  std::array<std::int64_t, session_command_complete_words> command_completion() const {
    // Four (generation, position, capacity) triples; banks beyond the
    // replica's count (fewer than four) stay zero on every rank.
    require(bank_ && bank_->states.size() == states_.slot_count() && bank_->states.size() >= 1 &&
                bank_->states.size() <= 4 && command_pending_,
            "command completion inventory missing");
    std::array<std::int64_t, session_command_complete_words> result{};
    result[0] = 1;
    result[1] = static_cast<std::int64_t>(command_pending_->first);
    result[2] = command_pending_->second;
    result[3] = static_cast<std::int64_t>(states_.active());
    for (std::size_t i = 0; i < bank_->states.size(); ++i) {
      const auto s = hooks_.state_snapshot(i);
      result[4 + 3*i] = static_cast<std::int64_t>(s.generation);
      result[5 + 3*i] = static_cast<std::int64_t>(s.position);
      result[6 + 3*i] = static_cast<std::int64_t>(s.max_positions);
    }
    result.back() = last_token_;
    return result;
  }
  // Share acceptance and feedback code so the follower cannot silently learn
  // a different policy. The model hook has already agreed on usable rows and
  // drawn tokens; no rank-local cache/timing or caller stop input is used here.
  void observe_verify() {
    pending_->bound = accepted_rows(pending_->inputs, pending_->drawn_padded(), pending_->drawn.size());
    const auto rows = pending_->inputs.size();
    const bool draft_hit = pending_->inputs[1] == pending_->drawn[0];
    ++verifies_;
    verify_rows_ += rows;
    usable_rows_ += pending_->drawn.size();
    if (draft_hit) ++draft_hits_;
    if (pending_->dspark) {
      // Draft position j (input d_j) against t_{j-1}, until the first mismatch
      // (rows past it saw a wrong input) or the first unusable row.
      ++dspark_verifies_;
      const auto usable = pending_->drawn.size();
      for (std::size_t j = 1; j < rows && j <= usable && j <= DsparkSchedule::max_k; ++j) {
        ++dspark_tested_[j];
        if (pending_->inputs[j] != pending_->drawn[j - 1]) break;
        ++dspark_agree_[j];
      }
    }
    if (verifies_ % 64 == 0) {  // progress while serving (the close line has the totals)
      std::fprintf(stderr, "[v41-speculation] verifies=%llu rows=%llu kept=%llu usable=%llu draft_hits=%llu",
                   static_cast<unsigned long long>(verifies_), static_cast<unsigned long long>(verify_rows_),
                   static_cast<unsigned long long>(kept_rows_), static_cast<unsigned long long>(usable_rows_),
                   static_cast<unsigned long long>(draft_hits_));
      if (dspark_verifies_ != 0) {
        std::ostringstream line;
        line << ' ';
        describe_dspark(line);
        std::fputs(line.str().c_str(), stderr);
      }
      std::fputc('\n', stderr);
    }
    if (hooks_.on_verify_stats) hooks_.on_verify_stats(pending_->bound, rows, draft_hit);
  }

  void note_activity(std::size_t slot) {
    activity_.at(slot) = ++events_;
  }
  // ---- J1 helpers (both ranks unless noted) ----
  // Rank 0: `other` decodes concurrently (a live request with recent token
  // work), its drafts sit at its position and anchor on the token its request
  // feeds next, and it may consume at least one more result.
  [[nodiscard]] bool passenger(std::size_t other) const {
    const auto& live = live_.at(other);
    const auto& drafts = drafts_.at(other);
    const auto window = schedule_ ? schedule_->config().concurrent_window : DsparkScheduleConfig{}.concurrent_window;
    if (!live || !drafts || activity_.at(other) == 0 || events_ - activity_.at(other) >= window) return false;
    const auto at = hooks_.state_snapshot(other).position;
    if (drafts->anchor + 1 != at || at + 1 > states_.capacity(other)) return false;
    const auto& carried = ahead_.at(other);
    const auto used = carried ? carried->inputs.size() - carried->next : 0;
    if (used + 1 > live->remaining) return false;
    if (carried && (carried->end != at || std::find(live->eos.begin(), live->eos.end(), carried->drawn.back()) !=
                                               live->eos.end()))
      return false;
    return drafts->token == (carried ? carried->drawn.back() : live->next);
  }
  // Rank 0: the active slot's rows of a joint verify: a checkpoint wanted at
  // its position first, then [token, d_1 .. d_k], k by the throughput rule
  // under `cap` rows, the slot's capacity and the next checkpoint boundary
  // (k = 0 without drafts anchored on `token`).
  JointBank joint_bank(std::size_t slot, std::int64_t token, const std::optional<SamplingWords>& sampling,
                       std::size_t cap) {
    require(states_.active() == slot && cap >= 1, "J1 joint bank differs");
    if (const auto kind = states_.wanted(position())) {
      send(session_checkpoint, 0, {static_cast<std::int64_t>(*kind)});
      states_.checkpoint(*kind);
      complete_bank();
    }
    JointBank bank;
    bank.slot = slot;
    bank.position = position();
    bank.inputs.assign(1, token);
    bank.sampling = sampling;
    const auto at = bank.position;
    require(at + 1 <= states_.capacity(slot), "J1 joint bank exceeds its slot");
    const auto& drafts = drafts_.at(slot);
    std::size_t rows = 1;
    if (drafts && drafts->anchor + 1 == at && drafts->token == token && drafts->count != 0)
      rows = std::min({cap, static_cast<std::size_t>(states_.capacity(slot) - at), drafts->count + 1});
    rows = std::min<std::size_t>(rows, states_.next_boundary(at, at + rows) - at);
    // D2: a joint verify is concurrent by definition, so DSPARK_CONCURRENT_K caps
    // every bank as it caps an interleaved single verify (dspark_inputs). Before
    // D2 the per-bank cap max_verify_rows / banks (4 at two banks) hid that this
    // path never applied it; at 16 rows it is 8 per bank.
    if (const auto ck = schedule_->config().concurrent_k; ck + 1 < rows) {
      rows = ck + 1;
      ++concurrent_caps_;
    }
    const auto k = rows < 2 ? 0
                            : schedule_->choose({drafts->drafts.data(), drafts->count},
                                                {drafts->confidence.data(), drafts->count}, rows - 1);
    // k_hist[0] counts the rule's choices only (not a bank without drafts here).
    if (rows >= 2 || (drafts && drafts->anchor + 1 == at && drafts->token == token && drafts->count != 0))
      ++dspark_k_hist_.at(k);
    if (k != 0)
      bank.inputs.insert(bank.inputs.end(), drafts->drafts.begin(),
                         drafts->drafts.begin() + static_cast<std::ptrdiff_t>(k));
    return bank;
  }
  // The acceptance bound of one bank's rows (the verify rule) and the
  // counters (rows >= 2: DSpark agreement per draft position).
  std::size_t observe_joint(const std::vector<std::int64_t>& inputs, const std::vector<std::int64_t>& drawn) {
    require(!drawn.empty() && drawn.size() <= inputs.size(), "J1 joint verify returned no rows");
    auto padded = drawn;
    padded.resize(inputs.size(), -1);
    const auto bound = accepted_rows(inputs, padded, drawn.size());
    joint_rows_ += inputs.size();
    usable_rows_ += drawn.size();
    if (inputs.size() >= 2) {
      ++dspark_verifies_;
      if (inputs[1] == drawn[0]) ++draft_hits_;
      for (std::size_t j = 1; j < inputs.size() && j <= drawn.size() && j <= DsparkSchedule::max_k; ++j) {
        ++dspark_tested_[j];
        if (inputs[j] != drawn[j - 1]) break;
        ++dspark_agree_[j];
      }
    }
    return bound;
  }
  [[nodiscard]] static std::size_t reach_rows(std::size_t bound, const std::vector<std::int64_t>& drawn,
                                              DecodeReach reach) {
    std::size_t rows = 1;
    while (rows < bound && rows < reach.remaining &&
           std::find(reach.eos.begin(), reach.eos.end(), drawn[rows - 1]) == reach.eos.end())
      ++rows;
    return rows;
  }
  // Every rank: the JOINT_COMMIT (rank 0 sends it) of `banks`' kept rows, the
  // drawn token each bank's request feeds next, then each bank's draft step
  // over its kept rows (the JOINT_VERIFY's order).
  void commit_joint(std::span<JointBank> banks, bool leader) {
    if (leader) {
      payload_.assign(1, static_cast<std::int64_t>(banks.size()));
      for (const auto& bank : banks) {
        payload_.insert(payload_.end(), {static_cast<std::int64_t>(bank.slot), static_cast<std::int64_t>(bank.kept)});
        payload_.insert(payload_.end(), bank.drawn.begin(), bank.drawn.begin() + static_cast<std::ptrdiff_t>(bank.kept));
      }
      transmit(session_joint_commit, session_draft, position(), payload_);
    }
    std::array<std::size_t, joint_bank_limit> kept{};
    for (std::size_t b = 0; b < banks.size(); ++b) kept[b] = banks[b].kept;
    hooks_.joint_commit({kept.data(), banks.size()});
    for (const auto& bank : banks) {
      const auto last = bank.drawn[bank.kept - 1];
      if (bank.slot == states_.active()) last_token_ = last;
      else bank_->states[bank.slot].last_drawn_token = last;
      kept_rows_ += bank.kept;
      if (bank.inputs.size() >= 2) dspark_kept_ += bank.kept;
    }
    for (const auto& bank : banks) {
      const auto last = bank.drawn[bank.kept - 1];
      drafts_.at(bank.slot) =
          draft_rows(bank.slot, bank.position + bank.kept - 1, last, bank.kept, true, Clock::now(), bank.sampling);
    }
    complete_bank();
  }
  // The consumed position of a slot with carried rows (no limit without).
  [[nodiscard]] std::uint64_t consumed_limit(std::size_t slot) const {
    const auto& ahead = ahead_.at(slot);
    if (!ahead) return std::numeric_limits<std::uint64_t>::max();
    return ahead->end - (ahead->inputs.size() - ahead->next);
  }
  // ---- DSpark draft steps and the paired drafter state operations (both ranks)
  using Clock = std::chrono::steady_clock;
  static double ms_since(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
  }
  // The draft step over the `rows` just committed on the active slot: the
  // drafter's window update and, when a token was drawn (`want`), the drafts
  // the slot's next step may verify. Rank 0 times it for the k rule.
  // `sampling`: the words that drew `token` (V2 coupled drafts; nullopt: greedy).
  void run_draft(std::int64_t token, std::size_t rows, bool want,
                 const std::optional<SamplingWords>& sampling = std::nullopt) {
    require(dspark_available(), "session draft without the DSpark drafter on every rank");
    const auto slot = states_.active();
    const auto at = position();
    require(rows >= 1 && at >= rows, "session draft rows differ");
    const auto begin = Clock::now();
    drafts_.at(slot) = draft_rows(slot, at - 1, token, rows, want, begin, sampling);
  }
  // The draft step over rows [anchor - rows + 1, anchor] of `slot`, timed from
  // `begin`; the drafts when a token was drawn. The sampling words reach the
  // drafter only when a token is wanted and every rank negotiated coupled
  // drafts (all ranks decide alike: the words come from the same frames).
  std::optional<Drafts> draft_rows(std::size_t slot, std::uint64_t anchor, std::int64_t token, std::size_t rows,
                                   bool want, Clock::time_point begin,
                                   const std::optional<SamplingWords>& sampling = std::nullopt) {
    // G1: the word precedes every drafter collective but the armed verify's
    // own early step (the followers issue theirs in that order).
    require(!armed_ || in_early_, "G1: a draft step while the go word is undecided");
    ReplicaDraftRequest request{slot, anchor, token, rows, want};
    if (want && sampling && draft_coupled()) {
      request.sampling = sampling;
      ++coupled_drafts_;
    }
    const auto result = hooks_.draft(request);
    if (schedule_) schedule_->observe_draft(ms_since(begin));
    require(result.count <= max_draft_rows, "draft step returned too many rows");
    if (!want || result.count == 0) return std::nullopt;
    return Drafts{anchor, token, result.count, result.drafts, result.confidence};
  }
  // M14, every rank right after a DSpark verify on a draft_ahead bank: the
  // draft step the COMMIT would run if it keeps all `bound` accepted rows
  // (the verify's provisional rows 0 .. bound-1, whose main_hidden export is
  // the verify's; the target's state is not touched). Its drafts wait in the
  // pending verify until the COMMIT (finish_early); the drafter rows it
  // overwrites are saved first when a shorter COMMIT is possible (bound >= 2).
  void draft_early() {
    auto& pending = *pending_;
    const auto rows = pending.bound;
    require(dspark_available() && pending.dspark && rows >= 1 && rows <= pending.drawn.size() &&
                position() >= pending.inputs.size() && states_.active() == pending.slot && !pending.early,
            "DSpark early draft step differs");
    const auto start = position() - pending.inputs.size();  // the verify's first row
    const auto begin = Clock::now();
    if (rows >= 2) hooks_.draft_save(pending.slot, start, rows);
    in_early_ = true;
    std::optional<Drafts> drafts;
    try {
      drafts = draft_rows(pending.slot, start + rows - 1, pending.drawn[rows - 1], rows, true, begin, pending.sampling);
    } catch (...) {
      in_early_ = false;
      throw;
    }
    in_early_ = false;
    pending.early = Early{rows, std::move(drafts)};
    ++early_drafts_;
  }
  // After the COMMIT's hooks_.commit(kept) (every rank, the same frame): the
  // early step's drafts become the slot's when it kept every accepted row;
  // else the drafter rows are restored and the draft step runs over the kept
  // rows, exactly as without the early step.
  void finish_early(const Early& early, std::int64_t last, std::size_t kept,
                    const std::optional<SamplingWords>& sampling) {
    const auto slot = states_.active();
    drafts_.at(slot).reset();
    if (kept == early.rows) {
      drafts_.at(slot) = early.drafts;
      return;
    }
    require(kept < early.rows && early.rows >= 2, "DSpark early draft step: the kept rows differ");
    hooks_.draft_restore(slot);
    ++redrafts_;
    run_draft(last, kept, true, sampling);
  }
  // V4b measurement (rank 0, no behaviour change): could a follower have
  // started the next verify of a DSpark verify V_n (draft_ahead) without its
  // frames? True when rank 0's next two frames are COMMIT(kept = V_n's bound)
  // and a DSpark VERIFY of the same slot (no SELECT, CHECKPOINT or other frame
  // in between, no boundary cap); k additionally agrees when the T(k) table
  // of V_n's transmit picks the same k under the caps a follower knows.
  struct Chain final {
    std::size_t slot{};
    std::uint64_t frames{};  // frames_ after V_n's VERIFY
    std::size_t bound{}, kept{};
    std::optional<std::size_t> k_snap;
    DsparkSchedule table;
  };
  void observe_chain(std::uint32_t opcode, std::uint32_t flags, std::span<const std::int64_t> values) {
    if (chain_ && frames_ == chain_->frames && opcode == session_commit && !values.empty())
      chain_->kept = static_cast<std::size_t>(values[0]);
    else if (chain_ && frames_ == chain_->frames + 1) {
      ++chain_tested_;
      if (opcode == session_verify && (flags & session_draft) != 0 && chain_->kept == chain_->bound &&
          states_.active() == chain_->slot) {
        ++chain_shape_;
        if (chain_->k_snap && *chain_->k_snap + 1 == chain_rows_) ++chain_k_;
      }
      chain_.reset();
    } else if (chain_) {
      ++chain_tested_;  // another frame first: not predictable
      chain_.reset();
    }
    ++frames_;
  }
  // ---- G1: the go word (docs/plans/deepseek-v41-g1-go-word.md) ----
  // The word: k (bits 0-7; 0 = no-go), slot (8-15), bound (16-23), the bank
  // sequence after the armed VERIFY's transition (24-63), the same on every rank.
  struct Word final {
    std::uint64_t sequence{};
    std::size_t slot{}, bound{}, k{};
  };
  static constexpr std::uint64_t word_sequence_mask = (1ULL << 40) - 1;
  static std::int64_t encode_word(const Word& word) {
    return resident_protocol::word(((word.sequence & word_sequence_mask) << 24) |
                                   (static_cast<std::uint64_t>(word.bound & 0xff) << 16) |
                                   (static_cast<std::uint64_t>(word.slot & 0xff) << 8) | (word.k & 0xff));
  }
  static Word decode_word(std::int64_t value) {
    const auto bits = resident_protocol::bits(value);
    return Word{bits >> 24, static_cast<std::size_t>((bits >> 8) & 0xff), static_cast<std::size_t>((bits >> 16) & 0xff),
                static_cast<std::size_t>(bits & 0xff)};
  }
  // Rank 0: the DSpark verify whose word is open.
  struct Armed final {
    std::uint64_t sequence{};
    std::size_t slot{}, bound{};
    std::optional<SamplingWords> sampling{};
    bool kept_ok{};  // its COMMIT kept every accepted row (no redraft)
  };
  void issue_word(std::size_t k) {
    require(!deferred_, "G1: the word before the deferred draft step");
    const Word word{armed_->sequence, armed_->slot, armed_->bound, k};
    armed_.reset();
    trace_word('W', word);
    if (k != 0) ++go_words_; else ++nogo_words_;
    hooks_.word_begin(encode_word(word));
  }
  // Followers: the cycle waiting for its word, and a verify run from a go word
  // until its frames (COMMIT_n, then VERIFY_{n+1}) confirmed it.
  struct Await final {
    std::uint64_t sequence{};
    std::size_t slot{}, bound{};
    std::uint64_t commit_position{}, verify_position{};  // the frames' positions
  };
  struct GoRun final {
    std::uint64_t commit_position{}, verify_position{};
    std::vector<std::int64_t> commit_drawn, inputs;
    std::optional<SamplingWords> sampling{};
    std::int64_t last{-1};
    bool commit_checked{};
  };
  void arm_await() {
    // Raw frames still queued from the last wait belong to this cycle: they go
    // through this wait again, in order, ahead of the link.
    while (!held_.empty()) {
      require(!held_.back().decoded, "G1: a decoded frame queued across cycles");
      inbox_.push_front(std::move(held_.back().command));
      held_.pop_back();
    }
    const auto rows = pending_->inputs.size();
    await_.emplace(Await{bank_->sequence, pending_->slot, pending_->bound, position(), position() - rows + pending_->bound});
    hooks_.word_begin(0);  // the broadcast completes when rank 0 issues its word
  }
  // While a go run's frames are due they describe rank 0's positions.
  [[nodiscard]] std::uint64_t frame_position() const {
    if (!go_) return position();
    return go_->commit_checked ? go_->verify_position : go_->commit_position;
  }
  // The wait: the word and the link, polled together (tight for the first
  // 20 ms, then 1 ms steps). Only frames whose transition and checks need no
  // earlier handler are decoded here: HEALTH (answered at once) and the armed
  // verify's own plain COMMIT (its kept tokens fix the bank's last drawn
  // token). The first other frame is the decider (rank 0 issued the word
  // before it): from it on every frame is held RAW and decoded in order at
  // replay, after the handlers before it ran (a TRUNCATE's checkpoint, a RUN's
  // greedy check and a JOINT_VERIFY's per-bank checks read handler state).
  void await_word(ControlLink& link, const MemoryGuard* guard) {
    const auto begin = Clock::now();
    for (;;) {
      if (const auto word = hooks_.word_ready()) {
        apply_word(*word);
        return;
      }
      Command raw;
      if (!inbox_.empty()) {  // frames of this cycle received during the last one's wait: in order, first
        raw = std::move(inbox_.front());
        inbox_.pop_front();
      } else {
        const bool fast = ms_since(begin) < 20.0;  // the word's expected window; the core is idle anyway
        if (!link.pending(std::chrono::milliseconds(fast ? 0 : 1))) {
          if (fast) std::this_thread::yield();
          continue;
        }
        raw = receive_long(link, resident_protocol::bound(*bank_));
      }
      const bool raw_mode = !held_.empty() && !held_.back().decoded;
      if (!raw_mode) {
        Command command;
        try {
          command = resident_protocol::decode(*bank_, raw);  // pure: the bank is untouched
        } catch (const std::exception& error) {
          throw std::runtime_error(describe_decode_failure("G1 wait", raw, error));
        }
        const bool ahead = command.opcode == session_health ||
                           (command.opcode == session_commit && held_.empty() &&
                            (command.flags & session_redraft) == 0);
        if (ahead) {
          trace_frame('A', command, bank_->sequence, command.opcode == session_health ? "health" : "commit-ahead");
          validate_checkpoint(command);
          remember_command(command.opcode, bank_->sequence);
          bank_ = resident_protocol::transition(*bank_, command).post;
          if (command.opcode == session_health) {
            answer_health(link, guard, command);
            continue;
          }
          hold_commit(std::move(command));
          continue;
        }
      }
      require(held_.size() < 256, "G1: too many frames before the go word");
      trace_line("H raw position=" + std::to_string(raw.position) + " held=" + std::to_string(held_.size() + 1));
      held_.push_back(Held{std::move(raw), false});
      ++held_frames_;
    }
  }
  // The armed verify's plain COMMIT, decoded and transitioned at arrival: the
  // bank's last drawn token is what complete_bank() would set after its handler
  // (the next frame's greedy check reads it).
  // G1 trace (ReplicaHooks::trace_path).
  void trace_line(const std::string& line) {
    if (hooks_.trace_path.empty() || trace_failed_) return;
    if (trace_ == nullptr) {
      trace_ = std::fopen(hooks_.trace_path.c_str(), "a");
      if (trace_ == nullptr) { trace_failed_ = true; return; }
    }
    if (trace_bytes_ > (64ULL << 20)) return;
    const auto at = std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
    trace_bytes_ += static_cast<std::uint64_t>(std::fprintf(trace_, "%.3f %s\n", at, line.c_str()));
    std::fflush(trace_);
  }
  void trace_frame(char kind, const Command& command, std::uint64_t sequence, const char* source) {
    if (hooks_.trace_path.empty()) return;
    std::ostringstream text;
    text << kind << ' ' << source << " seq=" << sequence << " op=" << command.opcode << " flags=" << command.flags
         << " frame_pos=" << command.position << " pos=" << position() << " active=" << states_.active()
         << " held=" << held_.size() << " inbox=" << inbox_.size() << (await_ ? " await" : "") << (go_ ? " go" : "")
         << (pending_ ? " pending" : "") << " n=" << command.values.size() << " v=";
    for (std::size_t i = 0; i < command.values.size() && i < 12; ++i) text << (i ? "," : "") << command.values[i];
    trace_line(text.str());
  }
  void trace_word(char kind, const Word& word) {
    if (hooks_.trace_path.empty()) return;
    trace_line(std::string(1, kind) + " word seq=" + std::to_string(word.sequence) + " slot=" + std::to_string(word.slot) +
               " bound=" + std::to_string(word.bound) + " k=" + std::to_string(word.k) + " pos=" + std::to_string(position()));
  }
  // G1 diagnostics: a frame the bank refused while the word machinery is on.
  [[nodiscard]] std::string describe_decode_failure(const char* where, const Command& raw,
                                                    const std::exception& error) const {
    std::ostringstream text;
    text << hooks_.label << ' ' << error.what() << " (" << where << ": inner opcode "
         << (raw.values.size() > 3 ? raw.values[2] : -1) << " flags " << (raw.values.size() > 3 ? raw.values[3] : -1)
         << " at " << raw.position << "; bank sequence " << bank_->sequence << " active " << bank_->active
         << " provisional " << bank_->provisional_rows << " last drawn " << bank_->states[bank_->active].last_drawn_token
         << "; held " << held_.size() << " inbox " << inbox_.size() << (await_ ? " awaiting" : "") << (go_ ? " go" : "")
         << "; position " << position() << ")";
    // rank 0's pre-state as the envelope states it vs this rank's bank: sequence, then per slot (gen, pos, last).
    const auto& v = raw.values;
    if (v.size() >= 11) {
      text << " envelope sequence " << resident_protocol::bits(v[1]) << " active " << v[4] - 1;
      for (std::size_t slot = 0; slot < bank_->states.size() && 11 + 5 * slot + 4 < v.size(); ++slot)
        text << " | slot " << slot << " rank0 pos " << v[11 + 5 * slot + 2] << " last " << v[11 + 5 * slot + 4]
             << " here pos " << bank_->states[slot].snapshot.position << " last " << bank_->states[slot].last_drawn_token;
    }
    return text.str();
  }
  void hold_commit(Command command) {
    require(!command.values.empty() && static_cast<std::size_t>(command.values[0]) + 1 == command.values.size(),
            "session commit differs");
    bank_->states[bank_->active].last_drawn_token = command.values.back();
    held_.push_back(Held{std::move(command), true});
    ++held_frames_;
  }
  void answer_health(ControlLink& link, const MemoryGuard* guard, const Command& command) {
    require(command.values.empty() && command.flags == 0, "session health request differs");
    // While a COMMIT decoded ahead still waits for its handler, rank 0 has
    // committed and this rank is still at the provisional end: the position
    // that must agree is the bank's (rank 0's state, which the HEALTH frame's
    // transition already matched), not this rank's state.
    require(bank_->states[bank_->active].snapshot.position == command.position,
            "TP2 ranks disagree on the session position (health while awaiting the go word)");
    require(guard != nullptr || hooks_.memory_snapshot, "session health requires a Worker memory guard");
    const auto memory = hooks_.memory_snapshot ? hooks_.memory_snapshot() : guard->sample();
    require(memory.available <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
            "session health available bytes exceed the wire range");
    const std::array<std::int64_t, 3> reply{static_cast<std::int64_t>(memory.available), memory.refuse, memory.cancel};
    link.reply(session_health_reply, 0, command.position, reply);
  }
  void apply_word(std::int64_t value) {
    const auto word = decode_word(value);
    trace_word('w', word);
    const auto await = *await_;
    await_.reset();
    require(word.sequence == (await.sequence & word_sequence_mask) && word.slot == await.slot && word.bound == await.bound,
            "G1 go word differs (another cycle, slot or bound)");
    if (word.k == 0) return;
    go_run(word.k, await.commit_position, await.verify_position);
  }
  // A go word: the pending verify's COMMIT as rank 0's frame will state it
  // (every accepted row kept, the early step's drafts), then the next verify
  // from those drafts with the word's k, and its early draft step; the frames
  // are checked against this later (check_go_commit, check_go_verify).
  void go_run(std::size_t k, std::uint64_t commit_position, std::uint64_t verify_position) {
    require(pending_ && pending_->dspark && pending_->early && pending_->early->drafts && position() == commit_position,
            "G1 go run without the pending DSpark verify and its early drafts");
    GoRun run;
    run.commit_position = commit_position;
    run.verify_position = verify_position;
    auto& pending = *pending_;
    const auto kept = pending.bound;
    run.commit_drawn.assign(pending.drawn.begin(), pending.drawn.begin() + static_cast<std::ptrdiff_t>(kept));
    const auto early = std::move(pending.early);
    const auto last = pending.drawn[kept - 1];
    const auto previous_k = pending.inputs.size() - 1;
    const auto verify_ms = pending.ms;
    const auto sampling = pending.sampling;
    const auto slot = pending.slot;
    const auto commit_begin = Clock::now();
    pending_.reset();
    hooks_.commit(kept);
    kept_rows_ += kept;
    dspark_kept_ += kept;
    if (schedule_) schedule_->observe_step(previous_k, verify_ms + ms_since(commit_begin));
    last_token_ = last;
    finish_early(*early, last, kept, sampling);  // kept == early rows: the drafts, no draft step
    require(position() == verify_position && states_.active() == slot, "G1 go run: the committed position differs");
    const auto& drafts = drafts_.at(slot);
    require(drafts && drafts->anchor + 1 == position() && drafts->token == last && k <= drafts->count &&
                k + 1 <= hooks_.max_verify_rows && position() + k + 1 <= states_.capacity(slot) &&
                states_.next_boundary(position(), position() + k + 1) == position() + k + 1 &&
                !states_.wanted(position()),
            "G1 go run: k exceeds the drafts, the span, a checkpoint boundary or a wanted checkpoint");
    run.inputs.assign(1, last);
    run.inputs.insert(run.inputs.end(), drafts->drafts.begin(), drafts->drafts.begin() + static_cast<std::ptrdiff_t>(k));
    run.sampling = sampling;
    run.last = last;
    drafts_.at(slot).reset();
    last_token_ = -1;
    const auto verify_begin = Clock::now();
    auto drawn = hooks_.verify(run.inputs, sampling);
    require(!drawn.empty() && drawn.size() <= run.inputs.size(), "verify returned no rows");
    pending_.emplace(Pending{slot, run.inputs, std::move(drawn), 0, 0, true, ms_since(verify_begin)});
    pending_->sampling = sampling;
    observe_verify();
    draft_early();
    ++word_runs_;
    trace_line("G k=" + std::to_string(k) + " commit_position=" + std::to_string(commit_position) +
               " verify_position=" + std::to_string(verify_position) + " now=" + std::to_string(position()));
    go_.emplace(std::move(run));
  }
  void check_go_commit(const Command& command) {
    const auto& values = command.values;
    require(!values.empty() && static_cast<std::size_t>(values[0]) == go_->commit_drawn.size() &&
                values.size() == 1 + go_->commit_drawn.size() &&
                std::equal(values.begin() + 1, values.end(), go_->commit_drawn.begin()) &&
                (command.flags & session_draft) != 0 && (command.flags & session_redraft) == 0,
            "G1: the COMMIT differs from the verify run from the go word");
    bank_->states[bank_->active].last_drawn_token = values.back();  // as the hold path sets it
    go_->commit_checked = true;
  }
  void check_go_verify(const Command& command) {
    require(go_->commit_checked, "G1: the VERIFY arrived before its COMMIT");
    const auto& values = command.values;
    const bool vcheck = (command.flags & session_check_greedy) != 0;
    const bool vsample = (command.flags & session_sample) != 0;
    const auto rows = go_->inputs.size();
    require((command.flags & session_draft) != 0 && vcheck && !values.empty() &&
                static_cast<std::size_t>(values[0]) == rows &&
                values.size() == 1U + rows + 1U + (vsample ? 3U : 0U) &&
                std::equal(values.begin() + 1, values.begin() + 1 + static_cast<std::ptrdiff_t>(rows), go_->inputs.begin()) &&
                values[1 + static_cast<std::ptrdiff_t>(rows)] == go_->last && vsample == go_->sampling.has_value() &&
                (!vsample || std::equal(values.begin() + 2 + static_cast<std::ptrdiff_t>(rows), values.end(),
                                        go_->sampling->begin())),
            "G1: the VERIFY differs from the verify run from the go word");
    go_.reset();
  }
  // V4b, rank 0: hooks_.warm with the next verify's candidate inputs.
  void warm_next(const std::optional<Drafts>& drafts) {
    if (!hooks_.warm || !drafts || drafts->count == 0 || hooks_.max_verify_rows < 2) return;
    std::array<std::int64_t, max_draft_rows + 1> tokens{};
    tokens[0] = drafts->token;
    const auto k = std::min(drafts->count, hooks_.max_verify_rows - 1);
    std::copy_n(drafts->drafts.begin(), k, tokens.begin() + 1);
    hooks_.warm(drafts->anchor + 1, std::span<const std::int64_t>(tokens.data(), k + 1));
    ++warmed_;
  }
  // The drafts for `slot` at position `at` with inputs [t, d_1 .. d_k]?
  [[nodiscard]] bool drafts_match(std::size_t slot, std::uint64_t at, std::span<const std::int64_t> inputs) const {
    const auto& drafts = drafts_.at(slot);
    return drafts && drafts->anchor + 1 == at && !inputs.empty() && inputs[0] == drafts->token &&
           inputs.size() - 1 <= drafts->count &&
           std::equal(inputs.begin() + 1, inputs.end(), drafts->drafts.begin());
  }
  void draft_reset(std::size_t slot) {
    drafts_.at(slot).reset();
    if (dspark_available()) hooks_.draft_clear(slot);
  }
  void draft_truncate(std::size_t slot, std::uint64_t at) {
    drafts_.at(slot).reset();
    if (dspark_available()) hooks_.draft_truncate(slot, at);
  }
  void draft_fork(std::size_t source, std::size_t target, std::uint64_t at) {
    drafts_.at(target).reset();
    if (dspark_available()) hooks_.draft_fork(source, target, at);
  }

  void require(bool condition, const std::string& why) const {
    if (!condition) throw std::runtime_error(hooks_.label + " " + why);
  }

  // Rank 0: each follower's reply in rank order (rank f + 1 for index f).
  template <class Read> void for_each_follower(Read&& read) const {
    const auto count = link_->followers();
    require(count >= 1, "control link has no follower");
    for (std::size_t follower = 0; follower < count; ++follower) read(follower);
  }
  [[nodiscard]] std::string follower_name(std::size_t follower) const {
    return link_ && link_->followers() == 1 ? std::string("the follower")
                                            : "rank " + std::to_string(follower + 1);
  }

  void require_negotiated() const {
    require(!command_failed_, "command lane failed");
    require(!word_failed_, "G1 go word failed");
    require(!joint_failed_ && !joint_inflight_, "joint lane failed or in flight");
    require(!hooks_.state_snapshot || bank_.has_value(), "resident bank requires negotiation");
  }

  resident_protocol::Bank initial_bank() const {
    const bool want_spec = can_speculate();
    require(want_spec || (!hooks_.verify && !hooks_.commit && hooks_.max_verify_rows == 0),
            "resident bank excludes speculation");
    resident_protocol::Bank bank;
    bank.max_run_tokens = hooks_.max_run_tokens;
    bank.features = (hooks_.prefill ? resident_protocol::prefill : 0) |
                    (hooks_.chunk ? resident_protocol::chunk : 0) |
                    (hooks_.draw ? resident_protocol::sampling : 0);
    if (want_spec) bank.features |= resident_protocol::speculate;
    if (can_draft()) bank.features |= resident_protocol::dspark;
    if (can_draft() && hooks_.draft_ahead) bank.features |= resident_protocol::draft_ahead;
    if (can_draft() && hooks_.draft_coupled) bank.features |= resident_protocol::dspark_coupled;
    if (can_draft() && hooks_.draft_ahead && hooks_.go_word) bank.features |= resident_protocol::go_word;
    if (can_draft() && hooks_.joint_verify) bank.features |= resident_protocol::joint_verify;
    if (hooks_.max_joint_rows) {
      bank.version = 2;
      bank.max_joint_rows = hooks_.max_joint_rows;
      bank.features |= resident_protocol::joint;
    }
    bank.active = states_.active();
    require(resident_protocol::bank_count(states_.slot_count()), "resident bank count differs");
    for (std::size_t slot = 0; slot < states_.slot_count(); ++slot) {
      const auto snapshot = hooks_.state_snapshot(slot);
      require(snapshot.max_positions == states_.capacity(slot), "resident capacity differs");
      bank.states.push_back({snapshot, -1});
    }
    static_cast<void>(resident_protocol::hello(bank));
    require(position() == 0, "resident initial position differs");
    return bank;
  }

  // Every mutation completes explicitly, before a token callback or return.
  void validate_inventory() const {
    require(bank_.has_value(), "resident bank missing");
    require(states_.active() == bank_->active && states_.slot_count() == bank_->states.size(),
            "resident post active state differs");
    for (std::size_t slot = 0; slot < bank_->states.size(); ++slot)
      require(hooks_.state_snapshot(slot) == bank_->states[slot].snapshot &&
                  states_.capacity(slot) == bank_->states[slot].snapshot.max_positions,
              "resident post snapshot differs");
    require(position() == bank_->states[bank_->active].snapshot.position,
            "resident post position differs");
  }

  void complete_bank() {
    if (!bank_) return;
    // G1: while frames wait in held_ (decoded, their handlers still due) the
    // bank is ahead of the state by exactly those frames; while a verify run
    // from the word awaits its frames the state is ahead of the bank; in both
    // cases the inventory settles with the last of those frames, and the
    // bank's last drawn token is the held COMMIT's (set when it decoded).
    // Raw held frames transition at replay, so they leave the bank in step:
    // only an ahead-decoded entry (always the first held) or a go run's due
    // frames put the bank and the state apart.
    if (go_ || (!held_.empty() && held_.front().decoded)) return;
    validate_inventory();
    bank_->states[bank_->active].last_drawn_token = last_token_;
    if (command_pending_) {
      const auto values = command_completion();
      if (follower_link_) {
        follower_link_->reply(session_command_complete, 0, position(), values);
      } else {
        require(link_ != nullptr, "command completion link missing");
        for_each_follower([&](std::size_t follower) {
          const auto reply = link_->receive_reply_from(follower);
          require(reply.opcode == session_command_complete && reply.flags == 0 &&
                      reply.position == position() &&
                      reply.values == std::vector<std::int64_t>(values.begin(), values.end()),
                  "command completion of " + follower_name(follower) + " differs");
        });
      }
      command_pending_.reset();
    }
  }

  std::array<ReplicaJointRow, model_service::max_joint_rows>
  joint_inputs(std::span<const model_service::JointDecodeRow> rows) const {
    require(rows.size() >= 2 && rows.size() <= max_joint_rows(), "joint extent differs");
    require(!hooks_.poisoned(), "joint state poisoned");
    std::array<ReplicaJointRow, model_service::max_joint_rows> inputs{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      require(r.sampling.greedy() || (hooks_.encode && can_sample()), "joint sampling unavailable");
      const auto sampling = hooks_.encode ? hooks_.encode(r.sampling) : std::nullopt;
      require(r.sampling.greedy() || sampling.has_value(), "joint sampling encoding differs");
      inputs[i] = {r.slot, r.generation, r.position, r.token, sampling};
    }
    return inputs;
  }

  void finish_joint(std::span<const ReplicaJointRow> rows, const model_service::JointDecodeResult& result) {
    resident_joint_protocol::validate_result(rows, result);
    validate_inventory(); // Includes active and every nonparticipant.
    for (std::size_t i = 0; i < rows.size(); ++i)
      bank_->states[rows[i].slot].last_drawn_token = result.rows[i].token;
    last_token_ = bank_->states[bank_->active].last_drawn_token;
    steps_ += rows.size(); // One committed input per row, as on the scalar path.
    complete_bank();
  }

  void validate_checkpoint(const Command& command) const {
    if (command.opcode == session_fork) {
      const auto source = static_cast<std::size_t>(command.values[1]);
      const auto at = static_cast<std::uint64_t>(command.values[2]);
      require(at == 0 || (!states_.lost(source) && states_.best(source, at) == at),
              "resident fork checkpoint differs");
    } else if (command.opcode == session_truncate) {
      const auto at = static_cast<std::uint64_t>(command.values[0]);
      require(states_.best(states_.active(), at) == at, "resident rollback checkpoint differs");
    }
  }

  void transmit(std::uint32_t opcode, std::uint32_t flags, std::uint64_t at,
                std::span<const std::int64_t> values) {
    require(!deferred_, "a frame while a deferred draft step is outstanding");
    require_negotiated();
    // G1: the armed verify's own COMMIT that keeps every accepted row (no
    // redraft) leaves the word open; HEALTH decides nothing; any other frame
    // settles no-go before it is sent (verify() settles its own frame above).
    if (armed_) {
      if (opcode == session_commit && (flags & session_redraft) == 0) armed_->kept_ok = true;
      else if (opcode != session_health) issue_word(0);
    }
    if (opcode != session_health) observe_chain(opcode, flags, values);
    if (bank_) {
      complete_bank();
      const Command inner{opcode, flags, at, {values.begin(), values.end()}};
      const auto envelope = resident_protocol::encode(*bank_, inner);
      validate_checkpoint(inner);
      const auto post = resident_protocol::transition(*bank_, inner).post;
      trace_frame('T', inner, bank_->sequence, "send");
      if (link_) {
        send_long(*link_, envelope.opcode, envelope.flags, envelope.position, envelope.values);
        remember_command(opcode, bank_->sequence);
      }
      bank_ = post;
    } else if (link_) {
      send_long(*link_, opcode, flags, at, values);
    }
  }

  void send(std::uint32_t opcode, std::uint32_t flags,
            std::initializer_list<std::int64_t> values) {
    transmit(opcode, flags, position(), {values.begin(), values.size()});
  }

  void state_only(std::span<const std::int64_t> tokens) {
    if (tokens.size() == 1) {
      step(tokens[0], false, std::nullopt);
      return;
    }
    require(static_cast<bool>(hooks_.chunk), "session runs one token per forward");
    // One state-only chunk; rank 1 replays the same chunk from the link.
    transmit(session_chunk, 0, position(), tokens);
    hooks_.chunk(tokens);
    last_token_ = -1;
    complete_bank();
    ++steps_;
  }

  // Layer-major prefill, bounded by the active slot's checkpoint buffers.
  // All captures in one transaction may be open together. Split before their
  // count would exceed the slot's limit, preserving every hint and both ranks'
  // identical token sequence. Adjacent hints can produce a one-token piece.
  std::size_t layer_major(std::span<const std::int64_t> body) {
    const auto begin = position();
    auto end = begin + body.size();
    if (const auto kind = states_.wanted(begin)) {
      send(session_checkpoint, 0, {static_cast<std::int64_t>(*kind)});
      states_.checkpoint(*kind);
      complete_bank();
    }
    checkpoints_.clear();
    for (auto at = states_.next_boundary(begin, end);; at = states_.next_boundary(at, end)) {
      if (const auto kind = states_.wanted(at)) {
        const auto limit = states_.checkpoint_limit(states_.active());
        require(limit != 0, "session checkpoint requested with zero budget");
        if (checkpoints_.size() == limit) {
          end = checkpoints_.back().first;
          body = body.first(static_cast<std::size_t>(end - begin));
          break;
        }
        checkpoints_.emplace_back(at, static_cast<std::int64_t>(*kind));
      }
      if (at == end) break;
    }
    // The resident wire contract requires at least two prefill rows. A single
    // row uses the ordinary exact step and publishes its boundary checkpoint.
    if (body.size() == 1) {
      step(body.front(), false, std::nullopt);
      if (const auto kind = states_.wanted(position())) {
        send(session_checkpoint, 0, {static_cast<std::int64_t>(*kind)});
        states_.checkpoint(*kind);
        complete_bank();
      }
      return 1;
    }
    if (link_ || bank_) {
      payload_.clear();
      payload_.push_back(static_cast<std::int64_t>(checkpoints_.size()));
      for (const auto& [at, kind] : checkpoints_) {
        payload_.push_back(static_cast<std::int64_t>(at));
        payload_.push_back(kind);
      }
      payload_.insert(payload_.end(), body.begin(), body.end());
      transmit(session_prefill, dspark_on_ ? session_draft : 0U, begin, payload_);
    }
    drafts_.at(states_.active()).reset();
    hooks_.prefill(body, checkpoints_);
    last_token_ = -1;
    // The window update of the body's last rows (no token drawn: no drafts).
    if (dspark_on_) run_draft(body.back(), body.size(), false);
    complete_bank();
    ++steps_;
    return body.size();
  }

  // One token. A wanted token is drawn with the request's sampling
  // parameters (the last row of a chunked prefill arrives here too).
  std::int64_t step(std::int64_t token, bool want_token,
                    const std::optional<SamplingWords>& sampling) {
    CompletionScope completion_scope(*this);
    const bool sample = want_token && sampling.has_value();
    const bool traced = step_trace_.enabled();
    const bool draft = dspark_on_;
    const auto trace_begin = traced || draft ? Clock::now() : Clock::time_point{};
    // T(0) is the plain step the k rule chose over a verify (M9c: not the
    // first step after a prefill, a capped boundary or a slot without drafts,
    // whose walls are not what choosing k = 0 costs).
    bool time_plain = false;
    if (draft && want_token && schedule_ && plain_choice_) {
      time_plain = plain_choice_->first == states_.active() && plain_choice_->second == position();
      plain_choice_.reset();
    }
    if (link_ || bank_) {
      std::array<std::int64_t, 5> values{token};
      std::size_t count = 1;
      const bool check = last_token_ >= 0;
      if (check) values[count++] = last_token_;
      if (sample) {
        std::copy(sampling->begin(), sampling->end(), values.begin() + count);
        count += 3;
      }
      transmit(session_run,
                  (want_token ? session_want_greedy : 0U) | (check ? session_check_greedy : 0U) |
                      (sample ? session_sample : 0U) | (draft ? session_draft : 0U),
                  position(), std::span<const std::int64_t>(values.data(), count));
    }
    last_token_ = -1;
    drafts_.at(states_.active()).reset();
    const auto trace_sent = traced ? Clock::now() : trace_begin;
    auto result = hooks_.step(token, want_token);
    const auto trace_stepped = traced ? Clock::now() : trace_begin;
    if (sample) result = hooks_.draw(*sampling, position());
    if (want_token) last_token_ = result;
    if (want_token) note_activity(states_.active());
    if (draft) {
      // T(0) of the k rule: the plain decode step (the draft step is timed on its own).
      if (time_plain) schedule_->observe_step(0, ms_since(trace_begin));
      run_draft(want_token ? result : token, 1, want_token, sample ? sampling : std::nullopt);
      if (want_token) warm_next(drafts_.at(states_.active()));
    }
    complete_bank();
    if (want_token && on_token_step) on_token_step();
    ++steps_;
    if (traced) step_trace_.record(trace_begin, trace_sent, trace_stepped, std::chrono::steady_clock::now());
    return result;
  }

  // Opt-in wall split of step() (profiling; /dev/shm/mirage-step-trace, checked
  // every 256 steps): transmit to the followers, the model step, the draw +
  // completion + token hook. Reported every 256 steps.
  struct ReplicaStepTrace final {
    using Clock = std::chrono::steady_clock;
    bool on{};
    std::uint64_t checks{}, steps{};
    double transmit_ms{}, step_ms{}, after_ms{};
    bool enabled() {
      if (checks++ % 256 == 0) {
        const bool now = ::access("/dev/shm/mirage-step-trace", F_OK) == 0;
        if (now != on) *this = ReplicaStepTrace{};
        on = now;
      }
      return on;
    }
    static double ms(Clock::time_point a, Clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    }
    void record(Clock::time_point begin, Clock::time_point sent, Clock::time_point stepped, Clock::time_point end) {
      transmit_ms += ms(begin, sent);
      step_ms += ms(sent, stepped);
      after_ms += ms(stepped, end);
      if (++steps % 256 == 0) {
        const auto n = static_cast<double>(steps);
        std::fprintf(stderr, "[replica-trace] steps=%llu transmit_ms=%.3f step_ms=%.3f after_ms=%.3f (per step, cumulative mean)\n",
                     static_cast<unsigned long long>(steps), transmit_ms / n, step_ms / n, after_ms / n);
      }
    }
  };
  ReplicaStepTrace step_trace_;

  States& states_;
  ControlLink* link_;
  ReplicaHooks hooks_;
  std::optional<resident_protocol::Bank> bank_;
  bool joint_failed_{}, joint_inflight_{};
  bool command_failed_{};
  ControlLink* follower_link_{}; // borrowed for follow() and fail-stop
  std::optional<std::pair<std::uint64_t, std::uint32_t>> command_pending_;
  // Last token returned by a step that wanted one (greedy or sampled).
  std::int64_t last_token_{-1};
  std::uint64_t steps_{};
  std::vector<std::pair<std::uint64_t, std::int64_t>> checkpoints_;
  std::vector<std::int64_t> payload_;
  // The last verify until its commit: inputs d_0 .., drawn t_0 .. t_{J-1},
  // bound = the rows the acceptance rule keeps, served = rows returned so far
  // (rank 0; rank 1 learns the kept count from COMMIT).
  struct Pending final {
    std::size_t slot{};
    std::vector<std::int64_t> inputs, drawn;
    std::size_t bound{}, served{};
    bool dspark{};  // the inputs were DSpark drafts (session_draft on the VERIFY)
    double ms{};    // the verify's wall, for T(k) (rank 0: the k rule; followers: the report)
    std::size_t reach{1};  // rank 0: rows its request consumes at most (DecodeReach; >= served)
    std::optional<Early> early{};  // M14: every rank, a DSpark verify on a draft_ahead bank
    // The words that drew the verify's rows (nullopt: greedy): the COMMIT's and
    // the early step's draft steps anchor on one of them (V2 coupled drafts).
    std::optional<SamplingWords> sampling{};
    // drawn, padded to the input count (rows >= J are never compared: J bounds the rule).
    [[nodiscard]] std::vector<std::int64_t> drawn_padded() const {
      auto result = drawn;
      result.resize(inputs.size(), -1);
      return result;
    }
  };
  std::optional<Pending> pending_;
  // Rows of `pending` its request consumes at most: row 0 always; row j >= 1
  // only if j < bound, j < remaining and none of t_0 .. t_{j-1} is an EOS (the
  // engine stops at an EOS result and after `remaining` results).
  [[nodiscard]] static std::size_t reach_rows(const Pending& pending, DecodeReach reach) {
    std::size_t rows = 1;
    while (rows < pending.bound && rows < reach.remaining &&
           std::find(reach.eos.begin(), reach.eos.end(), pending.drawn[rows - 1]) == reach.eos.end())
      ++rows;
    return rows;
  }

  std::uint64_t verifies_{}, verify_rows_{}, kept_rows_{}, usable_rows_{}, draft_hits_{};
  std::uint64_t early_drafts_{}, redrafts_{}, coupled_drafts_{};
  // V4b (rank 0): deferred early draft step outstanding / count; warm calls.
  bool defer_draft_{false}, deferred_{false};
  std::uint64_t deferred_drafts_{}, warmed_{};
  // V4b chain measurement (rank 0): frames sent (HEALTH excluded), the armed
  // verify, the rows of the VERIFY being sent; tested / shape / shape + k.
  std::uint64_t frames_{};
  std::optional<Chain> chain_;
  std::size_t chain_rows_{};
  std::uint64_t chain_tested_{}, chain_shape_{}, chain_k_{};
  // G1: rank 0's open word; followers' wait, held frames and the go run.
  std::optional<Armed> armed_;
  bool in_early_{false}, word_failed_{false};
  std::uint64_t go_words_{}, nogo_words_{};
  std::optional<Await> await_;
  struct Held final {
    Command command;
    bool decoded{};  // decoded and transitioned at arrival (HEALTH / the armed COMMIT); else raw
  };
  std::deque<Held> held_;
  std::deque<Command> inbox_;
  std::FILE* trace_{};
  bool trace_failed_{};
  std::uint64_t trace_bytes_{};  // raw frames received in a wait, re-examined by the next cycle's
  std::optional<GoRun> go_;
  std::uint64_t word_runs_{}, held_frames_{};
  std::vector<std::optional<Drafts>> drafts_;
  // Rank 0 (M9c carry): rows of a slot's last verify committed when another
  // slot's work resolved it, not yet consumed by the engine: row j fed
  // inputs[j] and drew drawn[j]; the slot's position is `end`, the engine's is
  // end - (rows - next).
  struct Ahead final {
    std::vector<std::int64_t> inputs, drawn;
    std::size_t next{};
    std::uint64_t end{};
  };
  std::vector<std::optional<Ahead>> ahead_;
  bool carry_{true};
  std::uint64_t carries_{}, carried_rows_{}, settles_{}, concurrent_caps_{};
  // Rank 0: per slot the event count of its last token work (0: none yet).
  std::vector<std::uint64_t> activity_;
  std::uint64_t events_{};
  // J1 (rank 0): per slot the decoding request's context after its last
  // result (note_decode), the passenger test's input.
  struct Live final {
    std::optional<SamplingWords> sampling;
    std::vector<std::int64_t> eos;
    std::size_t remaining{};  // results it may still consume after `next`'s
    std::int64_t next{-1};    // the token it feeds next
  };
  std::vector<std::optional<Live>> live_;
  std::size_t joint_banks_{};  // rank 0: enable_joint_verify (0: off)
  // Followers: the JOINT_VERIFY until its JOINT_COMMIT.
  struct JointPending final {
    std::array<JointBank, joint_bank_limit> rows{};
    std::size_t count{};
  };
  std::optional<JointPending> joint_pending_;
  std::uint64_t joint_verifies_{}, joint_bank_count_{}, joint_rows_{}, joint_passenger_kept_{};
  double joint_ms_{};
  // Rank 0: the k rule chose the plain step for (slot, position): T(0) times it.
  std::optional<std::pair<std::size_t, std::uint64_t>> plain_choice_;
  bool dspark_on_{};                      // rank 0: enable_dspark()
  std::optional<DsparkSchedule> schedule_;  // rank 0: the k rule and its T(k)
  std::uint64_t dspark_verifies_{}, dspark_kept_{};
  std::array<std::uint64_t, DsparkSchedule::max_k + 1> dspark_k_hist_{}, dspark_tested_{}, dspark_agree_{};
};

// Output-invariant speculative decoding of a slot (speculation.hpp; off by
// default) with one of two drafters: k draft tokens from prompt lookup over
// the slot's history (rank 0's host), or the DSpark drafter every rank runs
// (SessionReplica::enable_dspark; k by DsparkSchedule). Optional AdaptiveSpec
// (C′): shared controller adjusts the lookup's k and FAULT=all (with DSpark
// only the fault gate; the k rule owns k).
enum class DrafterKind { lookup, dspark };
struct SpeculationConfig final {
  bool enabled{false};
  DrafterKind drafter{DrafterKind::lookup};
  DraftConfig draft{2, 5, 3};
  AdaptiveSpecConfig adapt{};
  std::shared_ptr<AdaptiveSpec> controller;
  DsparkScheduleConfig dspark{};
  // SessionReplica::set_carry (MIRAGE_V41_SPEC_CARRY): an interleaved
  // request's switch keeps the verify rows the other request will consume.
  bool carry{true};
  // M14 (MIRAGE_V41_FOLLOWER_AHEAD): ReplicaHooks::draft_ahead
  // (configure_speculation sets it on every rank).
  bool follower_ahead{false};
  // V2 (MIRAGE_V41_DSPARK_COUPLED): ReplicaHooks::draft_coupled.
  bool dspark_coupled{false};
  // V4b (MIRAGE_V41_DRAFT_DEFER, rank 0, cursor stdio, with draft_ahead):
  // SessionReplica::set_defer_draft; the cursor service flushes after writes.
  bool defer_draft{true};
  // G1 (MIRAGE_V41_GO_WORD): ReplicaHooks::go_word (configure_speculation).
  bool go_word{false};
};

// One executor shared by every bank of a replica. Admission precedes all
// checkpoint/state effects; health observation occurs only after completion.
template <class States>
class ReplicaJointExecutor final : public model_service::JointExecutor {
 public:
  explicit ReplicaJointExecutor(SessionReplica<States>& replica, MemoryGuard* guard = nullptr)
      : replica_(replica), guard_(guard) {}
  std::size_t max_rows() const noexcept override { return replica_.max_joint_rows(); }
  void validate(std::span<const model_service::JointDecodeRow> rows) override {
    replica_.validate_joint(rows);
    if (const auto local = replica_.local_memory(); local && local->refuse)
      throw model_service::RequestRejected("Memory Rule H4: pipeline refuses new work");
    if (guard_) {
      guard_->admit();
      std::optional<MemoryGuard::Snapshot> peer;
      try { peer = replica_.peer_memory(); }
      catch (...) { replica_.fail_joint(); throw; }
      if (peer && peer->refuse)
        throw model_service::RequestRejected("Memory Rule H4: Worker refuses joint work");
    }
  }
  model_service::JointDecodeResult run(std::span<const model_service::JointDecodeRow> rows) override {
    validate(rows);
    try {
      auto result = replica_.run_joint(rows);
      if (guard_) if (const auto peer = replica_.peer_memory()) guard_->observe_peer(*peer);
      return result;
    } catch (...) { replica_.fail_joint(); throw; }
  }
  void poison() noexcept override { replica_.fail_joint(); }
 private:
  SessionReplica<States>& replica_;
  MemoryGuard* guard_;
};

// One logical slot of the replica for the generic SessionEngine.
// With speculation, a one-token step whose history has a prompt-lookup draft
// runs as one verify forward; the engine's next calls that feed exactly the
// accepted drafted tokens are answered from it (no forward), and anything else
// commits it first. The engine sees exactly the tokens sequential steps return.
template <class States>
class ReplicaSlotModel final : public model_service::SlotModel {
 public:
  using Replica = SessionReplica<States>;
  // `guard` (optional): Memory Rule H4 admission of every request.
  ReplicaSlotModel(Replica& replica, std::size_t slot, MemoryGuard* guard = nullptr,
                   SpeculationConfig speculation = {},
                   ReplicaJointExecutor<States>* joint = nullptr)
      : replica_(replica), slot_(slot), guard_(guard),
        speculate_(speculation.enabled && speculation.drafter == DrafterKind::lookup && replica.can_speculate()),
        dspark_(speculation.enabled && speculation.drafter == DrafterKind::dspark && replica.can_speculate()),
        lookup_(speculation.draft),
        controller_(speculation.controller && speculation.adapt.enabled ? speculation.controller
                                                                        : nullptr),
        joint_(joint) {
    if (dspark_ && !replica.dspark_enabled())
      throw std::invalid_argument(replica.hooks().label + " DSpark drafter selected without enable_dspark()");
  }

  std::optional<model_service::JointStateSnapshot> joint_state() const override {
    return replica_.joint_state(slot_);
  }
  model_service::JointExecutor* joint_executor() const noexcept override {
    return joint_;
  }
  std::uint64_t max_positions() const override { return replica_.states().capacity(slot_); }
  std::size_t max_run_tokens() const override { return replica_.max_run_tokens(); }
  void reset() override {
    replica_.reset(slot_);
    history_.clear();
    if (speculate_) lookup_.reset();
  }
  // Exact rollback: restore the best checkpoint <= position; the engine
  // replays the kept tokens above it (prefill contract R makes that exact).
  std::uint64_t truncate(std::uint64_t position) override {
    const auto restored = replica_.truncate(slot_, position);
    if (restored < history_.size()) history_.resize(static_cast<std::size_t>(restored));
    if (speculate_) lookup_.truncate(static_cast<std::size_t>(restored));
    return restored;
  }
  void mark_rollback_point(std::uint64_t position, model_service::RollbackHint kind) override {
    replica_.states().hint(slot_, position,
                           static_cast<typename Replica::Kind>(
                               kind == model_service::RollbackHint::shared_prefix
                                   ? checkpoint_shared_prefix
                                   : checkpoint_turn));
  }
  bool state_lost() const override { return replica_.states().lost(slot_); }
  // A slot of the same session starts from another's checkpoint (FORK).
  bool supports_fork() const override { return true; }
  std::uint64_t fork_from(model_service::SlotModel& source, std::uint64_t position) override {
    const auto* origin = dynamic_cast<const ReplicaSlotModel*>(&source);
    if (origin == nullptr || &origin->replica_ != &replica_)
      throw std::runtime_error(replica_.hooks().label + " fork source is not a slot of this session");
    const auto restored = replica_.fork(slot_, origin->slot_, position);
    if (speculating()) {
      if (restored > origin->history_.size())
        throw std::runtime_error(replica_.hooks().label + " fork beyond the source's fed history");
      history_.assign(origin->history_.begin(), origin->history_.begin() + static_cast<std::ptrdiff_t>(restored));
    }
    if (speculate_) {
      lookup_.reset();
      lookup_.append(origin->lookup_.tokens().first(std::min<std::size_t>(restored, origin->lookup_.size())));
    }
    return restored;
  }
  // J1: every run that wants a token records the request's decode context
  // (SessionReplica::note_decode: a passenger of another slot's joint verify).
  std::int64_t run(std::span<const std::int64_t> tokens, bool want_token) override {
    replica_.end_decode(slot_);
    const auto result = run_tokens(tokens, want_token);
    if (want_token) replica_.note_decode(slot_, sampling_, reach(), result);
    return result;
  }
  // The engine retired the slot's request (done, cancelled, failed).
  void end_request() noexcept override { replica_.end_request(slot_); }
  // D3: the next one-token run would be served from the verify's accepted rows.
  bool output_ready(std::int64_t feed) const override { return replica_.pending_ready(slot_, feed); }

 private:
  std::int64_t run_tokens(std::span<const std::int64_t> tokens, bool want_token) {
    if (want_token && tokens.size() == 1)
      if (const auto served = replica_.take_pending(slot_, tokens[0])) {
        if (speculating()) history_.push_back(tokens[0]);
        if (speculate_) lookup_.append(tokens[0]);
        observe_memory(tokens.size());
        return *served;
      }
    // The engine left the rows carried for this slot (M9c): back to its history.
    if (replica_.carried(slot_) != 0) replica_.settle(slot_, history_);
    if (speculating()) history_.insert(history_.end(), tokens.begin(), tokens.end());
    if (speculate_) lookup_.append(tokens);
    // J1: one forward with the other decoding requests' rows (passengers).
    if (dspark_ && want_token && tokens.size() == 1 && replica_.joint_verify_banks() >= 2)
      if (const auto result = replica_.joint_verify(slot_, tokens[0], sampling_, reach())) {
        observe_memory(tokens.size());
        return *result;
      }
    if (dspark_ && want_token && tokens.size() == 1 &&
        replica_.dspark_inputs(slot_, tokens[0], inputs_) >= 2) {
      const auto result = replica_.verify(slot_, inputs_, sampling_, true, reach());
      observe_memory(tokens.size());
      return result;
    }
    if (speculate_ && want_token && tokens.size() == 1) {
      // Lookup indexes with k_max; AdaptiveSpec may use a shorter prefix.
      const std::size_t k_cap =
          controller_ ? std::min(lookup_.config().k, controller_->k()) : lookup_.config().k;
      draft_.resize(lookup_.config().k);
      auto count = lookup_.draft(draft_);
      if (count > k_cap) count = k_cap;
      if (count != 0) {
        inputs_.assign(1, tokens[0]);
        inputs_.insert(inputs_.end(), draft_.begin(), draft_.begin() + static_cast<std::ptrdiff_t>(count));
        const auto result = replica_.verify(slot_, inputs_, sampling_, false, reach());
        observe_memory(tokens.size());
        return result;
      }
    }
    const auto result = replica_.run(slot_, tokens, want_token, sampling_);
    observe_memory(tokens.size());
    return result;
  }

 public:
  bool supports_sampling() const override { return replica_.can_sample(); }
  // The engine's first call of every request, before it touches the slot:
  // Memory Rule H4 refuses new work here.
  void set_sampling(const model_service::SamplingParams& sampling) override {
    // Reject before resolving an old verify, changing sampling, or touching a slot.
    if (const auto local = replica_.local_memory(); local && local->refuse)
      throw model_service::RequestRejected("Memory Rule H4: pipeline refuses new work");
    if (guard_) {
      guard_->admit();
      if (const auto peer = replica_.peer_memory(); peer && peer->refuse)
        throw model_service::RequestRejected("Memory Rule H4: Worker refuses new work");
    }
    // An admitted request or a switch to this one ends any verify still serving
    // tokens: another slot's keeps the rows its request consumes (carry).
    replica_.resolve_for(slot_);
    const auto& encode = replica_.hooks().encode;
    sampling_ = encode ? encode(sampling) : std::nullopt;
  }
  void set_stop_rule(std::span<const std::int64_t> eos_ids, std::size_t remaining) override {
    eos_.assign(eos_ids.begin(), eos_ids.end());
    remaining_ = remaining;
  }

 private:
  // Memory Rule H4 observation after a run: this rank's MemAvailable and one
  // health round trip of the link (ReplicaHooks::health_observe_every).
  void observe_memory(std::size_t tokens) {
    // Query only after the entire run completed on both ranks. A pending
    // verify remains provisional; the engine stops at its normal boundary.
    if (!guard_) return;
    const auto every = std::max<std::uint32_t>(1, replica_.hooks().health_observe_every);
    if (tokens == 1 && ++observed_steps_ % every != 0) return;
    if (const auto local = replica_.local_memory()) guard_->observe_peer(*local);
    if (const auto peer = replica_.peer_memory()) guard_->observe_peer(*peer);
  }

  [[nodiscard]] bool speculating() const noexcept { return speculate_ || dspark_; }
  [[nodiscard]] DecodeReach reach() const noexcept { return DecodeReach{eos_, remaining_}; }

  Replica& replica_;
  std::size_t slot_;
  MemoryGuard* guard_;
  std::uint64_t observed_steps_{};  // single-token runs since the last observation
  // With speculation: the tokens fed through run() (the engine's history plus a
  // run-ahead feed), for settle(); the last stop rule (DecodeReach).
  std::vector<std::int64_t> history_;
  std::vector<std::int64_t> eos_;
  std::size_t remaining_{std::numeric_limits<std::size_t>::max()};
  std::optional<SamplingWords> sampling_;
  bool speculate_;  // the prompt-lookup drafter
  bool dspark_;     // the DSpark drafter (SessionReplica::dspark_inputs)
  PromptLookup lookup_;  // the slot's history as fed through run()
  std::shared_ptr<AdaptiveSpec> controller_;
  std::vector<std::int64_t> draft_, inputs_;
  ReplicaJointExecutor<States>* joint_;
};

// Rank 0, before serving: one request through every serving path on slot 0,
// replayed by rank 1 over the control link like any other. `prompt` without
// its last token runs as a prefill (layer-major or one state-only chunk), the
// last token as a greedy step, then one sampled step when the model samples;
// a reset that zeroes every buffer ends it. The lazy allocations of those
// paths (communicator connections, module loads, kernel local memory, library
// workspaces) then happen before the ready line, where Memory Rule H accounts
// for them. `prompt`: 3..max_run_tokens() tokens. Its steps count towards the
// close proof on both ranks alike.
template <class States>
void warm_up(SessionReplica<States>& replica, std::span<const std::int64_t> prompt) {
  if (prompt.size() < 3 || prompt.size() > replica.max_run_tokens() ||
      prompt.size() > replica.states().capacity(0))
    throw std::runtime_error(replica.hooks().label + " warm-up prompt differs");
  const auto token = replica.run(0, prompt, true, std::nullopt);
  if (replica.can_sample() && replica.hooks().encode) {
    model_service::SamplingParams sampling;
    sampling.temperature = 1.0F;
    sampling.top_p = 0.95F;
    sampling.seed = 1;
    if (const auto words = replica.hooks().encode(sampling))
      static_cast<void>(replica.run(0, std::span(&token, 1), true, words));
  }
  replica.reset(0, true);
}

// Rank 0: every slot of `replica` behind one SessionEngine, protocol v2 on
// input/output until EOF; `ready_line` is printed to `log` once the engine
// exists. `guard` (optional): Memory Rule H4 (refuse / cancel). `request_begin`
// / `request_stats` (optional): per-request statistics on `done`
// (SessionBackendInfo). Returns the step count (the proof rank 1's follow()
// returns); the caller then closes the control link (replica.close()).
template <class States>
std::uint64_t serve_leader(SessionReplica<States>& replica, const std::string& model_id,
                           std::uint64_t vocab,
                           const std::function<void(std::ostream&, const std::vector<std::uint64_t>&)>&
                               ready_line,
                           std::istream& input, std::ostream& output, std::ostream& log,
                           MemoryGuard* guard = nullptr,
                           std::function<void(std::string_view)> request_begin = {},
                           std::function<std::string(std::string_view)> request_stats = {},
                           SpeculationConfig speculation = {},
                           SessionStdioMode mode = SessionStdioMode::serial_v2,
                           std::optional<model_service::SessionBackendInfo::Provenance> provenance = {}) {
  // Cursor stdio needs resident state. Speculation is transparent to the
  // cursor engine (ReplicaSlotModel::run serves accepted drafts from
  // take_pending without a forward), so it is allowed since W0 (2026-10-22).
  if (mode != SessionStdioMode::serial_v2 && !replica.hooks().state_snapshot)
    throw std::invalid_argument("cursor stdio requires resident state");
  std::optional<ReplicaJointExecutor<States>> joint;
  if (mode == SessionStdioMode::cursor_v4) {
    if (!replica.hooks().joint_step || !replica.hooks().joint_abort)
      throw std::invalid_argument("joint hooks unavailable");
    if (replica.max_joint_rows() == 0) replica.negotiate();
    if (replica.max_joint_rows() < 2) throw std::invalid_argument("joint hooks unavailable");
    joint.emplace(replica, guard);
  }
  std::vector<std::unique_ptr<ReplicaSlotModel<States>>> models;
  std::vector<model_service::SlotModel*> slots;
  std::vector<std::uint64_t> positions;
  for (std::size_t slot = 0; slot < replica.states().slot_count(); ++slot) {
    models.push_back(std::make_unique<ReplicaSlotModel<States>>(replica, slot, guard, speculation, joint ? &*joint : nullptr));
    slots.push_back(models.back().get());
    positions.push_back(replica.states().capacity(slot));
  }
  replica.set_carry(speculation.carry);
  // V4b: the early draft step after the yield's write (cursor stdio only: the
  // cursor service calls after_write after every write; serial stdio does not).
  const bool cursor = mode != SessionStdioMode::serial_v2;
  replica.set_defer_draft(cursor && speculation.defer_draft && replica.draft_ahead());
  model_service::SessionEngine engine(slots, vocab);
  if (ready_line) ready_line(log, positions);
  model_service::SessionBackendInfo info{model_id, vocab, positions,
                                         replica.states().exact_rollback(),
                                         replica.max_run_tokens()};
  info.provenance = std::move(provenance);
  if (guard) info.watch_request = [guard](std::atomic_bool* cancel) { guard->watch(cancel); };
  info.fatal_model_errors = bool(replica.hooks().state_snapshot);
  info.run_ahead_decode = replica.hooks().run_ahead_decode;
  if (mode == SessionStdioMode::cursor_v3) info.max_output_tokens = replica.hooks().cursor_max_output_tokens;
  if (cursor) info.after_write = [&replica] { replica.flush_deferred(); };
  info.request_begin = std::move(request_begin);
  info.request_stats = std::move(request_stats);
  // The loop's flags die with it (also on an exception): the guard lets go first.
  struct Unwatch final {
    MemoryGuard* guard;
    ~Unwatch() {
      if (guard) guard->watch(nullptr);
    }
  } unwatch{guard};
  if (mode == SessionStdioMode::cursor_v4)
    model_service::serve_joint_cursor_stdio(engine, *joint, info, input, output);
  else if (mode == SessionStdioMode::cursor_v3)
    model_service::serve_cursor_stdio(engine, info, input, output);
  else model_service::serve_session_stdio(engine, info, input, output);
  return replica.steps();
}

}  // namespace mirage::tp2_serving
