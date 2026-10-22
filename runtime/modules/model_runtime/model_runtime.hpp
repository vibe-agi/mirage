#pragma once

#include "activated_model.hpp"
#include "runtime_ports.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mirage::model_runtime_candidate {

enum class ModelRuntimeErrorCode : std::uint8_t {
  invalid_plan,
  unsupported_plugin,
  resource_exhausted,
  unavailable_expert,
  invalid_route,
  io_failure,
  stale_generation,
  launch_failure,
  cancelled,
  position_overflow,
  poisoned_session,
  shutting_down,
};

class ModelRuntimeError final : public std::runtime_error {
 public:
  ModelRuntimeError(ModelRuntimeErrorCode code, std::string message);
  [[nodiscard]] ModelRuntimeErrorCode code() const noexcept { return code_; }

 private:
  ModelRuntimeErrorCode code_;
};

struct BufferView {
  void* device{nullptr};
  void* host{nullptr};
  std::size_t bytes{0};
  ScalarType dtype{ScalarType::unknown};
  std::uint32_t rank{0};
  std::int64_t shape[4]{};
  std::int64_t element_strides[4]{};
};

struct ModelRuntimeSnapshot {
  std::size_t max_sessions{0};
  std::size_t active_sessions{0};
  std::size_t reserved_session_bytes{0};
  std::uint64_t successful_steps{0};
  std::uint64_t failed_steps{0};
  std::uint64_t cancellations{0};
  bool shutting_down{false};
};

struct ModelSessionSnapshot {
  std::uint64_t position{0};
  std::size_t reserved_bytes{0};
  bool cancelled{false};
  bool poisoned{false};
  // The already-admitted Plan limit, not a caller-supplied generation budget.
  // Zero denotes an empty/moved-from session. Reading it requires no Plan parser.
  std::uint64_t max_positions{0};
};

// Opt-in eager state bank. Only explicitly listed session_state buffers remain
// lane-owned; all other session_state buffers are persistent per conversation.
struct ConversationStateConfig {
  std::size_t count{0}; // Zero disables banking; other fields must be empty/zero.
  std::vector<std::string> lane_state_buffers;
  std::size_t max_reserved_bytes{0}; // Mandatory nonzero payload ceiling in bank mode.
};
struct ConversationStateHandle {
  std::uint64_t id{0};
  std::uint64_t generation{0};
  bool operator==(const ConversationStateHandle&) const = default;
};
struct ConversationStateSnapshot {
  ConversationStateHandle handle;
  std::uint64_t position{0};
  std::uint64_t max_positions{0};
};
// Payload accounting includes arena padding and preallocated bank metadata,
// excluding resident weights, allocator/driver overhead and plugin internals.
// total_bytes == lane_bytes + state_count * bytes_per_state.
struct StateBankMemory {
  std::size_t state_count{0};
  std::size_t bytes_per_state{0};
  std::size_t lane_bytes{0};
  std::size_t total_bytes{0};
};

namespace detail {
struct ModelRuntimeState;
}

class ModelSession;

// Candidate deep module interface. ActivatedModel is produced by a future
// native activation adapter after portable and local package verification.
class ModelRuntime final {
 public:
  static std::unique_ptr<ModelRuntime> activate(
      ActivatedModel model, KernelRegistry& kernels,
      std::shared_ptr<ExecutionPlatform> platform,
      std::vector<std::shared_ptr<ExpertStorePort>> expert_stores,
      ConversationStateConfig states = {});

  ~ModelRuntime();
  ModelRuntime(const ModelRuntime&) = delete;
  ModelRuntime& operator=(const ModelRuntime&) = delete;
  ModelRuntime(ModelRuntime&&) = delete;
  ModelRuntime& operator=(ModelRuntime&&) = delete;

  [[nodiscard]] ModelSession open_session();
  [[nodiscard]] ModelRuntimeSnapshot snapshot() const noexcept;
  [[nodiscard]] StateBankMemory state_bank_memory() const noexcept;
  // The Resident operand view `view_id` of the Plan exactly as the Plugins
  // receive it (device = Resident image base + view offset; host null), for
  // model-specific callers that launch a model's kernels outside the Plan
  // (e.g. a layer-major prefill). Read-only; valid for the Runtime's life.
  // Throws ModelRuntimeError(invalid_plan) when the Plan has no such view.
  [[nodiscard]] BufferView resident_view(std::string_view view_id) const;
  // The same view as a SharedOperandBinding for another ModelRuntime of this
  // process to borrow (a Package whose root declares it under shared_operands,
  // e.g. the DSpark drafter's target embedding/head quarters): the Plugins'
  // pointer, the Plan descriptor, and the owner of the bytes, which the
  // borrower retains for its whole life. Throws ModelRuntimeError(invalid_plan)
  // when the Plan has no such view.
  [[nodiscard]] SharedOperandBinding export_operand(std::string_view view_id) const;
  // Optional, before the first open_session(): each Resident node running one
  // of `kernel_ids` that directly follows a routed node, and shares no Plan
  // buffer with it, is launched on a per-session side stream when the routed
  // node is reached (after the Router, before its IDs are read on the host),
  // with its own workspace, so it runs alongside the routed dispatch; the
  // session stream waits for it at the node's own Plan position. The listed
  // kernels must enqueue only on their launch stream and issue no
  // collectives. Allocates one side stream, two events and a workspace per
  // session slot. Bank mode includes these additions in its payload ceiling.
  // Returns the number of forked nodes (0: none qualifies or
  // the platform has no stream waits). Graph capture never forks.
  std::size_t enable_side_forks(std::span<const std::string> kernel_ids);
  void shutdown() noexcept;

 private:
  explicit ModelRuntime(std::shared_ptr<detail::ModelRuntimeState> state) noexcept;
  std::shared_ptr<detail::ModelRuntimeState> state_;

  friend class ModelSession;
};

class ModelSession final {
 public:
  ModelSession() noexcept = default;
  ~ModelSession() noexcept;
  ModelSession(const ModelSession&) = delete;
  ModelSession& operator=(const ModelSession&) = delete;
  ModelSession(ModelSession&& other) noexcept;
  ModelSession& operator=(ModelSession&& other) noexcept;

  [[nodiscard]] std::size_t input_count() const noexcept;
  [[nodiscard]] BufferView input(std::size_t ordinal) const;
  [[nodiscard]] std::size_t output_count() const noexcept;
  [[nodiscard]] BufferView output(std::size_t ordinal) const;
  // The Plan buffer IDs behind the input/output ordinals (inputs in Plan buffer
  // order; outputs in the Plan's public output order), for callers that bind
  // ports by name rather than by position.
  [[nodiscard]] const std::string& input_id(std::size_t ordinal) const;
  [[nodiscard]] const std::string& output_id(std::size_t ordinal) const;
  // Session-state buffers (Plan storage session_state) in Plan buffer order,
  // with their Plan buffer IDs. For callers that save and restore
  // model-specific parts of the state (rollback snapshots, several logical
  // histories multiplexed on one Session). The Runtime zeroes them on open and
  // reset and otherwise leaves every byte to the Plugins. run() has completed
  // all of its device work when it returns; copies the caller makes between
  // steps must complete before the next run() (the Session stream does not
  // order against the caller's streams).
  [[nodiscard]] std::size_t state_count() const noexcept;
  [[nodiscard]] BufferView state(std::size_t ordinal) const;
  [[nodiscard]] const std::string& state_id(std::size_t ordinal) const;

  // Handles belong to this open Session, not a rank-independent wire identity.
  // Reset retains the logical ID and advances its generation; close invalidates
  // every handle. The first state is bound on open. Disabled/closed banks reject
  // operations except count(), which returns zero.
  [[nodiscard]] std::size_t conversation_state_count() const noexcept;
  [[nodiscard]] ConversationStateSnapshot conversation_state(std::size_t ordinal) const;
  [[nodiscard]] ConversationStateHandle active_state() const;
  // At completed run boundaries: no allocation, zero, copy, or platform work.
  // Rebinds node input/output/state references and exposed state views; cached
  // caller views must be refreshed. External work must complete before binding.
  // A cancelled/poisoned lane requires reset before any state can be selected.
  void bind_state(ConversationStateHandle state);

  void run(std::size_t tokens);
  // Run the same stateful Plan prefix without its terminal output-only nodes.
  // The skipped suffix is derived from validated Plan storage, per Session.
  [[nodiscard]] bool supports_state_only() const noexcept;
  void run_state_only(std::size_t tokens);
  // Execute the state-only prefix once, eagerly, with one-token launches at
  // the current position, then commit `positions` positions instead of one.
  // For Plans whose Plugins stage a multi-position chunk outside the Plan's
  // ports (a Plugin-private contract of their activation input, e.g. a
  // chunked prefill); the Runtime interprets nothing beyond the position range.
  void run_state_only_chunk(std::size_t positions);
  // Set the committed position (<= the Plan's max_positions) without touching
  // any state byte. The caller asserts that the session state now is the state
  // after `position` tokens of its history, e.g. because it restored the
  // position-dependent bytes from its own copy, or because the Plan's state
  // beyond `position` is dead (row counts derived from the position). The
  // Runtime interprets nothing else; a prepared graph replays at the new
  // position. Requires an open, healthy (not poisoned) Session.
  void set_position(std::uint64_t position);
  // Optional T1 native graph preparation before inference. Same Plan/Plugins,
  // stable private cursor, no position commit or model step during capture.
  // Requires every Resident kernel to admit device_position and every Expert
  // node to have a prepared device route. Ordinary T>1 uses the normal Plan.
  // Explicit pre-inference allocation: a separate U64 cursor plus opaque
  // platform Graph ownership, outside reserved_bytes (the original Plan's
  // preallocated session payload). Caller must reserve/observe this overhead;
  // the API does not claim a complete Driver/physical memory ledger.
  void prepare_device_graph();
  void cancel() noexcept;
  void reset();
  [[nodiscard]] ModelSessionSnapshot snapshot() const noexcept;

 private:
  ModelSession(std::shared_ptr<detail::ModelRuntimeState> state,
               std::size_t slot) noexcept;
  void run_impl(std::size_t tokens, bool state_only, std::size_t commit);
  void close() noexcept;

  std::shared_ptr<detail::ModelRuntimeState> state_;
  std::size_t slot_{0};

  friend class ModelRuntime;
};

}  // namespace mirage::model_runtime_candidate
