#pragma once

// The DSpark drafter as a second ModelRuntime per rank (module M3c; plan
// docs/plans/deepseek-v41-dspark-integration.md §1, drafter.md §5). Host-only:
// the drafter Plan (M3a) runs through the generic ModelRuntime; this file adds
//   * activation of the adopted drafter package beside the target
//     (tp4-dspark-adopt/-bind) with the target's two vocab quarters bound as
//     shared operands (ModelRuntime::export_operand),
//   * the draft step driver: anchor P, the anchor token t and E rows of
//     main_hidden in, drafts[B] + confidence[B] out (one Plan execution with
//     tokens = E and the session position = P; the Plan's routed domains fix
//     their rows to B, so the Runtime routes the block whatever E is),
//   * the per-slot state operations the Plan cannot express: truncate(L),
//     clear, fork, checkpoint/restore (spec doc §5.3), on a conversation bank
//     with one drafter state per resident target slot.
// Device copies go through DeviceCopy (the serve binds the CUDA driver; the
// CPU tests bind memcpy). Everything fails closed with std::runtime_error or
// the Runtime's ModelRuntimeError.

#include "model_package_loader.hpp"
#include "model_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mirage::experiments::deepseek_v41::serve::dspark {

namespace model = mirage::model_runtime_candidate;

// The drafter Plan's ports (deepseek_v41_dspark_plan.py).
inline constexpr std::string_view anchor_token_input = "input.anchor_token";
inline constexpr std::string_view main_hidden_input = "input.main_hidden";
inline constexpr std::string_view slot_position_state = "state.dspark.slot_position";
inline constexpr std::string_view ring_state_prefix = "state.dspark.kv.";
inline constexpr std::string_view drafts_output = "output.dspark.drafts";
inline constexpr std::string_view confidence_output = "output.dspark.confidence";
inline constexpr std::size_t max_block_rows = 8;
// The anchor token is a V4.1 vocab id; checked on the host before its upload (the
// embedding node reads it on the device only, M11).
inline constexpr std::int64_t anchor_vocab = 129280;

// Synchronous copies against the Runtime's buffers: every call has completed
// (host and device) when it returns, so a following run() reads the bytes and
// a preceding run()'s bytes are read after it completed. false = failure.
struct DeviceCopy {
  void* context{};
  bool (*to_device)(void* context, void* device, const void* host, std::size_t bytes) noexcept {};
  bool (*to_host)(void* context, void* host, const void* device, std::size_t bytes) noexcept {};
  bool (*device_to_device)(void* context, void* destination, const void* source,
                           std::size_t bytes) noexcept {};
};
// Host platforms (the synthetic ExecutionPlatform of the CPU tests): memcpy.
[[nodiscard]] DeviceCopy host_memcpy_copy() noexcept;

// Derived from the activated Plan's ports at construction; fails closed when
// the Plan is not the drafter's shape.
struct DrafterGeometry {
  std::size_t block_size{};         // B: rows of drafts/confidence (launch.tokens)
  std::size_t window{};             // W: rows of input.main_hidden and the slot map
  std::size_t main_hidden_width{};  // 3 x hidden BF16 elements per row
  std::size_t layers{};             // drafter layers (rings)
  std::size_t state_bytes{};        // rings + slot map per drafter state
  std::uint64_t max_positions{};
  std::vector<std::string> ring_ids;  // state.dspark.kv.<L> in Plan order
};

struct DraftStepRequest {
  std::uint64_t anchor{};       // P: the last committed position (the window's last row)
  std::int64_t anchor_token{};  // t: the token the target drew at P (the next input)
  // E rows of main_hidden for positions P - E + 1 .. P, BF16 [rows, width], row
  // stride in elements (>= width). On the device unless on_host.
  const void* main_hidden{};
  std::size_t rows{};
  std::size_t row_stride{};
  bool on_host{false};
};

struct DraftStepResult {
  std::size_t count{};  // B
  std::array<std::int64_t, max_block_rows> drafts{};  // guesses for P + 2 + i; -1 = the Markov step saw an invalid token
  std::array<float, max_block_rows> confidence{};     // logits (no sigmoid), c_i for drafts[i]
};

// Host wall split of one draft_step (M9a step-cost measurement; every copy is
// synchronous, run() returns after the step completed on the device):
// set_position + the anchor/main_hidden uploads, run(E) (enqueue + completion
// of the 26-node Plan including its 16 collectives), the two output readbacks.
struct DraftStepTiming {
  double upload_ms{};
  double run_ms{};
  double readback_ms{};
  [[nodiscard]] double total_ms() const noexcept { return upload_ms + run_ms + readback_ms; }
};

class DsparkDrafter final {
 public:
  // Takes the activated drafter Runtime (one session; a conversation bank of one
  // state per target slot, or no bank = one state) and opens its session.
  DsparkDrafter(std::unique_ptr<model::ModelRuntime> runtime, DeviceCopy copy);
  ~DsparkDrafter();
  DsparkDrafter(const DsparkDrafter&) = delete;
  DsparkDrafter& operator=(const DsparkDrafter&) = delete;

  [[nodiscard]] const DrafterGeometry& geometry() const noexcept { return geometry_; }
  // Drafter states (bank states; 1 without a bank). Slot i of the serve's
  // resident banks owns drafter state i.
  [[nodiscard]] std::size_t state_count() const noexcept { return states_; }
  // Select slot `slot`'s state for the next draft step. Cheap (pointer rebind).
  void bind(std::size_t slot);
  [[nodiscard]] std::size_t bound() const noexcept { return bound_; }

  // One draft step on the bound slot (plan drafter.md §2): the E rows join the
  // window at P - E + 1 .. P, then the block [t, noise x 4] at P + 1 .. P + B
  // is drafted (run(E) at position P). Requires 1 <= E <= W, E - 1 <= P,
  // P + E <= max_positions. A ModelRuntimeError poisons the session: recover()
  // before the next step. `timing` (optional) receives the host wall split.
  // M9b: call on the serve thread only, strictly serialized with the target's
  // steps (both runtimes share the NCCL communicator; the step runs 16
  // collectives), never from the speculator thread; one call per commit with
  // the committed MainHiddenView rows (E = kept rows, P = the last kept
  // position, t = the token drawn at P).
  [[nodiscard]] DraftStepResult draft_step(const DraftStepRequest& request, DraftStepTiming* timing = nullptr);
  // After a failed step: reset the session (the bound slot's drafter state is
  // zeroed = all-invalid; drafts degrade for <= W tokens, outputs never do).
  void recover();

  // State operations (spec doc §5.3); each binds `slot` and completes before
  // returning. truncate: positions >= length leave the window (returns how many).
  std::size_t truncate(std::size_t slot, std::uint64_t length);
  void clear(std::size_t slot);  // all-invalid slot map (rings untouched)
  void fork(std::size_t from, std::size_t to);  // to := from (rings + slot map)
  [[nodiscard]] std::vector<std::byte> checkpoint(std::size_t slot);  // state_bytes
  void restore(std::size_t slot, std::span<const std::byte> bytes);
  // M14: what a draft step over positions [first, first + rows) of `slot`
  // overwrites (the rings' rows at ring slots q mod W and the slot map), and
  // its exact restore: 1 <= rows <= W. restore_rows needs the bytes of
  // save_rows with the same slot, first and rows (fails closed otherwise).
  // Synchronous host copies: the slot map and per ring one or two segments.
  [[nodiscard]] std::vector<std::byte> save_rows(std::size_t slot, std::uint64_t first, std::size_t rows);
  void restore_rows(std::size_t slot, std::uint64_t first, std::size_t rows, std::span<const std::byte> bytes);
  [[nodiscard]] std::size_t saved_row_bytes(std::size_t rows) const;
  [[nodiscard]] std::vector<std::int64_t> slot_map(std::size_t slot);  // host copy

  [[nodiscard]] model::ModelRuntime& runtime() noexcept { return *runtime_; }

 private:
  struct Port {
    std::size_t ordinal{};
    model::BufferView view{};
  };
  void refresh_views();
  [[nodiscard]] model::BufferView state_view(std::string_view id) const;
  void copy_to_device(void* device, const void* host, std::size_t bytes) const;
  void copy_to_host(void* host, const void* device, std::size_t bytes) const;
  // save_rows / restore_rows: every state's affected bytes in session order.
  void copy_rows(std::size_t slot, std::uint64_t first, std::size_t rows, std::byte* host, bool save);

  std::unique_ptr<model::ModelRuntime> runtime_;
  model::ModelSession session_;
  DeviceCopy copy_;
  DrafterGeometry geometry_;
  std::size_t states_{1};
  std::size_t bound_{0};
  bool banked_{false};
  Port anchor_, main_hidden_, drafts_, confidence_;
  std::vector<std::size_t> ring_ordinals_;
  std::size_t slot_position_ordinal_{};
};

// ---- activation beside the target ------------------------------------------

// The target view the drafter Plan lists after M2's operands, exported from the
// target ModelRuntime of this rank: the BF16 embedding quarter, named ".rank<r>";
// fail closed on anything else. (M12: the head quarter is the drafter's own BF16
// pack view; before M12 the drafter also borrowed the target's FP32 head quarter.)
[[nodiscard]] std::vector<model::SharedOperandBinding> shared_operands_from_target(
    const model::ModelRuntime& target, std::uint32_t rank);

struct DrafterActivation {
  std::filesystem::path activation_manifest;  // <stage>/dspark/activation.json
  std::uint32_t rank{};
  std::vector<model::SharedOperandBinding> shared;  // shared_operands_from_target
  std::size_t bank_states{};        // = the target's resident states (0: no bank)
  std::size_t bank_budget_bytes{};  // ConversationStateConfig::max_reserved_bytes
};

// activate_model_package of the adopted drafter package. `experts` builds the
// store of the drafter's 384-block pool (the TP4 owner store generalized to
// layers 40..42 / 128 experts / top-3: M9; see the design note); `resident`
// may place the image in device memory as the target does.
[[nodiscard]] std::unique_ptr<model::ModelRuntime> activate_drafter(
    const DrafterActivation& activation, mirage::KernelRegistry& kernels,
    std::shared_ptr<model::ExecutionPlatform> platform,
    const model::ExpertStoreFactory* experts, const model::ResidentImageFactory* resident);

// MIRAGE_V41_DSPARK=1 turns the drafter on (unset or 0: the serve runs
// unchanged); then MIRAGE_V41_DSPARK_ACTIVATION names the drafter stage's
// activation.json and MIRAGE_V41_DSPARK_BANK_BYTES the bank payload ceiling.
// The launcher (tp4.sh EXTRA_RANK_ENV) gives every rank the same environment,
// so the activation path may hold the placeholder `{rank}`, expanded to the
// TP rank (`/home/mirage/tp4-dspark/rank{rank}/dspark/activation.json`); a
// placeholder without a rank to expand it fails closed.
struct DrafterSwitch {
  bool on{false};
  std::filesystem::path activation;
  std::size_t bank_budget_bytes{};
};
[[nodiscard]] DrafterSwitch drafter_switch_from_environment(std::optional<std::uint32_t> rank = std::nullopt);
// `{rank}` -> the decimal rank, every occurrence; fails closed on a
// placeholder without a rank.
[[nodiscard]] std::string expand_rank_placeholder(std::string_view text, std::optional<std::uint32_t> rank);

}  // namespace mirage::experiments::deepseek_v41::serve::dspark
