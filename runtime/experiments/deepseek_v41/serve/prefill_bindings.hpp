// Binding of the V4.1 layer-major prefill driver (prefill_driver.hpp) to the
// real modules of one TP rank (world N = CollectiveHooks::world: TP2 or TP4;
// EP owners or the column split), and the `--prefill-gate` entry of v41_serve
// (S3). The ports are bound to:
//   CollectivePort   the harness's collective C hooks (tp2_serving
//                    SpmdCollective or LoopbackCollective statics; rank-ordered
//                    reductions and gathers), large reductions split to the
//                    hooks' capacity (loopback);
//   ModelPort        V5 mirage_v41_prefill_attention (M-row attention side),
//                    V6 mirage_v41_prefill_ffn_* (Router, W4A8 Experts, shared,
//                    finish), V9 EngramRowService + mirage_v41_prefill_engram_*
//                    (rows of layers 1/14, rank 0 reads, the others add +0),
//                    V4's Indexer functions (MirageV41IndexerOps), the
//                    embedding (prefill_bindings_kernels.cu) and the decode
//                    step of the rank-local Plan (ModelSession::run(1));
//   ExpertStorePort  V7 PackageRuntime (streaming admission);
//   CheckpointPort   the M8 store with the V4.1 layout (V11 layout_v41).
// Weights are the Plan's Resident views (ModelRuntime::resident_view, the
// same pointers the Plugins get), session state the ModelSession's state
// buffers by id. Everything is allocated when the binding is created
// (activation time; Rule H2); the prefill workspace is chunk_layout(), checked
// against the Package's Rule-H term "prefill_workspace" (H1).
#pragma once

#include "prefill_driver.hpp"
#include "joint_decode_driver.hpp"
#include "pipeline_stage.hpp"
#include "pipeline_target.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>

#include <memory>
#include <optional>
#include <span>
#include <string>

namespace mirage {
class PackageRuntime;
struct ResidentNodeDescriptorV1;  // mirage/kernel_plugin.hpp
struct ResidentLaunchV1;
}
namespace mirage::model_runtime_candidate {
class ModelRuntime;
class ModelSession;
}
namespace mirage::backends::deepseek_v41_ffn {
struct ActivationInput;
}
namespace mirage::experiments::deepseek_v4_state {
class SessionStates;
}

namespace mirage::experiments::deepseek_v41::serve {

// The harness's TP2 collective as C hooks (v41_serve `Collectives`): in, out,
// count, stream; false on failure. `abort` unblocks the peer after a local
// failure. `max_words`: the largest element count of one call, for every kind
// (0: no limit; LoopbackCollective: capacity_words, which it checks against
// the count of BF16 calls too); all-reduces are split to it (element-wise
// sums split exactly), an all-gather's per-rank count must fit (S5: V5's
// top-k list parts are <= 2,048 rows x 512 int32 = 2^20 words).
struct CollectiveHooks final {
  void* opaque{};
  bool (*all_reduce_bf16)(void*, const void*, void*, std::size_t, void*) noexcept {};
  bool (*all_reduce_fp32)(void*, const void*, void*, std::size_t, void*) noexcept {};
  bool (*all_gather_fp32)(void*, const void*, void*, std::size_t, void*) noexcept {};
  // Optional second-communicator grouped gathers (nullptr: serial all_gather).
  bool (*side_gather_fp32)(void*, void* const*, const std::size_t*, std::size_t, void*) noexcept {};
  std::function<void()> abort;
  std::size_t max_words{};
  // Tensor-parallel world size. Default 2 (today's TP2 / colsplit2). Callers that
  // build NCCL hooks for N>2 must set this; serve paths that still assume pair
  // geometry keep checking world==2 at their own gates.
  // At world > 2 all_reduce_bf16/fp32 are R4 (tp2_serving/r4_fold.hpp: the
  // rank-ordered fold ((x0 + x1) + x2) + x3, BF16 rounded after every add)
  // and all_gather_fp32's output holds world * count floats in rank order.
  std::uint32_t world{2};
  // Optional broadcast (nullptr: not provided): every rank's output receives
  // the root's `bytes` input bytes, bit-preserving (no +0 normalization; the
  // caller applies the value+0 rule where R4 of one non-zero is meant). In
  // place when input == output; a non-root input is not read (may be null).
  // Args: opaque, input, output, bytes, root, stream.
  bool (*broadcast)(void*, const void*, void*, std::size_t, std::uint32_t, void*) noexcept {};
};

// M10: the serve's prepared device-routed Expert Windows of the TP4 target
// (v41_serve OwnerStore, layers 0..39), offered to the span mode. Per target
// layer the serve admits, next to the decode's capacity-1 Expert node, a
// span node of max_span_rows rows over the same domain and operands:
//   inputs  [0] ffn_input BF16 [cap, 5120], [1] route_ids INT32 [cap, 6],
//           [2] route_weights FP32 [cap, 6]   (rows 0..w-1 used, tokens = w)
//   outputs [0] routed partial FP32 [cap, 5120] (the complete fold of every
//           rank's columns), [1] shared BF16 [cap, 5120]
//   resident operands: the layer's six shared-Expert tensors in the node's
//           order, each named by its Resident view id (the bindings resolve
//           the pointers from the view ids; no order is assumed)
//   workspace cap x mxfp4_colsplit4_workspace_bytes_per_token, 256-aligned.
// launch() enqueues the w-row launch through the layer's Window on
// launch.stream (two in-place all-gathers on the TP collective: every rank
// calls it in the same order); `device_status` is a device uint32, zero at
// the span's start, that the kernels OR failure bits into (1 invalid route, 2
// nonfinite group sum); the caller reads it after the span.
class SpanWindowPort {
 public:
  virtual ~SpanWindowPort() = default;
  // The admitted span node of target layer `layer`; nullptr: no Window there.
  [[nodiscard]] virtual const mirage::ResidentNodeDescriptorV1* span_node(std::uint32_t layer) const noexcept = 0;
  virtual void launch(std::uint32_t layer, const mirage::ResidentLaunchV1& launch, void* device_status) = 0;
};

struct PrefillGateInputs final {
  std::uint32_t rank{};                                       // TP rank = Expert owner
  model_runtime_candidate::ModelRuntime* runtime{};           // this rank's activated Plan
  PackageRuntime* pool{};                                      // this rank's owned Expert pool (V7)
  // Rank 0: its engram_rows (the Engram row service the decode path uses too).
  const backends::deepseek_v41_ffn::ActivationInput* activation{};
  CollectiveHooks collectives;
  std::filesystem::path activation_manifest; // legacy directory holds memory-budget.json
  // Borrowed only during construction; authorizes stage, backend and policy.
  const AdmittedPipelineRank* pipeline{};
  // Module A2: this rank's stage of a TP4 group pipeline (the admitted group
  // target's "pipeline" object); null: the whole model. Borrowed during
  // construction only; mutually exclusive with `pipeline`.
  const PipelinePlacement* stage{};
  // Demand slots the decode's prepared Windows hold permanently (TP4): the
  // span mode's Lease sets come out of the remainder.
  std::size_t reserved_demand_slots{};
  // M10: the serve's Windows for the span mode (nullptr: the Lease-set path).
  // Outlives the binding. MIRAGE_V41_SPAN_WINDOWS=0 ignores it.
  SpanWindowPort* span_windows{};
  // V1 (world 4): this rank's head quarter in the checkpoint's BF16 (bf16
  // [32320][5120], device memory), the DSpark drafter's own M12 view
  // resident.head.weight.rank<r>, kept alive by the owner. The span head reads
  // it for >= 2-row spans after checking that its widening equals the FP32
  // quarter (SpanHeadStage). nullptr: the FP32 quarter only.
  const void* span_head_bf16{};
  // D2: the decode head runs the same BF16 kernel (v41_serve MIRAGE_V41_HEAD_SHARED).
  bool head_shared{false};
  std::shared_ptr<const void> span_head_bf16_owner{};
};

// Serving (v41_serve --serve-session): this rank's layer-major prefill over an
// open session and its M8 store (the V4.1 layout), allocated once here (Rule
// H2; the workspace is checked against the Package's "prefill_workspace"
// term). Every rank constructs it identically and calls run() with equal
// arguments (the session replica's session_prefill command).
class PrefillSession final {
 public:
  PrefillSession(const PrefillGateInputs& inputs, model_runtime_candidate::ModelSession& session,
                 deepseek_v4_state::SessionStates& states);
  ~PrefillSession();
  PrefillSession(const PrefillSession&) = delete;
  PrefillSession& operator=(const PrefillSession&) = delete;

  // State-only prefill of `tokens` at the session position P (the last prompt
  // token stays the caller's decode step): afterwards the position is P + N
  // and the M8 store holds `checkpoints` (strictly increasing, in (P, P + N]).
  // Orders itself after the decode work already issued (context-wide).
  PrefillResult run(std::span<const std::int64_t> tokens, std::span<const CheckpointTarget> checkpoints);
  PrefillResult run_consumer(std::uint64_t position, std::uint64_t rows,
                            std::span<const CheckpointTarget> checkpoints);
  void set_boundary_import(PrefillDriver::BoundaryTransfer);
  void set_boundary_export(PrefillDriver::BoundaryTransfer);
  // Largest token count of one run(): the super-chunk rows S.
  [[nodiscard]] std::uint64_t max_tokens() const noexcept;
  // Exact decoder-cone skipping (CED): on unless MIRAGE_V41_CED=0.
  [[nodiscard]] bool ced() const noexcept;
  // Verify spans' Expert-miss policy as the service-ready line prints it:
  // "row0" or "all", optionally with " spec_fault_max=N" (also during
  // automatic row0/all selection with MIRAGE_V41_SPEC_ADAPT=1).
  [[nodiscard]] std::string spec_fault() const;
  // AdaptiveSpec (C′): flip demand-page policy between verifies. Cap unchanged.
  void set_spec_fault_all(bool all) noexcept;
  // One small span (V8 run_span, design §8.1 (A)) of 1 .. max_span_rows tokens at
  // the session position, after the decode work already issued: logits for every
  // row (row j drawn at position p0 + j + 1), usable_rows = rows every rank
  // computed exactly (min over the world ranks' valid rows). A verify span (rows >= 1 speculative) must be followed by
  // commit(accepted) (1 <= accepted <= usable_rows) before anything else.
  SpanResult span(std::span<const std::int64_t> tokens, bool verify);
  // D2: the following span / joint_span heads are for sampled rows (true: the
  // decode-order head unless MIRAGE_V41_SPAN_HEAD_EXACT_SAMPLED=0) or greedy only.
  // Every rank passes the same value (the frames' sampling words).
  void set_sampled_head(bool sampled);
  void commit(std::size_t accepted);
  // V4b (rank 0, MIRAGE_V41_ENGRAM_WARM): start the Engram row reads of a span
  // expected at `position` with (a superset of) `tokens`; a cache warm-up only
  // (the span submits its own rows), a no-op without the Engram service.
  void engram_warm(std::uint64_t position, std::span<const std::int64_t> tokens);
  // G1 (MIRAGE_V41_GO_WORD=1): the go word over the collective's broadcast on
  // the span stream (tp2_serving::ReplicaHooks::word_begin / word_ready).
  // word_available: the harness provided the broadcast (P1). word_begin:
  // enqueue the word (root: `word`; a follower passes anything and receives).
  // word_ready (followers): the word once it landed, nullopt until then.
  [[nodiscard]] bool word_available() const noexcept;
  void word_begin(std::int64_t word, bool root);
  [[nodiscard]] std::optional<std::int64_t> word_ready();
  SpanHead joint(std::span<const JointModelRow> rows);
  // J1 (MIRAGE_V41_JOINT_VERIFY=2|3, TP4 span Windows): ONE verify span over
  // the rows of 2.. banks (bank b: rows [offset, offset + rows) of `tokens` at
  // its session position; JointVerifyDriver). Afterwards every bank's position
  // is position + rows, provisional until joint_span_commit (mandatory, next).
  // head: logits [total][vocab]; exports[b]: bank b's main_hidden rows.
  struct JointSpanResult final {
    SpanHead head{};
    std::array<MainHiddenView, max_span_rows> exports{};
  };
  JointSpanResult joint_span(std::span<const JointSpanBank> banks, std::span<const std::int64_t> tokens);
  // Bank b keeps rows < kept[b] (the span's order): position + kept[b].
  void joint_span_commit(std::span<const std::size_t> kept);
  // 0: joint verify spans are off.
  [[nodiscard]] std::size_t joint_verify_banks() const noexcept;
  // J2: joint verify spans run each layer's attention as one call over every
  // bank (MIRAGE_V41_JOINT_ATTENTION_BANKS, default on with joint verify).
  [[nodiscard]] bool joint_attention_banks() const noexcept;
  void poison_joint() noexcept;
  [[nodiscard]] bool joint_failed() const noexcept;
  [[nodiscard]] const JointDecodeStats& joint_stats() const noexcept;
  // Completed external work is required; this never drains or rolls back.
  void bind_state(std::size_t slot, std::uint64_t expected_generation);
  [[nodiscard]] bool binding_ready() const noexcept;
  // The serve route log's per-layer prefill routes (PrefillDriver::set_route_observer).
  void set_route_observer(PrefillDriver::RouteObserver observer);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The S3 gate on this rank: opens a session, binds the driver, runs
// run_prefill_probe with MIRAGE_V41_PREFILL_GATE_{CASES,MODES,GENERATE} and
// MIRAGE_SESSION_CHECKPOINT_INTERVAL, prints the gate lines to `out`. Both ranks
// call it (cluster: one process each; loopback: one thread each) with the
// rank's CUDA context current. Returns 0 on PASS (use it as the close proof).
int run_prefill_gate_main(const PrefillGateInputs& inputs, std::ostream& out);

}  // namespace mirage::experiments::deepseek_v41::serve
