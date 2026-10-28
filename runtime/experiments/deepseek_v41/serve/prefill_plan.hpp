// Layer-major prefill plan for DeepSeek-V4.1 (module V8, design
// docs/plans/deepseek-v41-agent-design.md §0 D3, §3.3, §3.4, §3.6). Pure host
// code: no CUDA, no allocation proportional to anything but the plan itself.
//
// A request prefills rows [P, E) of one session slot: P is the session position
// before it, N the new tokens, E = P + N - 1 when the last token runs as a normal
// decode step (its logits are returned), else E = P + N (state-only replay).
// The rows are cut into super-chunks of <= super_chunk_rows. For every super-chunk
// the plan walks the layers in order; per layer:
//   - attention over sub-chunks ("spans") of <= sub_chunk_rows rows in row order,
//     also split at every checkpoint position C (so a layer is exactly at C
//     between two spans, where its ring and tails are captured in the M8 layout);
//   - then the FFN over all of the layer's FFN rows, Expert by Expert (owned
//     Experts in ascending id), so each owned Expert is read once per super-chunk.
// Engram rows for every token are requested at request start (after layer 0's
// Expert prefetch, V9's suggested NVMe order) and applied per span at layers 1
// and 14, so a layer starts on its first rows before all rows have landed. The
// owned Expert set of layer L+1 is prefetched while layer L computes when layer
// L+1 has >= prefetch_min_rows FFN rows (its routed Experts on demand after its
// Router otherwise; see PrefillConfig::prefetch_min_rows for the threshold).
//
// CED (exact decoder-cone skipping, phase 2, off by default). Decoder layers
// d >= first_decoder_layer (20..39) carry no cross-token state but their window
// ring; layer 20 is the only KV/index source among them and publishes compressed
// KV and index keys for every row, and layers 21..39 read those plus per-row
// results of earlier layers for the same row (top-k lists, layer-20 candidates).
// A "target" C is a position whose state must be exact: every checkpoint and the
// end E (the final state is the checkpoint the next decode step runs from). The
// state at C needs, at every decoder layer d, the ring rows [C - W, C) (W = 128),
// i.e. the window KV of those rows, i.e. layer d-1's output there, which needs
// layer d-1's window KV over the 127 rows before each of them, and so on:
//   window rows of layer d:  [C - W - (W - 1) * (L - 1 - d), C)
//   output rows of layer d:  [C - W - (W - 1) * (L - 2 - d), C)   (none at d = L-1)
// with L = 40 layers (2,541 window rows and 2,414 output rows at layer 20; 128
// output rows at layer 38; 24,149 output row-layers per isolated cone: layer 39's
// output is never needed because the last token runs as a decode step), clipped
// to [P, E). Rows needed = the union over all targets. Between two consecutive
// split points (targets and super-chunk ends) the union is a suffix, so every
// span has the fixed row order project -> window -> full (AttentionSpan):
//   project: layer 20 only: compressed KV + index keys, no window KV;
//   window:  window KV into the ring only (plus the layer-20 projections);
//   full:    everything (queries, Indexer, candidates, attention, WO, FFN rows).
// Without CED every row of every layer is "full".
//
// SPMD: the plan is a pure function of (config, P, N, decode_last, checkpoints),
// so both TP ranks build the same plan and issue the same collectives.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "mirage/backends/deepseek_v41_ffn/expert_backend.hpp"

namespace mirage::experiments::deepseek_v41::serve {

enum class BoundaryRole : std::uint8_t { full_model, producer, consumer };

struct PrefillConfig final {
  std::uint32_t layers{40};
  std::uint32_t layer_begin{0}, layer_end{40};
  BoundaryRole boundary_role{BoundaryRole::full_model};
  // Preserve generic full-model fixtures that set only layers (the original
  // API). Pipeline roles always use the literal global execution range.
  [[nodiscard]] std::uint32_t execution_layer_end() const noexcept {
    return boundary_role == BoundaryRole::full_model && layer_end == 40 ? layers : layer_end;
  }
  // CED applies to [first_decoder_layer, layers); the first decoder layer is the
  // KV/index source whose projections cover every row.
  std::uint32_t first_decoder_layer{20};
  std::uint32_t window{128};               // window ring rows (W)
  std::uint64_t super_chunk_rows{32768};   // S: rows per layer-major pass
  std::uint64_t sub_chunk_rows{4096};      // M: rows per attention span
  // A layer whose FFN has this many rows (in a super-chunk) gets its whole owned
  // Expert set prefetched while the previous layer computes; fewer rows: only
  // its routed Experts, read right after its Router. Measured on TP2 serving
  // (V7, v7b stats): about half of the uncached owned Blocks a whole-set
  // prefetch streams are used near 1.5K rows (int5: ~0.5; ~0.75 at 11-15K rows;
  // U ~ 83 of 192 per layer, t ~ 1.7 ms each), so the whole set only pays when
  // the layer's compute c(n) ~ 15 ms + 0.0186 ms * n hides (1 - phi(n)) * U * t:
  // n ~ 3,000.
  // Serving and the gate take MIRAGE_V41_PREFETCH_MIN_ROWS when set.
  std::uint64_t prefetch_min_rows{3072};
  std::uint64_t max_positions{131072};     // session capacity
  // Disjoint row intervals one FFN call accepts (V6: 64); CED row sets have at
  // most (checkpoints in the super-chunk + 1). A plan needing more fails closed.
  std::uint32_t max_ffn_intervals{64};
  std::uint32_t experts{384};
  std::uint32_t world{2};                  // Expert owners (TP2/EP2 ranks)
  std::vector<std::uint32_t> engram_layers{1, 14};
  bool ced{false};
  // P1a (MIRAGE_V41_PREFILL_SUBCHUNKS >= 2 at world 4): each attention span's
  // WO-B gather and FFN-side tail run on a second stream while the next span
  // computes (V5's MirageV41AttentionDefer). chunk_layout then reserves the
  // tail's buffer behind the attention scratch (ChunkLayout::defer). The plan
  // itself does not change (spans are cut by sub_chunk_rows as always).
  bool deferred_tail{false};
  // The V6 FFN workspace the bindings create over the phase region (their
  // mirage_v41_prefill_ffn_workspace_bytes{_for,_colsplit} of S rows), or 0 =
  // the WorkspaceModel's estimate alone. The model's FFN term predates the
  // column split and is smaller than V6's colsplit layout; with N = 1 the
  // attention scratch covered the difference, with deferred tails (smaller
  // spans) it does not (window 7: "V6 FFN workspace exceeds the phase region").
  std::uint64_t ffn_workspace_floor{0};
  mirage::backends::deepseek_v41_ffn::V41ExpertBackend expert_backend{
      mirage::backends::deepseek_v41_ffn::V41ExpertBackend::mxfp4_v1};
  // Column split (colsplit2 NVFP4 packages): every rank holds the column half
  // of ALL `experts` (local Experts [0, experts) instead of the owner's
  // [rank * experts / world, + experts / world)); same on both ranks.
  bool colsplit{false};
  [[nodiscard]] std::uint32_t local_experts() const noexcept { return colsplit ? experts : experts / world; }
  [[nodiscard]] std::uint32_t first_local_expert(std::uint32_t rank) const noexcept {
    return colsplit ? 0 : rank * local_experts();
  }
};

// A checkpoint the request must leave behind: the state after rows < position,
// in the M8 layout. `kind` is the M8 CheckpointKind value (0 periodic, 1 turn,
// 2 shared_prefix), passed through untouched.
struct CheckpointTarget final {
  std::uint64_t position{};
  std::uint8_t kind{};
};

struct PrefillRequest final {
  std::uint64_t position{};  // P
  std::uint64_t tokens{};    // N >= 1
  bool decode_last{true};    // the last token runs as a decode step (logits)
  // Strictly increasing, each in (P, E]. A checkpoint wanted at P itself is the
  // caller's (the live state is already there).
  std::span<const CheckpointTarget> checkpoints{};
};

struct RowInterval final {
  std::uint64_t begin{}, end{};
  [[nodiscard]] std::uint64_t size() const noexcept { return end - begin; }
};

// One attention call over rows [begin, end) of one layer:
//   [begin, window)  project only (first decoder layer with CED)
//   [window, full)   window KV only
//   [full, end)      full rows
struct AttentionSpan final {
  std::uint64_t begin{}, window{}, full{}, end{};
};

enum class StepKind : std::uint8_t {
  engram_prefetch,  // [begin, end): Engram rows of every token, incl. the decode token
  expert_prefetch,  // layer: its whole owned Expert set
  chunk,            // a super-chunk [begin, end) starts
  boundary_import,  // prepare chunk arrays and import [begin, end) before computation
  boundary_export,  // export [begin, end) after the last stage FFN
  embed,            // [begin, end)
  engram,           // layer (1, 14), [begin, end): right before the span of those rows
  attention,        // layer, span (begin, window, full, end)
  open,             // checkpoint at begin, kind = aux
  capture,          // layer, checkpoint at begin
  close,            // checkpoint at begin
  ffn,              // layer, rows = PrefillPlan::intervals[begin, end), aux = ExpertPolicy
  decode,           // the last token at position begin
};

enum class ExpertPolicy : std::uint8_t { on_demand = 0, prefetched = 1 };

struct Step final {
  StepKind kind{};
  std::uint8_t aux{};
  std::uint16_t layer{};
  std::uint64_t begin{}, window{}, full{}, end{};

  [[nodiscard]] AttentionSpan span() const noexcept { return {begin, window, full, end}; }
  [[nodiscard]] RowInterval rows() const noexcept { return {begin, end}; }
};

struct PlanStats final {
  std::uint64_t super_chunks{}, spans{}, checkpoints{};
  std::uint64_t full_row_layers{}, window_row_layers{}, project_row_layers{};
  std::uint64_t ffn_row_layers{}, prefetched_layers{}, on_demand_layers{};
  std::uint64_t max_chunk_rows{}, max_span_rows{};
};

struct PrefillPlan final {
  PrefillConfig config;
  std::uint64_t position{}, tokens{}, end{};  // P, N, E
  bool decode_last{};
  std::vector<CheckpointTarget> checkpoints;  // the request's, in order
  std::vector<Step> steps;
  std::vector<RowInterval> intervals;         // FFN row sets
  PlanStats stats;

  [[nodiscard]] std::span<const RowInterval> ffn_rows(const Step& step) const {
    return std::span<const RowInterval>(intervals).subspan(step.begin, step.end - step.begin);
  }
  // Host bytes held (vector capacities; Rule H2 bound for request paths).
  [[nodiscard]] std::size_t bytes() const noexcept;
};

// Build the plan into `plan`, reusing its capacity (no allocation once it was
// reserved for the largest request, see reserve_plan). Throws
// std::invalid_argument when the request or the configuration is malformed.
void plan_prefill(const PrefillConfig& config, const PrefillRequest& request, PrefillPlan& plan);
[[nodiscard]] PrefillPlan plan_prefill(const PrefillConfig& config, const PrefillRequest& request);

// Upper bound on steps / FFN intervals of any plan with <= `max_tokens` tokens
// and <= `max_checkpoints` checkpoints; reserve_plan() reserves that much.
[[nodiscard]] std::size_t max_plan_steps(const PrefillConfig& config, std::uint64_t max_tokens,
                                         std::size_t max_checkpoints);
[[nodiscard]] std::size_t max_plan_intervals(const PrefillConfig& config, std::uint64_t max_tokens,
                                             std::size_t max_checkpoints);
void reserve_plan(const PrefillConfig& config, std::uint64_t max_tokens, std::size_t max_checkpoints,
                  PrefillPlan& plan);

// Independent re-check of every invariant (row order, sizes, split points,
// captures, CED row sets recomputed as interval unions, FFN rows and Expert
// policy, bracketing of checkpoints). Returns an empty string or the first
// violation.
[[nodiscard]] std::string validate(const PrefillPlan& plan);

// CED rows of one target at decoder layer d (unclipped; `output` false: the
// window rows). Exposed for tests and the report.
[[nodiscard]] RowInterval ced_cone(const PrefillConfig& config, std::uint64_t target, std::uint32_t layer,
                                   bool output);

// ---- Memory Rule H (H1 budget term, H3 caps) ---------------------------------
// The prefill workspace of one rank is one device allocation laid out by
// chunk_layout(): per-super-chunk-row arrays shared by the attention side (V5),
// the FFN side (V6) and the driver, plus one PHASE region that is the attention
// span scratch while a layer's spans run and the FFN scratch (FP32 partial y
// first) while that layer's FFN runs. The driver never overlaps the phases (the
// FFN of layer L starts after its last span; the spans of the next layer start
// after combine() and a device sync), so nothing in the span scratch survives
// from one span to the next. W depends only on S, M and these declarations,
// never on P, N or the context length (H3); only the session state and its
// checkpoints grow with context.
struct WorkspaceModel final {
  explicit WorkspaceModel(
      mirage::backends::deepseek_v41_ffn::V41ExpertBackend backend =
          mirage::backends::deepseek_v41_ffn::V41ExpertBackend::mxfp4_v1)
      : expert_backend(backend) {}
  // V5: attention scratch per span row and fixed caps (Indexer score tile <=
  // 256 MiB, block maxima <= 64 MiB, top-k scratch); design: ~1.6 GB at 4,096.
  std::uint64_t per_span_row{390'625};
  std::uint64_t attention_fixed{(256ULL + 64 + 16) << 20};
  // V6 (mirage_v41_prefill_ffn_workspace_bytes): per FFN row beyond the FP32 y
  // (shared-Expert bf16 10,240 + x E4M3 5,120 + scales 640 + routes 152) and
  // fixed (16,384 wave pairs x 12,832 B + 8 KiB alignment).
  std::uint64_t ffn_per_row{16'152};
  std::uint64_t ffn_fixed{16'384ULL * 12'832 + 8'192};
  // Native NVFP4 keeps the BF16 source rows and three projection staging
  // views in the fixed arena.  The scratch floor is the measured Task 2
  // full-expert high-water mark and is deliberately explicit in receipts.
  mirage::backends::deepseek_v41_ffn::V41ExpertBackend expert_backend;
  std::uint64_t nvfp4_projection_scratch{11'149'568};
};

// Chunk-relative row r of array X lives at base + X.offset + r * X.row_bytes.
struct ChunkArray final {
  std::uint64_t offset{}, row_bytes{};
};
struct ChunkLayout final {
  std::uint64_t rows{};             // S
  ChunkArray hc;                    // bf16 [4][5120]: layer input / residual / output (in place)
  ChunkArray pre;                   // fp32 [4]: pre-mix of the next sublayer (mHC shift)
  ChunkArray ffn_input;             // bf16 [5120]: ffn_norm(hc_pre(residual, attn pre)); V6 quantizes it
  ChunkArray ffn_post;              // fp32 [4]
  ChunkArray ffn_comb;              // fp32 [16]
  ChunkArray route_ids;             // int32 [6]
  ChunkArray route_weights;         // fp32 [6]
  ChunkArray topk_lists;            // int32 [512]: the latest index source's list (reused by later layers)
  ChunkArray candidates;            // int32 [2048]: layer-20 candidate blocks (layers 24/28/32/36)
  std::uint64_t phase{}, phase_bytes{};  // attention span scratch | FFN scratch
  ChunkArray y;                     // fp32 [5120] partial y inside the phase region (FFN phase)
  std::uint64_t ffn_scratch{}, ffn_scratch_bytes{};  // after y, inside the phase region
  std::uint64_t attention_scratch_bytes{};           // at `phase` (attention phase)
  // P1a (PrefillConfig::deferred_tail): the deferred tail's buffer, inside the
  // phase region right behind the attention scratch (a span's tail outlives
  // the span but not the layer: the FFN phase starts after it joined); 0 bytes
  // otherwise (the layout is then exactly the one without P1a).
  std::uint64_t defer{}, defer_bytes{};
  std::uint64_t bytes{};            // the whole allocation (W)
};

// P1a: the deferred tail's buffer for spans of `rows` rows, an upper bound of
// V5's mirage_v41_prefill_attention_defer_bytes(rows) (the bindings check it
// at start): [4][rows][5120] + [rows][5120] BF16, [rows][24] FP32 mixes and
// the FFN mixes' scratch (rows x 24 x 19 FP32), each 256-byte aligned.
[[nodiscard]] constexpr std::uint64_t deferred_tail_bytes(std::uint64_t rows) noexcept {
  return rows * (4 * 5120 * 2 + 5120 * 2 + 16 + 16 + 64 + 24 * 19 * 4) + 6 * 256;
}

[[nodiscard]] ChunkLayout chunk_layout(const PrefillConfig& config, const WorkspaceModel& model);
[[nodiscard]] std::uint64_t workspace_bytes(const PrefillConfig& config, const WorkspaceModel& model);
// Throws std::runtime_error when W exceeds `budget` (fail closed at activation).
void check_workspace(const PrefillConfig& config, const WorkspaceModel& model, std::uint64_t budget);

}  // namespace mirage::experiments::deepseek_v41::serve
