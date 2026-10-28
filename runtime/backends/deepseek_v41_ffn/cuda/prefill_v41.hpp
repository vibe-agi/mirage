// DeepSeek-V4.1 prefill, attention side (module V5): M-row twins of the C1
// decode attention path of ONE tensor-parallel rank (design
// docs/plans/deepseek-v41-agent-design.md §3.4, §3.6, §3.7 contract R).
//
// Contract R: every full row equals, bit for bit, the rank's C1 decode step at
// that position (outputs and every state byte); the only substitution is the
// Indexer scorer/selection (MirageV41IndexerOps, contract R-idx), which the
// decode must call with the same per-query inputs.
//
// One call processes a span of rows p0 .. p0 + rows - 1 of one layer (V8's
// layer-major driver calls spans of <= 4,096 rows in row order). Row classes,
// in this order inside the span (V8 AttentionSpan):
//   [0, project_rows)            layer 20 only (CED): compressed KV + index keys;
//   [project_rows, window_end)   window KV into the ring (+ layer-20 projections);
//   [window_end, rows)           full rows: mHC, queries, Indexer, candidates,
//                                sparse attention, WO-A/WO-B, all-reduce,
//                                hc_post, FFN-side mHC (FFN input + mixes).
// Without CED project_rows = window_end = 0 (every row full).
//
// Indexer query split (S5, docs/plans/deepseek-v41-long-context.md section 10):
// the full row at absolute position p is scored by rank owner(p) = (p / B) % world
// (B = 2048 at world 2, 1024 at world 4: MIRAGE_V41_PREFILL_INDEXER_BLOCK)
// at every index source, every span and with CED or not. The owner computes the index q and weights of all 32
// index heads (every rank's share, each with that rank's decode arithmetic), the
// official all-reduced score with V4's fused scorer, layer 20's candidate blocks
// and the top-512 list; the ranks then all-gather the int32 lists, so every rank
// holds every full row's list for the sparse attention. Layer 20's candidate
// rows stay on their owner: the same rank owns the row at 24/28/32/36, which
// read them. No score crosses the link.
#pragma once

#include "mirage/backends/deepseek_v41_ffn/attention_profile.hpp"

#include <cuda_runtime.h>

#include <cstddef>

extern "C" {

// Loaded modules (the admitted cubins and the glue cubin) for the CUDA context
// current at creation. Create once at activation; launches allocate nothing.
typedef struct MirageV41Prefill MirageV41Prefill;
MirageV41Prefill* mirage_v41_prefill_create(const char** reason);
void mirage_v41_prefill_destroy(MirageV41Prefill* prefill);

// TP collective hooks (both get `collective` as opaque, run on `stream`, return
// false on failure, and are called by every rank in the same sequence; both
// nullptr: one GPU computes every row).
// In-place sum over the ranks of `count` elements (dtype 0 = bf16, 1 = fp32; a
// 2-rank sum is one IEEE addition; at world 4 the rank-ordered fold R4, so every
// rank gets identical bytes): the WO-B partials (world 4: always FP32).
typedef bool (*MirageV41AllReduce)(void* opaque, void* data, std::size_t count, int dtype,
                                   cudaStream_t stream);
// In-place all-gather, byte exact: on entry rank r's part is at
// data + r * part_bytes, on exit all `world` parts are on every rank (part_bytes
// is a multiple of 4): the Indexer's top-512 lists.
typedef bool (*MirageV41AllGather)(void* opaque, void* data, std::size_t part_bytes, cudaStream_t stream);

// ---------------------------------------------------------------- Indexer ops
// The long-context Indexer functions of module V4 (include/mirage/backends/
// deepseek_v41_ffn/{indexer_score_v41,candidates_v41,long_context_v41}.h;
// contract R-idx), passed as pointers so this library does not link them.
// Serving fills the struct with
//   { mirage_v41_indexer_scores, mirage_v41_indexer_scores_candidates,
//     mirage_v41_candidate_scratch_bytes, mirage_v41_candidate_blocks,
//     mirage_v41_index_topk_scratch_bytes, mirage_v41_index_topk }.
// The scorers are V4's fused entries: the official all-reduced score of every
// rank's heads in one pass, bit for bit bf16(partial(q0, w0) + partial(q1,
// w1)) at world 2 (the R4 fold of four 8-head partials at world 4: scores_world /
// scores_candidates_world, world 4 only), so the decode's BF16 all-reduce of the
// partials needs no counterpart.
// q0/w0 are index heads 0..15 (rank 0's), q1/w1 heads 16..31, each a separate
// bf16 [queries][16][128] / [queries][16] array (world 4: q[r] / w[r] are heads
// 8 r .. 8 r + 7, [queries][8][128] / [queries][8]); weights are the raw
// weights_proj output (the scorer applies the 2^-6 scale). Every function is per
// query: row s's outputs depend only on row s's inputs and on
// c_s = min((position + s + 1) / ratio, rows), which is what makes an M-row call
// equal M decode calls (queries = 1).
typedef struct MirageV41IndexerOps {
  cudaError_t (*scores)(const void* q0, const void* w0, const void* q1, const void* w1, int queries,
                        const void* keys, int rows, int ratio, const void* cursor, long long position,
                        int col_begin, int col_end, void* out, int out_stride, cudaStream_t stream);
  cudaError_t (*scores_candidates)(const void* q0, const void* w0, const void* q1, const void* w1, int queries,
                                   const void* keys, int rows, int ratio, const void* cursor, long long position,
                                   const void* blocks, int block_stride, const void* block_counts, int max_blocks,
                                   void* out, int out_stride, cudaStream_t stream);
  unsigned long long (*candidate_scratch_bytes)(int queries, int max_rows);
  cudaError_t (*candidate_blocks)(const void* scores, int score_stride, int queries, int rows, int ratio,
                                  const void* cursor, long long position, void* scratch,
                                  unsigned long long scratch_bytes, void* blocks, int block_stride, void* counts,
                                  cudaStream_t stream);
  unsigned long long (*index_topk_scratch_bytes)(int queries, int max_rows);
  cudaError_t (*index_topk)(const void* scores, int score_stride, const void* blocks, int block_stride,
                            const void* block_counts, int queries, int rows, int ratio, const void* cursor,
                            long long position, void* scratch, unsigned long long scratch_bytes, void* topk,
                            int topk_stride, void* counts, cudaStream_t stream);
} MirageV41IndexerOps;

// The fused scorers at world 4 (four ranks of 8 index heads; required at world 4,
// unused at world 2). Serving fills it with
//   { mirage_v41_indexer_scores_world, mirage_v41_indexer_scores_candidates_world }
// (indexer_score_v41.h); `world` is passed through (4).
typedef struct MirageV41IndexerWorldOps {
  cudaError_t (*scores)(int world, const void* const* q, const void* const* w, int queries, const void* keys,
                        int rows, int ratio, const void* cursor, long long position, int col_begin, int col_end,
                        void* out, int out_stride, cudaStream_t stream);
  cudaError_t (*scores_candidates)(int world, const void* const* q, const void* const* w, int queries,
                                   const void* keys, int rows, int ratio, const void* cursor, long long position,
                                   const void* blocks, int block_stride, const void* block_counts, int max_blocks,
                                   void* out, int out_stride, cudaStream_t stream);
} MirageV41IndexerWorldOps;

// Test placeholder with the same contracts (for builds without V4's functions;
// never for serving; world 2 only): logit = one sequential fp32 fma chain over the 128 dims
// rounded to bf16, partial = bf16(sum over the half's 16 heads ascending of
// bf16(relu(logit) * bf16(w * 2^-6))), score = bf16(partial0 + partial1); top-k
// and blocks by (bf16 key desc, index asc), the newest block pinned, -inf
// blocks dropped.
const MirageV41IndexerOps* mirage_v41_prefill_reference_indexer();

// ------------------------------------------------------------ attention side
// P1a (MIRAGE_V41_PREFILL_SUBCHUNKS >= 2 in the serve's bindings): the
// deferred FFN-side tail of a prefill span. With args.defer set, the call runs
// everything up to the WO-B GEMM on the caller's stream as without it (the
// GEMM writes this rank's BF16 partials straight into `buffer`'s rank slot of
// the gather staging), commits the window ring, copies the span's attention
// mixes (pre / post / comb) into `buffer`, records `ready` and returns; on
// `stream` it then waits for `ready` and runs the WO-B partial gather, the R4
// fold, hc_post, the FFN-side mHC and ffn_input over the same rows with the
// same kernels and arguments (only the scratch addresses differ: `buffer`
// instead of the span workspace), and records `done`. The caller's next span
// may then run its attention while this tail's gather is on the wire: the
// tail touches only `buffer` and the span's own rows of hc / pre / ffn_input
// / ffn_post / ffn_comb (row-disjoint from any later span), and before
// writing `buffer` again a call waits for the previous `done`. The caller
// must make its stream wait for `done` before anything reads those rows (the
// layer's FFN, a checkpoint, a synchronize) and must keep every collective in
// one GPU-side order across its streams (the tail's gather is issued from
// this call, before any later collective of the caller). Same bits as
// without `defer` (the same kernels on the same bytes in the same order per
// element). Only the single-bank call at world 4 with full rows, no journal
// and the BF16 WO-B partial gather defers (mirage_v41_prefill_attention_can_defer).
typedef struct MirageV41AttentionDefer {
  cudaStream_t stream;       // the tail's stream
  cudaEvent_t ready;         // recorded on the caller's stream at the handoff
  cudaEvent_t done;          // recorded on `stream` after the tail
  void* buffer;              // device, 256-byte aligned, outside the span workspace
  unsigned long long bytes;  // >= mirage_v41_prefill_attention_defer_bytes(full rows)
} MirageV41AttentionDefer;

typedef struct MirageV41PrefillAttentionV1 {
  int layer;         // 0..39: 0-1 window; 2-19 ratio 2 (2, 8, 14 KV + index sources);
                     // 20-39 ratio 1 (20 KV + index + candidate source; 24/28/32/36
                     // index sources scoring inside 20's candidates; others reuse)
  int rank;          // TP rank < world (the Indexer rows it owns: owner(p) == rank);
                     // no hooks: 0, and this GPU scores every row
  int world;         // tensor-parallel world of the rank-local shards: 2 or 4 (with or
                     // without hooks; without hooks one GPU scores every owner's rows)
  int position;      // p0: position of span row 0
  int rows;          // span rows (<= the workspace's max_rows)
  int project_rows;  // see the row classes above (0 unless layer 20)
  int window_end;

  // Per-row buffers (row r = position p0 + r), updated in place for full rows.
  void* hc;          // bf16 [rows][4][5120]: layer input; full rows: attention residual out
  float* pre;        // fp32 [rows][4]: previous FFN pre-mix in; full rows: this layer's
                     // FFN pre-mix out (the next layer's attention pre-mix)
  void* ffn_input;   // out bf16 [rows][5120] (full rows)
  void* ffn_fp8;     // out e4m3 [rows][5120] act_quant(ffn_input) (may be null)
  void* ffn_scale;   // out ue8m0 [rows][160] (may be null)
  float* ffn_post;   // out fp32 [rows][4]
  float* ffn_comb;   // out fp32 [rows][16]
  // Cross-layer per-row results (V8's per-super-chunk-row workspace, span rows):
  int* lists;        // int32 [rows][512]: index sources write every full row (the
                     // owned rows, then the other rank's by the all-gather);
                     // reuse layers read
  int* candidates;   // int32 [rows][2048]: layer 20 writes the rows this rank owns,
                     // 24/28/32/36 read them (other rows are left untouched)

  // Replicated weights.
  const float* hc_attn_fn;     // fp32 [24][20480]
  const float* hc_attn_scale;  // fp32 [3]
  const float* hc_attn_base;   // fp32 [24]
  const void* attn_norm;       // bf16 [5120]
  const void* wq_a;            // fp8 [1280][5120]
  const void* wq_a_scale;      // ue8m0 [40][160]
  const void* q_norm;          // bf16 [1280]
  const void* wkv;             // fp8 [512][5120]
  const void* wkv_scale;       // ue8m0 [16][160]
  const void* kv_norm;         // bf16 [512]
  const float* rope;           // fp32 [positions][32][2] YaRN table (ratio > 0 layers only)
  const void* compressor_wkv;  // ratio 2: fp32 [512][5120]; ratio 1: bf16 [512][5120]
  const void* compressor_wgate;  // ratio 2: fp32 [512][5120]
  const void* compressor_norm;   // bf16 [512]
  const void* index_wk;        // bf16 [128][512] (KV sources)
  const void* index_k_norm;    // bf16 [128]
  const float* hc_ffn_fn;      // fp32 [24][20480]
  const float* hc_ffn_scale;   // fp32 [3]
  const float* hc_ffn_base;    // fp32 [24]
  const void* ffn_norm;        // bf16 [5120]
  // Rank-local weights (this rank's shards; H = 64 / world heads, G = 8 / world
  // o-groups: world 2 H = 32, G = 4; world 4 H = 16, G = 2).
  const void* wq_b;            // fp8 [512 H][1280] (H heads x 512)
  const void* wq_b_scale;      // ue8m0 [16 H][40]
  const float* attn_sink;      // fp32 [H]
  const void* wo_a;            // fp8 e4m3 [1024 G][4096] (G local groups x 1024 rows; S5 storage)
  const void* wo_a_scale;      // ue8m0 [32 G][128] (32 x 32 blocks of wo_a)
  const void* wo_b;            // fp8 [5120][1024 G] (this rank's K slice)
  const void* wo_b_scale;      // ue8m0 [160][32 G]
  // Index sources: the full Indexer projections, replicated (index heads 0..31
  // in official order; rank r's share of I = 32 / world heads = rows r * 128 I /
  // scale rows r * 4 I / weights_proj rows r * I).
  const void* index_wq_b;      // fp8 [4096][1280]
  const void* index_wq_b_scale;  // ue8m0 [128][40]
  const void* weights_proj;    // bf16 [32][5120] (raw)

  // Session state (decode layout).
  void* window;                // bf16 [128][512] this layer's window ring
  void* kv_cache;              // bf16 [capacity][512] compressed KV (own or its source's)
  void* index_cache;           // bf16 [capacity][128] index keys (the KV source's)
  int capacity;                // rows of kv_cache / index_cache
  float* kv_tail;              // fp32 [2][512] ratio-2 compressor tails (KV sources)
  float* score_tail;           // fp32 [2][512]

  // Per-call scratch: mirage_v41_prefill_attention_workspace(layer, >= rows) bytes.
  void* workspace;
  unsigned long long workspace_bytes;
  MirageV41AllReduce all_reduce;  // TP: both hooks; one GPU: both nullptr
  MirageV41AllGather all_gather;
  void* collective;
  const MirageV41IndexerOps* indexer;  // required at index sources (2, 8, 14, 20, 24, 28, 32, 36)

  // Rollback journal of a speculative verify span (optional; nullptr: none).
  // With a journal the call first saves the session-state bytes the span will
  // overwrite (window ring slots of its positions; at KV sources the compressed
  // KV / index-key rows it completes and, at ratio 2, the tails plus the span
  // rows' tail projections); mirage_v41_prefill_journal_restore then rolls the
  // layer back to "rows [0, accepted) applied". rows <= kMirageV41JournalMaxRows.
  void* journal;                       // device, 256-byte aligned
  unsigned long long journal_bytes;    // >= mirage_v41_prefill_journal_bytes(layer, rows)
  mirage::backends::deepseek_v41_ffn::V41AttentionProfile attention_profile{
      mirage::backends::deepseek_v41_ffn::V41AttentionProfile::september_v1};
  // The world-4 fused scorers (required at world 4 index sources with full rows).
  const MirageV41IndexerWorldOps* indexer_world{};
  // P1 (world 4): rows per all-gather of the BF16 WO-B partials (0: the whole
  // span in one gather; the caller bounds it by its collective's capacity).
  int wo_gather_rows{};
  // P1a: the deferred tail (nullptr: none, the call as before; see
  // MirageV41AttentionDefer). Ignored by nothing: an ineligible call with a
  // defer fails (cudaErrorInvalidValue); the banks call refuses one.
  const MirageV41AttentionDefer* defer{};
} MirageV41PrefillAttentionV1;

// P1a: bytes of a deferred tail's buffer for spans of <= max_full_rows full
// rows (the [4][rows][5120] BF16 gather staging, the folded [rows][5120] BF16
// attention output, the span's attention mixes and the FFN-side mHC scratch;
// 256-byte aligned pieces): 53,120 B per row + 1,536.
unsigned long long mirage_v41_prefill_attention_defer_bytes(int max_full_rows);
// 1 when `args` (with args->defer set) would defer its tail, else 0 (world 4,
// the single-bank call, full rows, no journal, the BF16 WO-B partial gather on,
// both hooks, a buffer of enough bytes and the stream / events set).
int mirage_v41_prefill_attention_can_defer(const MirageV41PrefillAttentionV1* args);

// Workspace bytes of one span of <= max_rows rows at `layer` (O(1) in the
// context: the Indexer score tile is capped at kMirageV41ScoreTileBytes).
// Collective calls of a span, in order on every rank: at an index source with
// full rows, one all_gather of part_bytes = max_r(n_r) * 2048 (n_r = the full
// rows rank r owns); with full rows, one all_reduce of (rows - window_end) *
// 5120 elements: world 2 BF16 (C1 twin; MIRAGE_V41_PREFILL_WO_B_FP32=1 restores
// FP32 AR), world 4 FP32 (the official RowParallelLinear sum, R4).
unsigned long long mirage_v41_prefill_attention_workspace(int layer, int max_rows);
cudaError_t mirage_v41_prefill_attention(const MirageV41Prefill* prefill,
                                         const MirageV41PrefillAttentionV1* args,
                                         cudaStream_t stream);

// J2: one layer of a joint verify span over several banks (sessions) in one
// call (world 4). `shared` carries what every bank shares: layer, rank/world,
// the weights, hooks, Indexer ops, profile, workspace, and the per-row buffers
// of the banks' rows concatenated (row r of bank b at shared row begin_b + r,
// begin_b = rows of the banks before b); shared.rows = the total, project_rows
// = window_end = 0 (every row full), position / state pointers / journal are
// unused. Each bank brings its own position, session state and journal (both
// as the single-bank call's). Contract: every bank's rows, state bytes and
// journal are bit-identical to mirage_v41_prefill_attention on that bank's
// arguments alone (same rows, same state; rolled back with
// mirage_v41_prefill_journal_restore on those single-bank arguments). The
// weight-reading steps (mHC, wkv, q_a, q_b, wo_a, wo_b, the compressor's
// projections) run once over all rows (each output row's chain depends on its
// own row only); positions, RoPE, window rings, compressor state, the Indexer
// and the sparse attention stay per bank. Collectives per call: per bank its
// Indexer lists all_gather (index sources with selecting rows, bank order),
// then ONE WO-B all_reduce (or, total > 8, the P1 gather) over the total rows.
typedef struct MirageV41PrefillAttentionBank {
  int position;  // p0 of the bank's rows
  int rows;      // >= 1, <= kMirageV41JournalMaxRows
  void* window;
  void* kv_cache;
  void* index_cache;
  int capacity;
  float* kv_tail;
  float* score_tail;
  void* journal;  // optional (nullptr: none), as the single-bank call's
  unsigned long long journal_bytes;
} MirageV41PrefillAttentionBank;
// Workspace bytes of a banks call of `banks` banks and `total_rows` rows at
// `layer`, for every split of the rows into the banks.
unsigned long long mirage_v41_prefill_attention_banks_workspace(int layer, int total_rows, int banks);
cudaError_t mirage_v41_prefill_attention_banks(const MirageV41Prefill* prefill,
                                               const MirageV41PrefillAttentionV1* shared,
                                               const MirageV41PrefillAttentionBank* banks, int count,
                                               cudaStream_t stream);

// Final rows of a small span (speculative verify, V3 executor Y): per row
// exactly the decode's final_norm node, i.e. out = rmsnorm(hc_pre(hc, pre_mix),
// norm_weight) with the admitted glue deepseek_v41_hc_pre and
// deepseek_v41_rmsnorm in the node's tokens == 1 geometry (one 512-thread CTA
// per row for every w; never the c16 row groups). hc bf16 [w][4][5120],
// pre_mix fp32 [w][4] (the last layer's FFN-side pre-mix), norm_weight bf16
// [5120], out bf16 [w][5120]. Two launches on `stream`; capture-safe.
cudaError_t mirage_v41_prefill_final_rows(const MirageV41Prefill* prefill, const void* hc, const float* pre_mix,
                                          const void* norm_weight, void* out, int w, cudaStream_t stream);

// Journal of one layer's span of <= max_rows rows (bytes; host only).
unsigned long long mirage_v41_prefill_journal_bytes(int layer, int max_rows);
// Rolls the layer's session state back to the span's rows [0, accepted)
// applied (0 <= accepted <= rows): byte-identical to the stepwise decode after
// position + accepted - 1, for every state byte the decode reads across steps
// (the decode's per-step top-k / candidate state is not session state). `args`
// is the span call's (same layer, position, rows, state pointers, journal).
// One kernel on `stream`; capture-safe, allocation-free.
cudaError_t mirage_v41_prefill_journal_restore(const MirageV41PrefillAttentionV1* args, int accepted,
                                               cudaStream_t stream);

}  // extern "C"

// Rule H3 caps of the Indexer tiles (rows are tiled so that each fits):
// bf16 score tile, candidate-selection scratch, top-k scratch. The score tile
// and the selection batch are sized independently (a score tile is selected in
// batches that fit the scratch caps).
inline constexpr unsigned long long kMirageV41ScoreTileBytes = 256ULL << 20;
inline constexpr unsigned long long kMirageV41CandidateScratchBytes = 64ULL << 20;
inline constexpr unsigned long long kMirageV41TopkScratchBytes = 64ULL << 20;
// Rows of a journaled span (distinct window-ring slots).
inline constexpr int kMirageV41JournalMaxRows = 128;
// Banks of one mirage_v41_prefill_attention_banks call.
inline constexpr int kMirageV41AttentionMaxBanks = 8;
