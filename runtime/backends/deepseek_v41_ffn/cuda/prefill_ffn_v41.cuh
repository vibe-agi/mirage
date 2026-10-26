// DeepSeek-V4.1 prefill FFN side for M rows on one TP2/EP2 rank (module V6,
// docs/plans/deepseek-v41-agent-design.md §1.1, §3.4, §3.7). Contract R: every
// row equals Mirage's C1 decode FFN step of that row bit for bit:
//   Router    logits in the decode's cuBLAS n = 1 order (Tx = 32 strided FP32
//             chains, halving tree, fma(1, s, 0) + 0; the V4-0731 gemvx twin),
//             then the decode's parallel top-6 kernel (router_top6.cuh);
//   Experts   act_quant(x) (1x32, UE8M0), per owned Expert a W4A8 grouped GEMM
//             with the admitted per-element chain (FP4 -> E4M3, zero-accumulator
//             QMMA.16832 per 32-wide K block, t = sa * C, acc = FFMA(sb, t, acc)
//             in K order, BF16), the glue weighted SwiGLU (clamp 10, route weight
//             of the route's slot), act_quant (1x32), the down GEMM, then per row
//             y = ((+0 + d_a) + d_b) + ... over this owner's routes in ascending
//             Expert id (FP32, BF16 down outputs) -- the owner-subset decode path;
//   Shared    the same act_quant / FP8 GEMM chain (32x32 weight blocks) and the
//             unweighted glue SwiGLU (replicated on both ranks);
//   Finish    after the caller's FP32 all-reduce of y: branch = bf16(y + shared)
//             and the decode ffn_finish hc_post (post, comb, residual).
//
// The three layer calls follow the V8 prefill driver's ModelPort contract
// (runtime/experiments/deepseek_v41/serve/prefill_driver.hpp):
//   route(rows)            Router, act_quant, route check, grouping, shared
//                          Expert; ONE host sync; per-owned-Expert row counts
//                          (route_async + route_poll: the same, published to
//                          mapped host memory and polled, no sync; spans of
//                          <= 8 rows also get their route ids);
//   expert(id, block)      owned ids with a count > 0, each exactly once, in
//                          ANY order (arrival order of the Expert reads);
//   launch()               one grouped GEMM over the queued Experts (several
//                          when they exceed the pair ring), then the ordered
//                          combine of the completed ascending-id prefix;
//                          call once per arrival batch (blocks must stay
//                          readable until the layer's work has completed);
//   partial() + finish()   drain, y for the caller's FP32 all-reduce, then the
//                          BF16 rounding and hc_post into the HC stream.
// Arrival order and launch slicing never change a bit of the result: BF16
// down outputs wait in a ring of max_wave_pairs pair slots and y is combined
// per row in ascending Expert id only (the decode's order).
// Work is enqueued on the caller's stream plus one internal side stream (the
// combines overlap the next launch's up GEMM; the replicated shared Expert
// starts at partial() and overlaps the caller's all-reduce); partial() returns
// with y complete in the caller's stream order and finish() joins the rest.
// Nothing is allocated after mirage_v41_prefill_ffn_create (Rule H2); the
// device workspace is one caller-provided block of
// mirage_v41_prefill_ffn_workspace_bytes(max_rows, max_wave_pairs) bytes,
// O(1) in the context length (Rule H3).
#pragma once

#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>
#include "mirage/backends/deepseek_v41_ffn/expert_backend.hpp"

using mirage::backends::deepseek_v41_ffn::V41ExpertBackend;

#define MIRAGE_V41_PREFILL_HIDDEN 5120
#define MIRAGE_V41_PREFILL_INTER 2304
#define MIRAGE_V41_PREFILL_EXPERTS 384
#define MIRAGE_V41_PREFILL_OWNED 192      // local Experts of an EP2 owner
#define MIRAGE_V41_PREFILL_MAX_OWNED 384  // local Experts of a column-split rank (all)
#define MIRAGE_V41_PREFILL_TOP_K 6
#define MIRAGE_V41_PREFILL_MAX_ROWS 32768
#define MIRAGE_V41_PREFILL_MAX_INTERVALS 64
#define MIRAGE_V41_PREFILL_SPAN_ROWS 16  // route_poll() returns route ids up to this many rows (D2: was 8; = serve max_span_rows)
#define MIRAGE_V41_EXPERT_BLOCK_BYTES 18800640

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MirageV41PrefillFfn MirageV41PrefillFfn;  // one per rank

// Rows [begin, end) of the current super-chunk (row = position - chunk begin).
typedef struct MirageV41RowInterval {
  int32_t begin;
  int32_t end;
} MirageV41RowInterval;

// One layer's replicated FFN tensors (Resident Package views).
typedef struct MirageV41PrefillFfnWeights {
  const void* router_weight;    // BF16 [384][5120]
  const float* router_bias;     // FP32 [384]
  const void* shared_w1;        // FP8 E4M3 [2304][5120] (gate)
  const void* shared_w1_scale;  // UE8M0 [72][160]
  const void* shared_w3;        // FP8 E4M3 [2304][5120] (up)
  const void* shared_w3_scale;  // UE8M0 [72][160]
  const void* shared_w2;        // FP8 E4M3 [5120][2304] (down)
  const void* shared_w2_scale;  // UE8M0 [160][72]
} MirageV41PrefillFfnWeights;

// Optional hc_post target of finish (the decode ffn_finish arithmetic). All
// tensors are indexed by super-chunk row; output may alias residual.
typedef struct MirageV41PrefillHc {
  const void* residual;  // BF16 [rows][4][5120]: the HC stream before the FFN
  const float* post;     // FP32 [rows][4]
  const float* comb;     // FP32 [rows][4][4] (comb[source][destination])
  void* output;          // BF16 [rows][4][5120]
} MirageV41PrefillHc;

// Device workspace for super-chunks of <= max_rows rows (<= 32768) and
// launches of <= max_wave_pairs (row, Expert) pairs (1024 .. 6 * 32768; also
// the size of the ring of not yet combined pair outputs: a pair is launched
// only once every pair max_wave_pairs or more below it has been combined, so
// out-of-order Experts far above a missing one wait in the queue). About 36.8 KB per row (y FP32 20 KB, shared
// Expert BF16 10 KB, x E4M3 + scales 5.6 KB, routes and pair bookkeeping)
// plus 12.5 KB per ring pair (h E4M3 + scales, BF16 down outputs); nothing
// survives a layer (route() rebuilds it). 0 for invalid arguments.
size_t mirage_v41_prefill_ffn_workspace_bytes(int max_rows, int max_wave_pairs);

size_t mirage_v41_prefill_ffn_workspace_bytes_for(V41ExpertBackend backend,
                                                   int max_rows, int max_wave_pairs);

// owner 0 applies Experts [0, 192), owner 1 [192, 384). wave_target_pairs:
// expert() itself launches once the queue holds at least this many pairs (0:
// automatic, max(2048, layer pairs / 4); max_wave_pairs: only launch() and
// partial() launch); launches never exceed max_wave_pairs. Call once per context, outside
// graph capture (opts kernels into their shared memory, allocates the small
// pinned count block). The workspace must stay valid until destroy.
cudaError_t mirage_v41_prefill_ffn_create(int max_rows, int max_wave_pairs, int wave_target_pairs,
                                          int owner, void* workspace, size_t workspace_bytes,
                                          MirageV41PrefillFfn** out);

cudaError_t mirage_v41_prefill_ffn_create_for(V41ExpertBackend backend,
                                              int max_rows, int max_wave_pairs,
                                              int wave_target_pairs, int owner,
                                              void* workspace, size_t workspace_bytes,
                                              MirageV41PrefillFfn** out);

// Column split (colsplit2 / colsplit4 NVFP4 packages, mirage/backends/
// deepseek_v41_ffn/nvfp4_colsplit.hpp): every rank applies ALL 384 routed
// Experts, each to its rows of a `world`-way split (world 2: W1/W3 output rows
// [1152 rank, +1152), W2 [2560 rank, +2560); world 4: W1/W3 tiles 5/5/4/4, W2
// [1280 rank, +1280)), and the layer's output bits equal the EP-world owners'
// fold fl(..fl(y0 + y1) .. + y_{world-1}). Differences from the EP2 contract
// above (stated for world 2; at world 4 read "parts" for halves and groups
// G_0..G_3 of 96 Experts for y_A / y_B):
//   - counts arrays (route / route_poll / predict) hold all 384 Experts and
//     expert() takes any id with a count > 0 (mirage_v41_prefill_ffn_owned());
//     blocks are colsplit2 half blocks;
//   - launches are deterministic waves: pair ranges [w T, (w + 1) T) in
//     (Expert, row) order with T from the layer's routing
//     (prefill_colsplit_waves_v41.hpp), each launched once all its Experts have
//     arrived, in wave order. Each wave runs the up projections and SwiGLU of
//     its pairs' column halves, ONE in-place all_gather of the BF16 halves
//     (FP32 words, rank-major: this rank's part at data + rank * words), then
//     the down projections of the full rows; both ranks therefore issue the
//     same gathers in the same order on `stream`;
//   - partial() combines per row y_A (Experts < 192) and y_B (>= 192) in
//     ascending id, rejects nonfinite y_A / y_B (each rank its half), writes
//     y_A + y_B and all-gathers the halves itself: *y is then complete
//     (rank-major [2][rows][2560]) and the caller must NOT all-reduce it;
//     finish() reads that layout;
//   - expert(id, NULL) zeroes the Expert's half on this rank only: its rows'
//     outputs are then meaningless (as in EP2, only discarded rows may use it)
//     but finite, and every other row's bits are unchanged.
// all_gather returns nonzero on success; it runs on (and orders with) the
// stream it is given. workspace_bytes: mirage_v41_prefill_ffn_workspace_bytes_for
// (nvfp4_v1, ...) (the colsplit layout fits the EP2 NVFP4 one).
typedef struct MirageV41PrefillColsplit {
  int rank;  // this rank of the split (0 .. world - 1)
  void* opaque;
  int (*all_gather)(void* opaque, void* data, size_t words, cudaStream_t stream);
  // Optional: one NCCL group of in-place gathers (nullptr: serial all_gather).
  // rows[i] holds words[i] FP32 words at data + rank * words (same layout).
  int (*side_gather)(void* opaque, void* const* rows, const size_t* words, size_t count,
                     cudaStream_t stream);
  int world;           // 2 (colsplit2) or 4 (colsplit4)
  size_t block_bytes;  // the Expert pool's slot: colsplit_n::slot_bytes(world)
                       // (colsplit::slot_bytes / colsplit4::slot_bytes)
} MirageV41PrefillColsplit;
// Workspace of a colsplit context: world and block_bytes select the Expert
// package (world 2 + colsplit::slot_bytes: colsplit2 NVFP4, the nvfp4_v1
// bytes; world 4 + mxfp4_colsplit4::slot_bytes: colsplit4 MXFP4, the served
// TP4 experts; world 4 + colsplit4::slot_bytes: colsplit4 NVFP4). 0 otherwise.
size_t mirage_v41_prefill_ffn_workspace_bytes_colsplit(int world, size_t block_bytes, int max_rows,
                                                       int max_wave_pairs);
// The context of split->world ranks (2 or 4) over the package block_bytes
// selects (see above; the MXFP4 colsplit4 context needs no NVFP4 build);
// cudaErrorInvalidValue unless rank < world, (world, block_bytes) is one of
// those packages and workspace_bytes covers
// mirage_v41_prefill_ffn_workspace_bytes_colsplit(world, block_bytes, ...).
cudaError_t mirage_v41_prefill_ffn_create_colsplit(int max_rows, int max_wave_pairs,
                                                   int wave_target_pairs,
                                                   const MirageV41PrefillColsplit* split,
                                                   void* workspace, size_t workspace_bytes,
                                                   MirageV41PrefillFfn** out);
// Local Experts: MIRAGE_V41_PREFILL_OWNED (EP2) or MIRAGE_V41_PREFILL_MAX_OWNED
// (column split); the length of every counts array. 0 for NULL.
int mirage_v41_prefill_ffn_owned(const MirageV41PrefillFfn* ffn);
// 1 when created by mirage_v41_prefill_ffn_create_colsplit, else 0.
int mirage_v41_prefill_ffn_colsplit(const MirageV41PrefillFfn* ffn);
// P1 (MXFP4 colsplit4 contexts only; between layers): 1 = layers of more
// than 16 rows compute the shared Expert's column part of this rank (SwiGLU
// columns [576 r, +576), gathered as E4M3 + scales; output columns
// [1280 r, +1280)) instead of the whole Expert, and gather the BF16 branch
// parts bf16(y + shared) instead of the FP32 y parts. Same bits; partial()
// then returns y = NULL, count 0 (finish() has the result). 0: the default.
cudaError_t mirage_v41_prefill_ffn_branch_gather(MirageV41PrefillFfn* ffn, int enabled);
// P1 (MXFP4 colsplit4 contexts only; between layers): 1 = every wave's up
// epilogue quantizes this rank's SwiGLU columns (act_quant of whole 32-wide
// blocks) and the wave gathers E4M3 + float-scale parts (720 B per pair and
// rank) instead of BF16 parts (1,280 B) that were quantized after the gather.
// Same h bytes and scales. 0: the default.
cudaError_t mirage_v41_prefill_ffn_parts_fp8(MirageV41PrefillFfn* ffn, int enabled);
void mirage_v41_prefill_ffn_destroy(MirageV41PrefillFfn* ffn);

// Starts a layer: x is the FFN input (ffn_norm output), BF16 [super-chunk
// rows][5120] with row stride 5120. rows: <= 64 disjoint ascending intervals,
// at most max_rows rows in total. Writes counts[owned] (host; owned =
// mirage_v41_prefill_ffn_owned(), 192 for an EP2 owner): the number of rows
// routed to each owned Expert, ascending from the owner's first id.
// Returns cudaErrorInvalidValue for an invalid route (id outside [0, 384),
// a duplicate id in a row: the decode route check) or bad arguments. Blocks
// until the counts are known (one host sync); later work stays queued on
// `stream`. `weights` must stay valid until finish.
cudaError_t mirage_v41_prefill_ffn_route(MirageV41PrefillFfn* ffn,
                                         const MirageV41PrefillFfnWeights* weights, const void* x,
                                         const MirageV41RowInterval* rows, int intervals,
                                         uint32_t* counts, cudaStream_t stream);

// route() with routes computed elsewhere: route_ids / route_weights are device
// [rows][6] in compact row order (interval order); the Router is skipped.
cudaError_t mirage_v41_prefill_ffn_route_with(MirageV41PrefillFfn* ffn,
                                              const MirageV41PrefillFfnWeights* weights,
                                              const void* x, const MirageV41RowInterval* rows,
                                              int intervals, const int32_t* route_ids,
                                              const float* route_weights, uint32_t* counts,
                                              cudaStream_t stream);

// Non-blocking route() / route_with() (small spans: verify and tiny prefill
// turns): enqueue the same work on `stream`, then publish the counts, the
// route check status and, for <= MIRAGE_V41_PREFILL_SPAN_ROWS rows, the route
// ids into the context's mapped host block behind a per-call flag; return at
// once. The layer is routed only after route_poll() reports ready (until then
// expert / launch / predict / partial fail). route() / route_with() are these
// calls plus a blocking wait on the same publication.
cudaError_t mirage_v41_prefill_ffn_route_async(MirageV41PrefillFfn* ffn,
                                               const MirageV41PrefillFfnWeights* weights, const void* x,
                                               const MirageV41RowInterval* rows, int intervals,
                                               cudaStream_t stream);
cudaError_t mirage_v41_prefill_ffn_route_with_async(MirageV41PrefillFfn* ffn,
                                                    const MirageV41PrefillFfnWeights* weights, const void* x,
                                                    const MirageV41RowInterval* rows, int intervals,
                                                    const int32_t* route_ids, const float* route_weights,
                                                    cudaStream_t stream);
// Polls a route_async(): never blocks (one acquire load of the flag; an event
// query while not ready, so a failed launch is returned instead of polling
// forever). *ready = 0: not yet, nothing written. *ready = 1: counts[owned] as
// route() and, with ids != NULL (layer rows <= MIRAGE_V41_PREFILL_SPAN_ROWS),
// the [rows][6] global route ids in compact row order are written and the
// layer is routed. cudaErrorInvalidValue for a failed route check (as route()),
// without a pending route_async, or for ids != NULL on a layer of more than
// MIRAGE_V41_PREFILL_SPAN_ROWS rows (nothing consumed: poll again with NULL).
// Every count > 0 id must then reach expert() once (block or NULL), else
// partial() fails.
cudaError_t mirage_v41_prefill_ffn_route_poll(MirageV41PrefillFfn* ffn, uint32_t* counts, int32_t* ids,
                                              int* ready);

// One owned Expert (global id) with its 18,800,640-byte block (w1, w1 scale,
// w2, w2 scale, w3, w3 scale at the Package offsets; 4096-aligned, device or
// host-mapped memory). Any order; exactly the ids with a count > 0, each once
// (cudaErrorInvalidValue for a foreign, count-0 or repeated id). Queues the
// Expert; launches only when the queue reaches wave_target_pairs. The block is
// not checked against the id (any valid Expert block computes). block == NULL
// skips the Expert: no GEMM, its pairs add exactly +0 to their rows' y (for
// rows the caller discards, e.g. an absent Expert in a verify span).
cudaError_t mirage_v41_prefill_ffn_expert(MirageV41PrefillFfn* ffn, uint32_t expert,
                                          const void* block, cudaStream_t stream);

// Launches every queued pair that fits the ring (in ascending Expert order,
// launches of <= max_wave_pairs pairs) and combines into y the run of fully
// launched Experts from the lowest uncombined one up. Experts above a missing
// one are computed now and combined at a later launch() / partial(). No-op
// when nothing is queued. Never blocks the host.
cudaError_t mirage_v41_prefill_ffn_launch(MirageV41PrefillFfn* ffn, cudaStream_t stream);

// Speculative lookahead (exactness irrelevant; drives Expert prefetch only):
// layer L+1's Router (next->router_weight / router_bias; nothing else is read)
// over this layer's FFN input x and rows (same conventions as route(); <=
// max_rows rows), top-6 per row exactly as route(); counts[owned] (host) gets
// this owner's predicted per-Expert row counts. Valid between route() and
// partial() of the current layer, at any point among expert() / launch()
// (else cudaErrorInvalidValue); a layer routed with 0 rows gives zeros. Leaves
// the layer's state untouched (scratch: the shared Expert's output rows, free
// until partial()). Runs on an internal stream that waits only on route()'s
// completion, never on the caller's queued GEMMs; one host sync for its own
// Router work. x must have been complete when route() was called.
cudaError_t mirage_v41_prefill_ffn_predict(MirageV41PrefillFfn* ffn, const MirageV41PrefillFfnWeights* next,
                                           const void* x, const MirageV41RowInterval* rows, int intervals,
                                           uint32_t* counts);

// Launches the queued Experts (window by window) and completes this owner's FP32 partial y
// (compact rows in interval order, [rows][5120]; rows without a local route
// are +0). *y and *count (= rows * 5120) are what the caller all-reduces (FP32
// sum of the two owners) in stream order before finish. Fails
// (cudaErrorInvalidValue) if an Expert with a count > 0 never arrived.
cudaError_t mirage_v41_prefill_ffn_partial(MirageV41PrefillFfn* ffn, float** y, size_t* count,
                                           cudaStream_t stream);

// After the all-reduce: branch = bf16(y + shared) per row; with hc, the decode
// ffn_finish hc_post into hc->output (in place allowed); with branch (BF16,
// indexed by super-chunk row, stride 5120), the plain branch. Ends the layer.
cudaError_t mirage_v41_prefill_ffn_finish(MirageV41PrefillFfn* ffn, const MirageV41PrefillHc* hc,
                                          void* branch, cudaStream_t stream);

// finish() of a layer computed outside the context (M10: a verify span's layer
// through the TP4 decode Window): partial FP32 [rows][5120] = the complete
// routed sum (every rank's columns, the official fold), shared BF16 [rows]
// [5120]; compact row i is super-chunk row i of hc. The same kernel and bits
// as finish(); no context state is read or ended.
cudaError_t mirage_v41_prefill_ffn_finish_rows(const float* partial, const void* shared, int rows,
                                               const MirageV41PrefillHc* hc, cudaStream_t stream);

// Test / diagnostic view of the current layer's device buffers (compact rows;
// pairs ordered by (owned Expert, row); h / h_scale hold the last launch in
// launch-local rows, pair_out is the ring: pair p in slot p % max_wave_pairs).
typedef struct MirageV41PrefillFfnDebug {
  int rows;
  const int32_t* row_ids;       // [rows] super-chunk row of each compact row
  const int32_t* route_ids;     // [rows][6]
  const float* route_weights;   // [rows][6]
  const uint8_t* x_fp8;         // [rows][5120]
  const float* x_scale;         // [rows][160] (the UE8M0 scale as the GEMM reads it)
  const uint16_t* shared;       // BF16 [rows][5120] (valid after finish)
  const float* y;               // FP32 [rows][5120]
  const int32_t* pair_row;      // [pairs] compact row of each pair
  const int32_t* row_pair;      // [rows][6] pairs of a row in ascending Expert id
  const int32_t* row_count;     // [rows] owned routes of a row
  const uint8_t* h;             // E4M3 [ring pairs][2304]
  const float* h_scale;         // [ring pairs][72]
  const uint16_t* pair_out;     // BF16 [ring pairs][5120]
  int total_pairs;
  int waves;                    // GEMM launches this layer
  int small_rows;               // rows kernels of this layer: 0 (grouped GEMM), 8 or 16 pairs per Expert
  int one_stream;               // 1: tiny layer (folded planning, combines on the caller's stream)
} MirageV41PrefillFfnDebug;
cudaError_t mirage_v41_prefill_ffn_debug(const MirageV41PrefillFfn* ffn, MirageV41PrefillFfnDebug* out);
// Lifetime count of optional aligned W2 copies; existing debug-struct ABI stays unchanged.
cudaError_t mirage_v41_prefill_ffn_debug_staged_w2(const MirageV41PrefillFfn* ffn, uint64_t* calls);
// Optional BF16 copies of every pair's gate / up / SwiGLU output ([pairs][2304],
// absolute pair index; null to disable); for the gate's diagnostics only.
cudaError_t mirage_v41_prefill_ffn_debug_capture(MirageV41PrefillFfn* ffn, uint16_t* gate, uint16_t* up,
                                                 uint16_t* h);
// Test / bench hook, between layers: 1 (default) = the small-M path where it
// applies (layers whose owned Experts hold <= 16 pairs each: the decode twins'
// schedule with the pairs in MMA rows; shared Experts of <= 16 rows; layers of
// <= 16 rows: one planning kernel, combines on the caller's stream); 0 = always
// the grouped GEMM, the general planning kernels and side-stream combines.
// Both give the same bytes.
cudaError_t mirage_v41_prefill_ffn_small_path(MirageV41PrefillFfn* ffn, int enabled);
// Bench hook: pairs per GEMM tile (64 or 128; 0 = automatic).
cudaError_t mirage_v41_prefill_ffn_tile_rows(MirageV41PrefillFfn* ffn, int rows);
// The SwiGLU epilogue arithmetic on its own (gate): out[i] = bf16(weighted
// SwiGLU(gate[i], up[i], weight[i])) (weight null: the shared Expert's
// unweighted SwiGLU); gate / up / out BF16 bits.
cudaError_t mirage_v41_prefill_swiglu_probe(const uint16_t* gate, const uint16_t* up, const float* weight,
                                            uint16_t* out, long long count, cudaStream_t stream);

// Single-purpose M-row entries (also used by the layer calls above; exposed for
// the gate). Router over contiguous rows: route ids / weights exactly as the
// decode Router node (logits scratch FP32 [rows][384]).
cudaError_t mirage_v41_prefill_router_rows(const void* x, const void* weight, const float* bias,
                                           int rows, float* logits, int32_t* route_ids,
                                           float* route_weights, cudaStream_t stream);
// act_quant (1x32 blocks, UE8M0) of BF16 rows [rows][columns] (columns % 32
// == 0): E4M3 [rows][columns] and the scales as FP32 (e8m0 -> float exactly as
// the GEMMs read them) and, optionally, as the UE8M0 bytes [rows][columns / 32].
cudaError_t mirage_v41_prefill_act_quant_rows(const void* x, int rows, int columns, uint8_t* fp8,
                                              float* scale, uint8_t* scale_bytes,
                                              cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif
