/* DeepSeek-V4.1-Flash long-context decode (to 1,048,576 positions) on one TP2
 * rank: Indexer top-512 lists, attention index lists, the per-rank session
 * state layout (design section 3.6) and the RoPE tables. Official semantics:
 * inference/model.py at revision dba1be0a; derivations and gates in
 * docs/plans/deepseek-v41-long-context.md. With indexer_score_v41.h and
 * candidates_v41.h one decode step of an index-source layer is
 *
 *   partial scores (each rank, 16 heads) -> BF16 all-reduce -> [layer 20:
 *   candidate blocks] -> mirage_v41_index_topk -> mirage_v41_attention_list
 *   -> the admitted CSA2 sparse_attn cubin (2 x 16 heads, list length <= 640)
 *
 * and a reuse layer only rebuilds the attention list from its source's top-k
 * positions with its own window ring. Everything is asynchronous on `stream`,
 * capture-safe (positions from a device cursor or a host value) and
 * allocation-free; Rule H3 caps are in the constants below.
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_LONG_CONTEXT_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_LONG_CONTEXT_V41_H_

#include <cuda_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------ layer map
 * layers 0-1:   window only (ratio 0, RoPE theta 10,000 without YaRN)
 * layers 2-19:  ratio 2; KV + index sources 2, 8, 14 (each serves the next five)
 * layers 20-39: ratio 1; KV source 20; index sources 20 (candidate source),
 *               24, 28, 32, 36 (score only inside layer 20's candidates); the
 *               three layers after each index source reuse its top-k list
 * Compressed KV, index keys, windows and queries of layers 2-39 rotate with the
 * YaRN table (theta 160,000); group j of a ratio-r layer at position j * r. */
typedef struct MirageV41LayerKind {
  int ratio;             /* 0, 1 or 2 */
  int kv_source;         /* layer owning the compressed KV + index K, or -1 */
  int index_source;      /* layer whose top-k list this layer uses, or -1 */
  int candidate_source;  /* 1: layer 20 */
  int uses_candidates;   /* 1: layers 24, 28, 32, 36 */
} MirageV41LayerKind;
int mirage_v41_layer_kind(int layer, MirageV41LayerKind* kind); /* 0 ok, -1 bad layer */

/* ------------------------------------------------------------ Rule H3 caps */
#define MIRAGE_V41_SCORE_TILE_MAX_BYTES (256ULL << 20)   /* Indexer score tile */
#define MIRAGE_V41_BLOCK_MAXIMA_MAX_BYTES (64ULL << 20)  /* candidate block keys */
#define MIRAGE_V41_MAX_POSITIONS 1048576
#define MIRAGE_V41_ATTENTION_LIST_MAX 640                /* 128 window + 512 */

/* ------------------------------------------------------------ top-k lists
 * Per query s (position p_s, c_s = min((p_s + 1) / ratio, rows)): the official
 *   index_score.topk(min(512, c_s), sorted=False).indices.sort()
 * i.e. the set {key > kth} + the lowest positions with key == kth (torch 2.13
 * TopKTypeConfig<bf16> keys: NaN highest, -inf lowest), ascending.
 * scores bf16 [queries][score_stride]: the all-reduced scores.
 *   Dense (blocks == NULL): entry t = position t, t < c_s (index sources 2,
 *     8, 14, 20).
 *   Candidates (blocks != NULL): the compact output of
 *     mirage_v41_indexer_partial_scores_candidates after the all-reduce, with
 *     the same blocks/block_counts; positions outside the blocks count as -inf
 *     (layers 24, 28, 32, 36).
 * topk int32 [queries][topk_stride >= 512] ascending positions, counts int32
 * [queries] = min(512, c_s). */
unsigned long long mirage_v41_index_topk_scratch_bytes(int queries, int max_rows);
cudaError_t mirage_v41_index_topk(const void* scores, int score_stride, const void* blocks,
                                  int block_stride, const void* block_counts, int queries,
                                  int rows, int ratio, const void* cursor, long long position,
                                  void* scratch, unsigned long long scratch_bytes, void* topk,
                                  int topk_stride, void* counts, cudaStream_t stream);

/* ------------------------------------------------------------ attention lists
 * The official decode topk_idxs of the query at position p_s, as physical KV
 * row indices for the CSA2 cubin:
 *   window part: p == 0 -> [0]; else 128 entries, get_window_topk_idxs order
 *                (oldest first, -1 for slots not yet written)
 *   compressed:  the query's top-k positions in ascending order
 * entry = window_row_offset + slot, compressed_row_offset + position, or -1;
 * then -1 up to pad_to; lengths int32 [queries] = (p == 0 ? 1 : 128) + count.
 * The offsets translate the official concatenation [window ring; compressed
 * rows] into rows relative to the `kv` base the cubin gets (both arrays must be
 * 1024-byte-row aligned relative to it, see mirage_v41_state_row_offset). A
 * window-only layer passes topk = NULL. */
cudaError_t mirage_v41_attention_list(const void* topk, int topk_stride, const void* counts,
                                      int queries, const void* cursor, long long position,
                                      long long window_row_offset,
                                      long long compressed_row_offset, void* list,
                                      int list_stride, void* lengths, int pad_to,
                                      cudaStream_t stream);

/* ------------------------------------------------------------ state layout
 * Per-rank session state for max_positions N (a multiple of 8, <= 2^20), one
 * allocation, all offsets multiples of 4096 and every KV row 1024 bytes:
 *   [rings: 40 x [128][512] bf16][tails: layers 2, 8, 14: kv [2][512] fp32,
 *    score [2][512] fp32][KV 2, 8, 14: [N/2][512], KV 20: [N][512] bf16]
 *   [index K 2, 8, 14: [N/2][128], index K 20: [N][128] bf16]
 * Rings: position q at slot q % 128. Tails: the compressor's kv_state /
 * score_state (reset 0 / -inf). KV and index K are append-only: row g is
 * written once, by the step that completes group g, and depends only on
 * tokens < (g + 1) * ratio, so truncating to position P is set_position(P);
 * a checkpoint is the first checkpoint_bytes (rings + tails, 5,267,456 B). */
typedef struct MirageV41StateLayout {
  uint64_t max_positions;
  uint64_t total_bytes;
  uint64_t checkpoint_bytes;
  uint64_t ring[40];
  uint64_t tail_kv[3];     /* layers 2, 8, 14 */
  uint64_t tail_score[3];
  uint64_t kv[4];          /* layers 2, 8, 14, 20 */
  uint64_t index_k[4];
  uint64_t rows[4];        /* N/2, N/2, N/2, N */
} MirageV41StateLayout;
int mirage_v41_state_layout(uint64_t max_positions, MirageV41StateLayout* layout);
/* Row offset (in 1024-byte rows) of `layer`'s compressed KV row 0 relative to
 * its window ring, i.e. the compressed_row_offset for a kv base = its ring
 * (window_row_offset 0); -1 for window-only layers or a bad layer. */
long long mirage_v41_state_row_offset(const MirageV41StateLayout* layout, int layer);
/* Rings 0, tails kv 0 / score -inf (the official register_buffer values). */
cudaError_t mirage_v41_state_reset(void* state, const MirageV41StateLayout* layout,
                                   cudaStream_t stream);
cudaError_t mirage_v41_state_checkpoint(const void* state, void* checkpoint,
                                        const MirageV41StateLayout* layout, cudaStream_t stream);
cudaError_t mirage_v41_state_restore(void* state, const void* checkpoint,
                                     const MirageV41StateLayout* layout, cudaStream_t stream);

/* ------------------------------------------------------------ decode workspace
 * One decode step of one rank (single query), byte offsets (256-aligned) into
 * one workspace sized once for max_positions N (Rule H1/H3: O(N) only through
 * the capped score vector, 2 B per position; 2 MiB of the 3.3 MiB at 1M):
 *   scores   bf16 [N]        partial -> all-reduced scores of the current index source
 *   compact  bf16 [2048 * 8] candidate scores of layers 24/28/32/36
 *   blocks   int32 [2048 + 1] layer-20 candidate blocks + count (live 20..36)
 *   topk     int32 [512 + 1] the current index source's top-k + count (live
 *                            until its last reuse layer)
 *   list     int32 [640 + 1] attention list + length of the current layer
 *   topk_scratch, candidate_scratch: the selection scratch for N
 *   attention_scratch: mirage_v41_sparse_attention_scratch_bytes(1, 640) (fp32 scores) */
typedef struct MirageV41DecodeWorkspace {
  uint64_t scores, compact, blocks, topk, list, topk_scratch, candidate_scratch, attention_scratch;
  uint64_t total;
} MirageV41DecodeWorkspace;
int mirage_v41_decode_workspace(uint64_t max_positions, MirageV41DecodeWorkspace* workspace);

/* ------------------------------------------------------------ RoPE tables
 * table fp32 [positions][32][2] = (cos, sin) of rows first .. first +
 * positions - 1 of precompute_freqs_cis(64, ...) as the official code builds it
 * on the CUDA device (torch pow -> reciprocal -> YaRN ramp -> outer -> polar):
 *   kind 0: compressed-attention layers 2-39: theta 160,000, YaRN factor 16
 *           over 65,536, beta 32 / 1 (the Resident literal of the Package)
 *   kind 1: window-only layers 0-1: theta 10,000, no YaRN */
cudaError_t mirage_v41_rope_table(void* table, long long first, long long positions, int kind,
                                  cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_LONG_CONTEXT_V41_H_
