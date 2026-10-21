/* DeepSeek-V4.1 decode step of one attention layer on one TP rank (world 2 or 4), over the
 * rank-local Plan's session state (every array in its own buffer, see
 * src/mirage/adapters/deepseek_v41_plan.py): the integration surface of the
 * long-context kernels for the TP2 decode runtime. Per layer and step:
 *
 *   mirage_v41_decode_layer_scores(&layer, &buffer, &count, stream);
 *   if (count > 0) all_reduce_bf16(buffer, buffer, count, stream);  // NCCL / R4, in place
 *   mirage_v41_decode_layer_attend(&layer, stream);
 *
 * after the caller has written this step's window KV slot (p % 128) and, on a
 * kv source completing a group, compressed KV row g and index-K row g, and has
 * computed q (after RoPE) and, on an index source, the index q (after RoPE and
 * the FP4 simulation) and the raw weights_proj output.
 *
 * Official decode semantics (docs/plans/deepseek-v41-long-context.md, section
 * 1), with c = min((p + 1) / ratio, rows) visible compressed rows:
 *   index sources (2, 8, 14, 20, 24, 28, 32, 36) with c > 512: this rank's
 *     partial Indexer scores (R-idx, 32 / world heads; layers 24/28/32/36 over layer
 *     20's candidate blocks of the same step), the BF16 all-reduce (caller),
 *     [layer 20: the candidate blocks into `candidates`], then the top-512
 *     positions into `topk` (ascending);
 *   c <= 512: topk(min(512, c)) takes every position whatever the scores, so
 *     there is no scoring and no all-reduce (count 0) and topk = 0 .. c - 1;
 *   every layer: the list window (oldest first, -1 for unwritten slots) +
 *     (split + topk positions), split = 1 at p = 0, else 128, and the CSA2 twin
 *     (mirage_v41_sparse_attention_split) over [window ring; compressed KV]
 *     into `out`; window-only layers (0, 1) use the window list alone;
 *   reuse layers read their index source's `topk` of the same step.
 * Layers 2/8/14 score their own index keys at every position (R-own).
 * Host-driven (the position is a host value); asynchronous on `stream`,
 * allocation-free. Gate: v41_long_context_layer_test --only=decode (both ranks
 * emulated, against the cubin over the official concatenation and the CPU
 * top-k / candidate model).
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_DECODE_LAYER_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_DECODE_LAYER_V41_H_

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Layer 20's candidate state: int32 blocks[2048] (ascending) then int32
 * count, i.e. the Plan's `state.layer.20.candidates` int32 [1, 2049]. */
#define MIRAGE_V41_CANDIDATE_STATE_BYTES 8196

typedef struct MirageV41DecodeLayer {
  int world;                  /* tensor-parallel world: 2 (16 index heads, 32 attention heads
                                 per rank) or 4 (8 index heads, 16 attention heads) */
  int layer;                  /* 0 .. 39 */
  long long position;         /* p, < max_positions */
  long long max_positions;    /* the Plan's N: compressed_kv / index_k hold N / ratio rows */
  const void* window_kv;      /* bf16 [128][512]: this layer's ring, slot p % 128 = step p */
  const void* compressed_kv;  /* bf16 [N / ratio][512]: the kv source's compressed KV */
  const void* index_k;        /* bf16 [N / ratio][128]: the kv source's index keys (index sources) */
  const void* index_q;        /* bf16 [32 / world][128]: this rank's index heads (index sources) */
  const void* index_weights;  /* bf16 [32 / world]: raw weights_proj output (2^-6 is applied inside) */
  void* topk;                 /* int32 [512]: the index source's index_topk state */
  void* candidates;           /* layer 20's candidate state (layers 20, 24, 28, 32, 36) */
  const void* q;              /* bf16 [64 / world][512]: this rank's attention heads after RoPE */
  const void* sink;           /* fp32 [64 / world]: this rank's attn_sink */
  void* out;                  /* bf16 [64 / world][512]: the attention output (before inverse RoPE) */
  void* workspace;            /* 256-byte aligned, >= mirage_v41_decode_layer_workspace_bytes(N) */
  unsigned long long workspace_bytes;
} MirageV41DecodeLayer;

/* Workspace of one call for the Plan's N (3.3 MiB at N = 2^20); the scores
 * buffer returned by the scores phase lives in it until the attend phase. */
unsigned long long mirage_v41_decode_layer_workspace_bytes(long long max_positions);

/* Phase 1: *buffer / *count = the BF16 vector to all-reduce in place across
 * the world's ranks (count 0: nothing to reduce this step). */
cudaError_t mirage_v41_decode_layer_scores(const MirageV41DecodeLayer* layer, void** buffer,
                                           long long* count, cudaStream_t stream);

/* Phase 2, after the all-reduce: candidates (layer 20), top-k (index sources),
 * the attention list and the twin into layer->out. */
cudaError_t mirage_v41_decode_layer_attend(const MirageV41DecodeLayer* layer,
                                           cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_DECODE_LAYER_V41_H_
