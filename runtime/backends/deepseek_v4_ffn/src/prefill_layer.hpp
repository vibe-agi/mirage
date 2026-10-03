// Attention side of one V4 layer for a prefill chunk of M tokens (plain C ABI so
// the layer Plugin's multi-token branch, tests and benchmarks share it).
//
// Numerics: prefill contract R (docs/plans/deepseek-v4-0731-prefill-contract.md):
// every row equals the M = 1 decode path of the serving Plugin for that token
// (decode twins, the serving WO-A/WO-B providers, the decode sparse-list
// layout). See docs/plans/deepseek-v4-0731-prefill-attention.md.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

extern "C" {

// Collective hook (TP2 BF16 sum in place); nullptr on one GPU.
typedef bool (*MirageV4AllReduceBf16)(void* opaque, const void* input, void* output,
                                      std::size_t count, void* stream);
// Collective hook (TP2 in-place all-gather, ActivationInput::side_all_gather_fp32):
// for every array i, rank r's counts[i] 4-byte words at outputs[i] + r * counts[i]
// are copied to the same place on the other rank (pure data movement).
typedef bool (*MirageV4AllGather)(void* opaque, void* const* outputs, const std::size_t* counts,
                                  std::size_t count, void* stream);
// Optional replacement of the sparse-Attention twin (same arguments as
// mirage_deepseek_v4_prefill_sparse_attention).
typedef cudaError_t (*MirageV4SparseOverride)(void* opaque, const void* sink, const void* kv_ring,
                                              const void* kv_chunk, const void* kv_compressed,
                                              int chunk_rows, void* out, const void* q,
                                              const void* lists, int width, int topk,
                                              const int* query_topk, int rows,
                                              cudaStream_t stream);

// Indexer scorer (contract option P: the one pinned row/column-invariant score
// kernel shared with the long-context decode, M2). For query rows r < rows at
// positions position_base + r: q bf16 [rows][64][128] (RoPE + Hadamard + FP4
// applied), weights bf16 [rows][64] = the raw weights_proj output (the scorer
// applies the 128^-0.5 * 64^-0.5 scale), cache bf16 [columns][128] -> scores bf16
// [rows][score_stride], score = bf16(sum_h bf16(relu(logit) * bf16(w * scale)))
// with the head-sum tree of the query's own c = (p + 1) / 4; columns >= c are
// -inf. May modify `weights` in place.
typedef cudaError_t (*MirageV4IndexScorer)(void* opaque, const void* q, void* weights,
                                           const void* cache, void* scores, int score_stride,
                                           int columns, int position_base, int rows,
                                           cudaStream_t stream);

struct MirageV4PrefillAttentionV1 {
  // Rows are positions position .. position + rows - 1 (any chunking).
  int ratio;       // 0 (window layer), 4, 128
  int rows;        // M
  int position;    // p0
  int local_heads; // 32 (TP2)
  // Layer input / outputs (the prepare node's ports, M rows each).
  const void* hc_state;   // bf16 [M][4][4096]
  void* ffn_input;        // bf16 [M][4096]
  void* ffn_fp8;          // fp8  [M][4096] act_quant of ffn_input (may be null)
  void* ffn_scale;        // ue8m0 [M][32]
  void* residual;         // bf16 [M][4][4096]
  void* ffn_post;         // fp32 [M][4]
  void* ffn_comb;         // fp32 [M][16]
  // Resident operands, rank-local pointers (the Plugin applies rank offsets).
  const float* hc_attn_fn;
  const float* hc_attn_scale;
  const float* hc_attn_base;
  const void* attn_norm;        // bf16 [4096]
  const void* wqkv_a;           // fp8 [1536][4096] (WQ-A rows then WKV rows)
  const void* wqkv_a_scale;     // ue8m0 [12][32]
  const void* q_norm;           // bf16 [1024]
  const void* wq_b;             // fp8 [local_heads * 512][1024]
  const void* wq_b_scale;       // ue8m0 [local_heads * 4][8]
  const void* kv_norm;          // bf16 [512]
  const float* attn_sink;       // fp32 [local_heads]
  const void* wo_a;             // fp8 [local_heads / 8][1024][4096] (serving)
  const int* wo_a_scale;        // packed UE8M0 words (g, w, r) at g*8192 + w*1024 + r
  const void* wo_b;             // fp8 [4096][local_heads * 128] (this rank's K slice)
  const int* wo_b_scale;        // packed UE8M0 words (w, r) at w*4096 + r
  const float* woa_cos_sin;     // fp32 [positions][64] (serving WO-A inverse RoPE table)
  void* woa_quant_function;     // CUfunction of the frozen Triton WO-A quant (quant.cubin)
  const float* hc_ffn_fn;
  const float* hc_ffn_scale;
  const float* hc_ffn_base;
  const void* ffn_norm;         // bf16 [4096]
  const float* rope_table;      // fp32 [positions][32][2] (null: base-10000 window RoPE)
  // Compressor (bf16 weights; ratio 4: coff 2 x 512, ratio 128: 512).
  const void* compressor_wkv;
  const void* compressor_wgate;
  const float* compressor_ape;
  const void* compressor_norm;  // bf16 [512]
  // Indexer (ratio 4).
  const void* index_wkv;        // bf16 [256][4096]
  const void* index_wgate;
  const float* index_ape;       // fp32 [4][256]
  const void* index_norm;       // bf16 [128]
  const void* index_wq_b;       // fp8 [8192][1024]
  const void* index_wq_b_scale; // ue8m0 [64][8]
  const void* index_weights_proj;  // bf16 [64][4096]
  // Mutable state (decode layout).
  void* kv_state;               // bf16 [128 + compressed_capacity][512]
  int compressed_capacity;
  float* compressor_kv_state;   // fp32 [coff*ratio][coff*512]
  float* compressor_score_state;
  float* index_kv_state;        // fp32 [8][256]
  float* index_score_state;
  void* index_cache;            // bf16 [compressed_capacity][128]
  // Workspace (mirage_deepseek_v4_prefill_attention_workspace bytes).
  void* workspace;
  unsigned long long workspace_bytes;
  MirageV4AllReduceBf16 all_reduce_bf16;
  void* tp_opaque;
  cudaEvent_t* stage_events;    // optional, recorded after each stage
  int stage_event_count;
  MirageV4SparseOverride sparse_override;
  void* sparse_opaque;
  // null: the decode's scorer of `legacy` (0: mirage_v4_indexer_prefill_scorer,
  // indexer_score.h; 1: mirage_deepseek_v4_prefill_index_scorer_legacy).
  MirageV4IndexScorer index_scorer;
  void* index_scorer_opaque;
  // Which decode path the rows reproduce (position-dependent semantics only):
  // 0: contract R-idx, the default decode of every Package since M2 (official
  //    window order; the pinned Indexer score, torch head-sum tree and the
  //    decode's own list kernel mirage_v4_indexer_list for the top rows);
  // 1: the pre-R-idx p16/p256 decode, MIRAGE_V4_LEGACY_INDEX_LISTS (window
  //    list in ring-slot order, sequential Indexer head sum with fmaxf relu,
  //    ties by descending row).
  // Lengths are (p == 0 ? 1 : 128) + count in both.
  int legacy;
  // TP2 token split of the replicated prologue (null all_gather: every rank
  // computes every row). With the hook, rank tp_rank of 2 runs the per-token
  // work that both ranks would otherwise repeat (HC(attn), QKV-A, q/KV norms,
  // Compressor and Indexer rows, Indexer queries/scores/lists) for its half of
  // the rows only and the halves are exchanged; every byte each rank ends with
  // is the one the unsplit computation leaves (see mirage_deepseek_v4_prefill_split).
  MirageV4AllGather all_gather;
  void* gather_opaque;
  int tp_rank;
  int split_min_rows;  // split only from this many rows (0: 512)
  // Optional overlap of the attention all-reduce: with a stream here (and an
  // all_reduce_bf16 hook), WO-A/WO-B and the FFN-side HC run in row slices of
  // reduce_slice_rows (0: 512) and slice i's all-reduce runs on reduce_stream
  // while slice i + 1's GEMMs run; per-row arithmetic is unchanged.
  cudaStream_t reduce_stream;
  int reduce_slice_rows;
};

// Multi-token entry of the layer Plugin: the attention ("prepare") node of one
// layer for `rows` tokens, straight from the node's Resident operands and
// mutable state in the layout layer0_plugin.cpp validates for TP2 serving (fused
// QKV-A, FP8 WO-A + DeepGEMM scale + cos/sin table after the legacy operands,
// local-head WO-B, contiguous KV). Rank offsets are applied here exactly as the
// decode path applies them.
struct MirageV4PrefillNodeV1 {
  int ratio;                    // 0, 4, 128
  int rows;                     // M
  int position;                 // p0
  int rank;                     // tensor-parallel rank (world 2)
  const void* const* operands;  // node Resident operands
  int operand_count;            // 22 (window), 27 (ratio 128), 34 (ratio 4)
  void* const* states;          // node mutable state (1, 3 or 6 tensors)
  int compressed_capacity;      // compressed rows after the 128 window rows
  const void* hc_state;         // bf16 [M][4][4096]
  void* ffn_input;              // bf16 [M][4096]
  void* ffn_fp8;                // fp8 [M][4096] (may be null)
  void* ffn_scale;              // ue8m0 [M][32] (may be null)
  void* residual;               // bf16 [M][4][4096]
  float* ffn_post;              // fp32 [M][4]
  float* ffn_comb;              // fp32 [M][4][4]
  void* woa_quant_function;     // the Plugin's loaded WO-A quant CUfunction
  MirageV4AllReduceBf16 all_reduce_bf16;
  void* tp_opaque;
  void* workspace;              // mirage_deepseek_v4_prefill_attention_workspace(ratio, M, capacity, 32)
  unsigned long long workspace_bytes;
  MirageV4IndexScorer index_scorer;  // null: the default scorer of `legacy`
  void* index_scorer_opaque;
  int legacy;                   // MirageV4PrefillAttentionV1::legacy
  MirageV4AllGather all_gather; // MirageV4PrefillAttentionV1 token split (rank = tp rank)
  void* gather_opaque;
  int split_min_rows;
  cudaStream_t reduce_stream;   // MirageV4PrefillAttentionV1 all-reduce overlap
  int reduce_slice_rows;
};

// The TP2 token split of a chunk (MirageV4PrefillAttentionV1::all_gather): rank 0
// owns rows [0, rows0), rank 1 rows [rows0, rows); rows0 >= rows - rows0 and the
// boundary position + rows0 is a multiple of 128, so no Compressor group of ratio
// 128 straddles it and ratio 4 needs one group of halo. Returns 0 (no split) for
// short chunks. Gathered row buffers hold 2 * rows0 rows (<= rows + 256).
int mirage_deepseek_v4_prefill_split(int position, int rows, int min_rows);

unsigned long long mirage_deepseek_v4_prefill_attention_workspace(int ratio, int rows,
                                                                  int compressed_capacity,
                                                                  int local_heads);
cudaError_t mirage_deepseek_v4_prefill_attention_node(const MirageV4PrefillNodeV1* node,
                                                      cudaStream_t stream);
// The first built-in MirageV4IndexScorer (weights scale in place + BF16 MMA
// logits + torch head sum per query); the prefill layer now defaults to the
// decode's R-idx scorer (indexer_score.h), this one stays for comparisons.
cudaError_t mirage_deepseek_v4_prefill_index_scorer(void* opaque, const void* q, void* weights,
                                                    const void* cache, void* scores,
                                                    int score_stride, int columns,
                                                    int position_base, int rows,
                                                    cudaStream_t stream);
// The legacy p16/p256 scorer with BF16 MMA logits (exact against the decode's
// cuBLAS logits whenever the dot products are exact in FP32, e.g. the serving
// FP4-grid operands); the layer Plugin supplies the cuBLAS-per-query one.
cudaError_t mirage_deepseek_v4_prefill_index_scorer_legacy(void* opaque, const void* q,
                                                           void* weights, const void* cache,
                                                           void* scores, int score_stride,
                                                           int columns, int position_base,
                                                           int rows, cudaStream_t stream);
// Legacy scores from per-query cuBLAS logits (the decode's scored-indices
// epilogue): logits bf16, query r at logits + r * logit_stride, [64][c_r] with
// c_r = (position_base + r + 1) / 4; weights bf16 [rows][64] already scaled.
cudaError_t mirage_deepseek_v4_prefill_index_legacy_scores(const void* logits,
                                                           long long logit_stride,
                                                           const void* weights, void* scores,
                                                           int score_stride, int columns,
                                                           int position_base, int rows,
                                                           cudaStream_t stream);
cudaError_t mirage_deepseek_v4_prefill_index_weights(void* weights, int rows, cudaStream_t stream);
// Compressed entries of ratio-4 queries (positions position_base + r) from
// their scores, at list offset 128 as row0 + row (row0 >= 128, width >= 640):
// legacy top rows, or (legacy 0) the decode's R-idx list kernel.
cudaError_t mirage_deepseek_v4_prefill_index_lists(const void* scores, int score_stride, int columns,
                                                   int position_base, int rows, void* lists, int width,
                                                   int row0, int legacy, cudaStream_t stream);
// hc_post of M rows: branch bf16 [M][4096], residual bf16 [M][4][4096], post fp32
// [M][4], comb fp32 [M][16] -> output bf16 [M][4][4096] (the glue deepseek_v4_hc_post per row).
cudaError_t mirage_deepseek_v4_prefill_hc_post(const void* branch, const void* residual,
                                               const void* post, const void* comb, void* output,
                                               int rows, cudaStream_t stream);
cudaError_t mirage_deepseek_v4_prefill_attention(const MirageV4PrefillAttentionV1* args,
                                                 cudaStream_t stream);
const char* mirage_deepseek_v4_prefill_attention_stage_name(int stage);
int mirage_deepseek_v4_prefill_attention_stage_count();
}
