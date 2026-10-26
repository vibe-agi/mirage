// DSpark drafter glue kernels of the DeepSeek-V4.1-Flash-1017 TP4 drafter
// (module M3b-glue; cuda/dspark_glue_v41.cu; contracts in
// src/mirage/adapters/deepseek_v41_dspark_plan.py kernel_contracts()). Each
// entry is ONE rank's local piece of a drafter node; the collective between
// the pieces (ActivationInput hooks) is the caller's, so plugin.cpp's resident
// Plugin (src/plugin_dspark_nodes_v41.inc / plugin_dspark_launch_v41.inc)
// composes them and the GPU test emulates the four ranks in one process. Asynchronous on `stream`, allocation-free,
// programmatic dependent launches (cuda/pdl_v41.cuh). Every entry returns
// cudaErrorInvalidValue before launching anything when it declines an
// argument. Drafts are not bit-gated: the arithmetic follows the official
// formulas (FP32 accumulation, BF16 round-to-nearest at the official points)
// without replaying cuBLAS / TileLang summation orders.
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_DSPARK_GLUE_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_DSPARK_GLUE_V41_H_

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Geometry of the 1017 drafter (config.json). */
#define MIRAGE_V41_DSPARK_HIDDEN 5120
#define MIRAGE_V41_DSPARK_HC 4
#define MIRAGE_V41_DSPARK_BLOCK 5
#define MIRAGE_V41_DSPARK_WINDOW 128
#define MIRAGE_V41_DSPARK_MAIN_WIDTH 15360
#define MIRAGE_V41_DSPARK_VOCAB 129280
#define MIRAGE_V41_DSPARK_VOCAB_PART 32320
#define MIRAGE_V41_DSPARK_EXPERTS 128
#define MIRAGE_V41_DSPARK_TOPK 3
#define MIRAGE_V41_DSPARK_MARKOV_RANK 256
#define MIRAGE_V41_DSPARK_NOISE_TOKEN 128799
#define MIRAGE_V41_DSPARK_WORLD 4
/* Markov step: per-block (max, index) partials (505 blocks of 64 vocab rows). */
#define MIRAGE_V41_DSPARK_MARKOV_BLOCKS 505

/* The five nodes' kernel ids (the Plan's kernel_contracts), served by plugin.cpp's
 * resident_plugin() next to the window / attention kernels. */
#define MIRAGE_V41_DSPARK_EMBEDDING_KERNEL_ID "deepseek_v41.dspark_embedding.tp4_local.v1"
#define MIRAGE_V41_DSPARK_MAIN_PROJ_KERNEL_ID "deepseek_v41.dspark_main_proj.tp4_local.v1"
#define MIRAGE_V41_DSPARK_ROUTER_KERNEL_ID "deepseek_v41.router_sqrtsoftplus_top3.v1"
#define MIRAGE_V41_DSPARK_MARKOV_KERNEL_ID "deepseek_v41.dspark_markov_step.tp4_local.v1"
#define MIRAGE_V41_DSPARK_CONFIDENCE_KERNEL_ID "deepseek_v41.dspark_confidence.v1"
/* M12: the head over the 5 block rows on the drafter's own BF16 vocab quarter (the
 * decode's BF16 gemvx chain, mirage_v41_lm_head_bf16_rows; no workspace, no collective). */
#define MIRAGE_V41_DSPARK_LM_HEAD_KERNEL_ID "deepseek_v41.dspark_lm_head.tp4_local_bf16.v1"
/* D4 (H8): the same head on the drafter's FP8 vocab quarter (E4M3 + UE8M0 32 x 32 blocks,
 * mirage_v41_lm_head_fp8_rows; no workspace, no collective). */
#define MIRAGE_V41_DSPARK_LM_HEAD_FP8_KERNEL_ID "deepseek_v41.dspark_lm_head.tp4_local_fp8.v1"
/* Pinned workspace bytes (the Plan's deepseek_v41_dspark_workspace_bytes must equal
 * them). main_proj: act_quant of the 128 input rows (FP8 [128][15360] + UE8M0 bytes
 * [128][480]) + the gathered BF16 [4][128][1280] staging = 3,338,240. Markov: 505 x 8 B
 * (max, index) partials padded to 4,096 + the 4 x 8 B gather slots padded to 256. */
#define MIRAGE_V41_DSPARK_EMBEDDING_WORKSPACE_BYTES 0
#define MIRAGE_V41_DSPARK_MAIN_PROJ_WORKSPACE_BYTES 3338240
#define MIRAGE_V41_DSPARK_ROUTER_WORKSPACE_BYTES 0
#define MIRAGE_V41_DSPARK_MARKOV_WORKSPACE_BYTES 4352
#define MIRAGE_V41_DSPARK_MARKOV_PAIRS_OFFSET 4096
#define MIRAGE_V41_DSPARK_CONFIDENCE_WORKSPACE_BYTES 0
#define MIRAGE_V41_DSPARK_LM_HEAD_WORKSPACE_BYTES 0
#define MIRAGE_V41_DSPARK_LM_HEAD_FP8_WORKSPACE_BYTES 0

/* Embedding (forward_embed): rows 0..rows-1 of hidden BF16 [rows][4][5120] get
 * the 4 hc copies of embed[ids[j]] with ids = [anchor[0], noise, noise, ...],
 * read from this rank's vocab rows [begin, begin + count) (+0 for an id off
 * the rank, the official masked row); pre_mix FP32 [rows][4] = [1, 0, 0, 0].
 * The caller all-reduces hidden (BF16, R4: value + 0 + 0 + 0). `anchor` is a
 * device int64; the caller validates its range (one host read per step). */
cudaError_t mirage_v41_dspark_embedding(const long long* anchor, long long noise_token,
                                        const void* weight_bf16, long long begin, long long count,
                                        void* hidden_bf16, float* pre_mix, int rows,
                                        cudaStream_t stream);

/* main_proj over this rank's 1,280 output rows: out[e][n] = BF16(sum_k
 * x[e][k] * W[n][k] * 2^(sx[e][k/32]-127) * 2^(sw[n/32][k/32]-127)) for
 * e < rows (1..128), n < 1,280, K = 15,360; x_fp8 [rows][15360] E4M3 with
 * UE8M0 scale bytes sx [rows][480] (mirage_v41_act_quant's output), W E4M3
 * [1280][15360] with sw [40][480]. out: BF16 [rows][1280], written where the
 * caller's all-gather expects this rank's quarter (staging + rank*rows*1280). */
cudaError_t mirage_v41_dspark_main_proj_rows(const void* x_fp8, const void* x_scale,
                                             const void* w_fp8, const void* w_scale,
                                             void* out_bf16, int rows, cudaStream_t stream);

/* main_norm after the gather: gathered BF16 [4][rows][1280] (rank-major, as
 * all_gather_fp32 lays the quarters out) -> main_x BF16 [rows][5120], row e:
 * y = cat_r gathered[r][e]; main_x = BF16(w * (y * rsqrt(mean(y^2) + 1e-20)))
 * in FP32 (the official RMSNorm). main_x rows >= rows are not written. */
cudaError_t mirage_v41_dspark_main_norm_gathered(const void* gathered_bf16,
                                                 const void* norm_weight_bf16, void* main_x_bf16,
                                                 int rows, cudaStream_t stream);

/* The drafter Gate (128 experts, top-3): x BF16 [rows][5120], gate BF16
 * [128][5120], bias FP32 [128]. Per row: logit = FP32 dot(x, gate[e]);
 * score = sqrtf(log1pf(expf(logit))); selection = score + bias; the three
 * largest selections (strictly greater first, ties by ascending expert id;
 * NaN never selected) are emitted in ASCENDING expert id order; weights =
 * score / (s0 + s1 + s2 + 1e-20) * 1.5 in that order. Fewer than three
 * eligible experts: -1 ids and 0 weights for the missing slots. */
cudaError_t mirage_v41_dspark_router_top3(const void* x_bf16, const void* gate_bf16,
                                          const float* bias, int* route_ids, float* route_weights,
                                          int rows, cudaStream_t stream);

/* One Markov step, local part: embed_out BF16 [256] = embed[token[0]] (the
 * replicated markov.embed row); bias[v] = FP32 dot(embed_f32, head[v]) over
 * this rank's vocab rows v < 32,320 (head_bf16 = the quarter, global id =
 * begin + v); candidate = logits_row[begin + v] + bias[v] (FP32, not written
 * back); pair_out = (max candidate, global id) as (float, int32) under the
 * order value descending, index ascending (NaN never selected). partials:
 * MIRAGE_V41_DSPARK_MARKOV_BLOCKS x 8 bytes of scratch. A token outside
 * [0, 129,280) yields (-inf, INT32_MAX) and a zero embed_out (fail closed:
 * the final select emits -1). */
cudaError_t mirage_v41_dspark_markov_local(const float* logits_row, const long long* token,
                                           const void* embed_bf16, const void* head_bf16,
                                           long long begin, void* embed_out_bf16, void* partials,
                                           void* pair_out, cudaStream_t stream);

/* After the 8-byte all-gather: pairs (float, int32) x world -> token_out[0] =
 * the index of the largest value (ties: the lowest index), or -1 when that
 * index is not a vocab id. */
cudaError_t mirage_v41_dspark_markov_select(const void* pairs, int world, long long* token_out,
                                            cudaStream_t stream);

/* ---- V2 coupled drafts (MIRAGE_V41_DSPARK_COUPLED=1; docs/plans/deepseek-v41-dspark-
 * drafter.md §5.7). A sampled request's Markov step i draws its token with the TARGET's
 * sampler definition (backends/deepseek_v4_ffn/.../sampler.hpp: temperature, top-k,
 * top-p, Philox4x32-10 keyed by the request's seed at the draft's absolute position
 * P + 2 + i) over the drafter's biased logits, through the M7b TP candidate exchange
 * (mirage_deepseek_v4_sample_tp_*), so a draft equals the target's draw whenever the two
 * distributions agree. The greedy chain above is unchanged. */
struct MirageV41DsparkSampling {
  unsigned mode;        /* 1: sample (temperature > 0); anything else is refused here */
  float temperature;
  float top_p;
  unsigned top_k;
  unsigned long long seed;
};

/* mirage_v41_dspark_markov_local plus values_out[v] = the biased candidate of this rank's
 * vocab row v (logits_row[begin + v] + bias[v], v < 32,320; the values the pair is the
 * maximum of), fp32, 16-byte aligned. Same pair, embed row and partials bits as
 * mirage_v41_dspark_markov_local. values_out is not written for an invalid token. */
cudaError_t mirage_v41_dspark_markov_local_values(const float* logits_row, const long long* token,
                                                  const void* embed_bf16, const void* head_bf16,
                                                  long long begin, void* embed_out_bf16, void* partials,
                                                  void* pair_out, float* values_out, cudaStream_t stream);

/* After the pair gather: header[2r] = rank r's value, header[2r + 1] = (float) its id
 * (the M7b all-reduced local-argmax header, 2 * world floats; a sentinel id outside the
 * vocab becomes -1) and the device SamplerParams (32 bytes, 8-byte aligned) of the draw
 * {mode 1, temperature, top_p, top_k, seed, position}. `sampling` is read on the host. */
cudaError_t mirage_v41_dspark_markov_sample_prepare(const void* pairs, int world, float* header,
                                                    const struct MirageV41DsparkSampling* sampling,
                                                    unsigned long long position, void* params_out,
                                                    cudaStream_t stream);

/* After mirage_deepseek_v4_sample_tp_merge (and the owner scan when it ran): token_out[0]
 * = the decision's token when its path is resolved (0) or owner-scan (1) with a vocab id;
 * otherwise (the full-exchange fallback, degenerate logits) token_out keeps the greedy
 * token mirage_v41_dspark_markov_select wrote (drafts are not bit-gated; every rank takes
 * the same branch from the same gathered bytes). */
cudaError_t mirage_v41_dspark_markov_sample_finish(const void* decision, long long* token_out,
                                                   cudaStream_t stream);

/* Confidence head + draft pack. hidden BF16 [5][4][5120] and pre_mix FP32
 * [5][4] (the last block's output and ffn_pre): x_i = BF16(sum_c pre[i][c] *
 * hidden[i][c]) (hc_pre, the glue's sequential FP32 fold); confidence[i] =
 * FP32 dot(proj_f32, cat(x_i, embed_i)) with proj BF16 [5376] widened (the
 * official FP32 Linear); drafts[i] = tokens[i][0]. */
struct MirageV41DsparkConfidenceInputs {
  const void* embed_bf16[MIRAGE_V41_DSPARK_BLOCK];
  const long long* token[MIRAGE_V41_DSPARK_BLOCK];
};
cudaError_t mirage_v41_dspark_confidence(const void* hidden_bf16, const float* pre_mix,
                                         const struct MirageV41DsparkConfidenceInputs* inputs,
                                         const void* proj_bf16, long long* drafts,
                                         float* confidence, cudaStream_t stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_DSPARK_GLUE_V41_H_ */
