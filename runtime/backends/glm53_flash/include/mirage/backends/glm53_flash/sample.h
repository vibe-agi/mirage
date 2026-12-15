// Sampled decoding glue for the captured GLM-5.3-Flash steps (cuda/sample.cu; roadmap #2 phase 1a,
// docs/plans/glm-sampling-design.md). The draws themselves are the DeepSeek M7 exact sampler
// (runtime/backends/deepseek_v4_ffn: mirage_deepseek_v4_sample over a full FP32 row, SamplerParams); these kernels
// prepare its per-row parameters, assemble full rows from the tensor-parallel vocab shards, run the acceptance walk and
// the one-row tail. Indexing and the walk live in sample_core.h (host / device, CPU-tested). Every kernel waits on its
// programmatic predecessor (glm53_pdl::wait) like the rest of the step.
#pragma once

#include <cuda_runtime.h>

extern "C" {
// params[r] (SamplerParams) = *tmpl with mode = tmpl.mode for r < lim (else 0, the greedy floor) and position =
// state[1] + r + 1; cnt[c] (c < chunks(rows)) = the rows chunk c of the full-row exchange moves (chunk_count).
// lim = min(rows, max(1, *active)), or rows when active is null.
cudaError_t mirage_glm53_sample_prep_rows(const int* state, const int* active, int rows, const void* tmpl,
                                          void* params, int* cnt, cudaStream_t s);
// One gathered chunk g ([world][crows][vr]) into full rows: full[first_row + r][w * vr + i] = g[(w * crows + r) * vr
// + i] for r < *cnt (cnt nullable: every row of the chunk). full rows are world * vr floats.
cudaError_t mirage_glm53_sample_assemble(const float* g, int world, int crows, int vr, int first_row, const int* cnt,
                                         float* full, cudaStream_t s);
// The sampled verify's advance: row r's token is its draw row_tok[r]; e = sample_core.h accept() over lim rows;
// out_tok[p + r] = row_tok[r] and out_lp[p + r] = the row's argmax log-probability (as advance_verify) for r <= e;
// state[0] = tok[0] = t_e, state[1] = p + e + 1, *n_pend = e + 1, stats[0] += 1, stats[1] += e; dlog (nullable) as
// advance_verify. cands: [world][rows][4] (logits_summary).
cudaError_t mirage_glm53_advance_verify_sampled(const long long* row_tok, const float* cands, int world, int rows,
                                                int* state, int* out_tok, float* out_lp, int* tok, int* n_pend,
                                                int* stats, const int* active, float* dlog, cudaStream_t s);
// One-row tail, staging: stage[i] = logits[(*row) * vr + i] (row nullable: row 0) and *params = *tmpl with position =
// state[1] (the drawn token's position: the step / prefill already advanced state[1] past the row's position).
cudaError_t mirage_glm53_sample_stage_row(const float* logits, int vr, const int* row, const int* state,
                                          const void* tmpl, float* stage, void* params, cudaStream_t s);
// One-row tail, result: out_tok[state[1] - 1] = *tok64; set_next != 0 (the one-row sampled reference step): also
// state[0] = *tok64 (the token the next one-row step embeds).
cudaError_t mirage_glm53_sample_finish(const long long* tok64, int* state, int* out_tok, int set_next, cudaStream_t s);
// Lockstep digest (MIRAGE_GLM53_SAMPLE_CHECK=1): FNV-1a over state[0..1], *n_pend, tok[0 .. ntok) and the decision
// tokens row_tok[0 .. nrow) with nrow = active_rows(active, nrow_max) -> digest[0..1] (the 64 bits as two floats' bit
// patterns, for the FP32 all-gather). check(digests [world][2]): check[0] += 1; check[1] += 1 if any rank's digest
// differs from rank 0's.
cudaError_t mirage_glm53_sample_digest(const int* state, const int* n_pend, const int* tok, int ntok,
                                       const long long* row_tok, int nrow_max, const int* active, float* digest,
                                       cudaStream_t s);
cudaError_t mirage_glm53_sample_digest_check(const float* digests, int world, int* check, cudaStream_t s);

// Decode #2 (M7b candidate-exchange sampled verify, kOpVerifyS = 11):
// Stages row `row` of `logits[rows][vr]` into `m7b_logits[64 + vr]` with the 2*world argmax header populated from
// `cands[world][rows][4]` (value + float(id) as expected by mirage_deepseek_v4_sample_tp_local). Skips if row >= lim.
cudaError_t mirage_glm53_m7b_prep_row(const float* logits, const float* cands, int world, int rows, int row, int vr,
                                      const int* active, float* m7b_logits, cudaStream_t s);
// Transposes all-gathered M7b candidate blocks from [world][rows][block_u64s] to [rows][world][block_u64s].
cudaError_t mirage_glm53_m7b_transpose_blocks(const void* recv_wr, int world, int rows, int block_u64s, void* recv_rw,
                                              cudaStream_t s);
// Extracts per-row tokens into row_tok[0..rows) and writes dev_status[0] = active_rows, dev_status[1+r] = decision[r].path
// (0 = resolved, 1 = owner_scan, 2 = full; 0 for inactive rows r >= lim) for lockstep host fallback check.
cudaError_t mirage_glm53_m7b_extract(const void* decisions, int rows, const int* active, long long* row_tok,
                                     int* dev_status, cudaStream_t s);
// Copies decision->token -> *tok_out after owner-scan tp_finish.
cudaError_t mirage_glm53_m7b_copy_token(const void* decision, long long* tok_out, cudaStream_t s);
}
