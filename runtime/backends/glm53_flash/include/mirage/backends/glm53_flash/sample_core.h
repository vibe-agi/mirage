// Host / device logic of the GLM sampled verify (roadmap #2 phase 1a, docs/plans/glm-sampling-design.md §2.3, §3.3,
// §3.5): which verify rows draw, how the full-row exchange is chunked, how the gathered chunks map onto full rows, and
// the acceptance walk (a draft is accepted iff it equals its row's draw). cuda/sample.cu's kernels are thin wrappers
// around these functions and the CPU tests (tests/sample_host_test.cpp) call the same code, so the indexing and the
// stop rule are checked without a GPU.
//
// Position keying (the SamplingParams contract, runtime/modules/model_runtime/sampling_params.hpp): a verify step at
// p0 = state[1] holds the last accepted token in row 0 and drafts in rows 1 ..; row r's logits predict the token at
// absolute position p0 + r + 1, so that is the position its Philox draw uses. The first token after a prompt of P + n
// tokens (kOpPrefill, state[1] = P + n after the prefill) draws at position state[1]; a 1-token final prompt piece runs
// as a verify step anchored at the last prompt token (p0 = P + n - 1), whose row 0 draws at p0 + 1: the same position
// and, by row identity, the same logits, so both paths give the same token.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define GLM53_SAMPLE_HD __host__ __device__ __forceinline__
#else
#define GLM53_SAMPLE_HD inline
#endif

namespace glm53_sample {

// Rows per full-row gather call: one row is this rank's 38,720-float logits slice (154,880 B); 6 rows (929,280 B) fit
// the RDMA ring's 1 MiB slot, 7 rows do not. A verify of R rows gathers ceil(R / 6) chunks (8 rows: 6 + 2).
constexpr int kChunkRows = 6;
constexpr int kMaxChunks = 3;  // R <= 16

GLM53_SAMPLE_HD int imin(int a, int b) { return a < b ? a : b; }
GLM53_SAMPLE_HD int imax(int a, int b) { return a > b ? a : b; }

// The rows that verify: min(rows, max(1, *active)), or every row without a cutoff (active == nullptr: tau = 0).
GLM53_SAMPLE_HD int active_rows(const int* active, int rows) {
  return active != nullptr ? imin(rows, imax(1, *active)) : rows;
}

GLM53_SAMPLE_HD int chunks(int rows) { return (rows + kChunkRows - 1) / kChunkRows; }
GLM53_SAMPLE_HD int chunk_first(int chunk) { return chunk * kChunkRows; }
GLM53_SAMPLE_HD int chunk_rows(int rows, int chunk) { return imin(kChunkRows, rows - chunk * kChunkRows); }

// Rows chunk `chunk` moves under the cutoff (RdmaGather::gather_rows' device count): its rows before lim, at least 1
// (gather_rows always moves one row; a chunk wholly past the cutoff moves one stale row nobody reads).
GLM53_SAMPLE_HD int chunk_count(int lim, int rows, int chunk) {
  const int n = lim - chunk_first(chunk);
  return imax(1, imin(chunk_rows(rows, chunk), n));
}

// Row r of a verify draws in sample mode only while it verifies (r < lim); later rows run the sampler's greedy floor
// (mode 0) and are never read (design invariant I4).
GLM53_SAMPLE_HD std::uint32_t row_mode(std::uint32_t template_mode, int row, int lim) {
  return template_mode == 1 && row < lim ? 1U : 0U;
}
GLM53_SAMPLE_HD std::uint64_t row_position(int p0, int row) {
  return static_cast<std::uint64_t>(p0) + static_cast<std::uint64_t>(row) + 1;
}

// The gathered layout of one chunk is [world][crows][vr] (rank w's rows at w * crows * vr: the all-gather's rank
// order); full row (first_row + r) is the concatenation of the ranks' slices in rank order (rank w owns global ids
// [w * vr, (w + 1) * vr)). Source index of full[first_row + r][w * vr + i]:
GLM53_SAMPLE_HD long long gathered_index(int w, int crows, int vr, int r, int i) {
  return (static_cast<long long>(w) * crows + r) * vr + i;
}
GLM53_SAMPLE_HD long long full_index(int vocab, int row, int w, int vr, int i) {
  return static_cast<long long>(row) * vocab + static_cast<long long>(w) * vr + i;
}

// Acceptance walk over the verifying rows (§3.5 with every row resolved, i.e. variant A): row 0 always emits; row r
// emits and the walk continues while r + 1 < lim and the draft tok[r + 1] equals row r's draw. Returns e, the last
// emitted row: rows 0 .. e are committed (tokens t_0 .. t_e), the next step is anchored at p0 + e + 1 with token t_e.
template <class RowToken>
GLM53_SAMPLE_HD int accept(const int* tok, int lim, RowToken row_token) {
  int e = 0;
  for (int r = 0; r < lim; ++r) {
    e = r;
    if (!(r + 1 < lim && tok[r + 1] == row_token(r))) break;
  }
  return e;
}

// 64-bit FNV-1a over 32-bit words (the lockstep digest, MIRAGE_GLM53_SAMPLE_CHECK=1).
GLM53_SAMPLE_HD std::uint64_t fnv_word(std::uint64_t h, std::uint32_t v) {
  for (int s = 0; s < 32; s += 8) {
    h ^= (v >> s) & 0xffU;
    h *= 0x100000001B3ULL;
  }
  return h;
}
constexpr std::uint64_t kFnvSeed = 0xCBF29CE484222325ULL;

}  // namespace glm53_sample
