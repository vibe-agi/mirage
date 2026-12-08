// GLM-5.3-Flash decode-step glue for a CUDA-graph-captured step: everything that depends on the token or the
// position reads it from device memory (`state` = {token, position}), so one captured graph serves every step.
//
//   embed_streams   streams[i][d] = embed[token][d] for the hc_mult (4) streams (Glm5NextTextModel: expand); a token
//                   -(1 + s) takes row s of the media rows instead (an image's vision-tower output, roadmap #4)
//   to_bf16         y = bf16_rn(x) (after the FP32 all-reduce of the tensor-parallel partials)
//   write_at_pos    dst[position][0:n] = src[0:n] (the DSA latent cache)
//   indexer_entry   packed[position] = key (128) | gate (128) | 1.0 (the official update_indexer layout)
//   pool_key_step   when position + 1 completes a pool (multiple of 4): that pool's key (indexer.cu pool_keys)
//   hc_mean         final[d] = bf16(mean_i streams[i][d])  (FP32 sum; Glm5NextTextHyperHead)
//   logits_summary  per rank vocab slice: (max, argmax, log-sum-exp, the forced next token's logit)
//   advance         after the all-gathered summaries: next token (forced or argmax), position += 1, log-probs
//   fp8_to_bf16     w_bf16 = bf16_rn(float(w8) * scale) (load time: kv_b for the sparse MLA kernel)
//
// Span variants (*_rows): R consecutive positions p .. p + R - 1 (p = state[1]) in one step, row r = position p + r,
// the row tokens in tok[r]. Each row computes exactly what the one-row kernel computes at its position.
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/step.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace {

// tok[r] < 0: a media row, -(1 + s) = row s of `slab` (the per-command staging area the op-13 broadcast filled, or the
// batch --media rows): the vision tower's output replaces the token embedding before the mHC expansion, as HF splices
// image features into inputs_embeds (masked_scatter) before expanding to the streams. Without a slab (media off) the
// host never sends a negative token; zeros keep a stray one from reading outside a buffer.
__global__ void embed_streams(const __nv_bfloat16* __restrict__ embed, const __nv_bfloat16* __restrict__ slab,
                              const int* __restrict__ tok, int h, int hc, __nv_bfloat16* __restrict__ streams) {
  glm53_pdl::wait();
  const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (d >= h) return;
  const int t = tok[r];
  const __nv_bfloat16 v = t >= 0 ? embed[static_cast<long long>(t) * h + d]
                                 : (slab ? slab[(-1LL - t) * h + d] : __float2bfloat16_rn(0.0f));
  for (int i = 0; i < hc; ++i) streams[(static_cast<long long>(r) * hc + i) * h + d] = v;
}

__global__ void to_bf16(const float* __restrict__ x, int n, __nv_bfloat16* __restrict__ y) {
  glm53_pdl::wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2bfloat16_rn(x[i]);
}

__global__ void write_at_pos(const __nv_bfloat16* __restrict__ src, int n, const int* __restrict__ state,
                             __nv_bfloat16* __restrict__ dst, long long ld) {
  glm53_pdl::wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;  // src rows of n
  if (i < n) dst[static_cast<long long>(state[1] + r) * ld + i] = src[static_cast<long long>(r) * n + i];
}

// write_at_pos of two banks of `bank` rows in one launch (the 2-way joint step): bank b's rows go to dst_b at its own
// state_b[1] (the same element copies as one write_at_pos launch per bank).
__global__ void write_at_pos2(const __nv_bfloat16* __restrict__ src, int n, const int* __restrict__ state0,
                              __nv_bfloat16* __restrict__ dst0, const int* __restrict__ state1,
                              __nv_bfloat16* __restrict__ dst1, long long ld, int bank) {
  glm53_pdl::wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;  // src rows of n, bank = r / bank
  const bool second = r >= bank;
  const int* state = second ? state1 : state0;
  __nv_bfloat16* dst = second ? dst1 : dst0;
  if (i < n) dst[static_cast<long long>(state[1] + r % bank) * ld + i] = src[static_cast<long long>(r) * n + i];
}

__global__ void indexer_entry(const __nv_bfloat16* __restrict__ key, const __nv_bfloat16* __restrict__ gate,
                              const int* __restrict__ state, __nv_bfloat16* __restrict__ packed) {
  glm53_pdl::wait();
  const int i = threadIdx.x, r = blockIdx.x;  // 128 threads per row
  __nv_bfloat16* row = packed + static_cast<long long>(state[1] + r) * 257;
  row[i] = key[r * 128 + i];
  row[128 + i] = gate[r * 128 + i];
  if (i == 0) row[256] = __float2bfloat16_rn(1.0f);
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// indexer.cu pool_keys for the single pool the newest token completes (one warp).
__global__ void pool_key_step(const __nv_bfloat16* __restrict__ packed, const __nv_bfloat16* __restrict__ ape,
                              const int* __restrict__ state, __nv_bfloat16* __restrict__ out) {
  glm53_pdl::wait();
  const int tokens = state[1] + 1 + static_cast<int>(blockIdx.x);  // row blockIdx.x
  if (tokens % 4 != 0) return;
  const int p = tokens / 4 - 1;
  const int lane = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = lane + 32 * i;
    float logit[4], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      logit[j] = __bfloat162float(packed[(4LL * p + j) * 257 + 128 + c]) + __bfloat162float(ape[j * 128 + c]);
      mx = fmaxf(mx, logit[j]);
    }
    float e[4], s = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) { e[j] = expf(logit[j] - mx); s += e[j]; }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc += bf16r(bf16r(e[j] / s) * __bfloat162float(packed[(4LL * p + j) * 257 + c]));
    out[static_cast<long long>(p) * 128 + c] = __float2bfloat16_rn(acc);
  }
}

__global__ void hc_mean(const __nv_bfloat16* __restrict__ streams, int h, int hc, __nv_bfloat16* __restrict__ out) {
  glm53_pdl::wait();
  const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (d >= h) return;
  float s = 0.0f;
  for (int i = 0; i < hc; ++i) s += __bfloat162float(streams[(static_cast<long long>(r) * hc + i) * h + d]);
  out[static_cast<long long>(r) * h + d] = __float2bfloat16_rn(s / static_cast<float>(hc));
}

// One CTA of 1024 threads over this rank's vocab slice: cand[0..3] = (largest logit, its global index (ties: lowest
// index) as int bits, log-sum-exp of the slice, the logit of the forced next token teacher[position + 1] when that
// token lies in this slice, else -inf).
__device__ __forceinline__ void block_argmax(float& v, int& idx, float* bv, int* bi) {
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffU, v, off);
    const int oi = __shfl_xor_sync(0xffffffffU, idx, off);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __syncthreads();
  if (lane == 0) { bv[warp] = v; bi[warp] = idx; }
  __syncthreads();
  v = lane < blockDim.x / 32 ? bv[lane] : -INFINITY;
  idx = lane < blockDim.x / 32 ? bi[lane] : 0x7fffffff;
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffU, v, off);
    const int oi = __shfl_xor_sync(0xffffffffU, idx, off);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
}

__global__ void logits_summary(const float* __restrict__ logits, int n, int index_base, const int* __restrict__ state,
                               const int* __restrict__ teacher, int teacher_len, float* __restrict__ cand) {
  glm53_pdl::wait();
  const int row = blockIdx.x;  // logits [rows][n], cand [rows][4]
  logits += static_cast<long long>(row) * n;
  cand += 4 * row;
  __shared__ float bv[32];
  __shared__ int bi[32];
  __shared__ float red[32];
  float v = -INFINITY;
  int idx = 0x7fffffff;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float x = logits[i];
    if (x > v) { v = x; idx = i; }
  }
  block_argmax(v, idx, bv, bi);  // every warp-0 lane holds the slice maximum; broadcast through shared
  __shared__ float mx_s;
  __shared__ int mi_s;
  if (threadIdx.x == 0) { mx_s = v; mi_s = idx; }
  __syncthreads();
  const float mx = mx_s;
  float s = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) s += expf(logits[i] - mx);
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffU, s, off);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w = 0; w < blockDim.x / 32; ++w) t += red[w];
    const int pos = state[1] + row;
    float probe = -INFINITY;
    const int tl = teacher_len >= 0 ? teacher_len : state[3];  // < 0: the teacher length lives in state[3] (serving)
    if (teacher && pos + 1 < tl) {
      const int tok = teacher[pos + 1] - index_base;
      if (tok >= 0 && tok < n) probe = logits[tok];
    }
    cand[0] = mx;
    cand[1] = __int_as_float(index_base + mi_s);
    cand[2] = mx + logf(t);
    cand[3] = probe;
  }
}

// cands: [world][rows][4] from the all-gather. Per row r (position p + r): the argmax (ties: lowest index), its
// log-probability, and the log-probability of the forced token (-inf when there is none). The next step: position
// p + rows; its row tokens tok[t] = teacher[p + rows + t] while the teacher lasts (prefill / teacher forcing; the
// length is teacher_len, or state[3] when teacher_len < 0), else
// the last row's argmax; state[0] = tok[0] (tok may alias state: the one-row step passes tok = state).
__device__ __forceinline__ void row_summary(const float* __restrict__ cands, int world, int rows, int row, int& idx,
                                            float& lp, float& forced) {
  float v = -INFINITY, lse_max = -INFINITY, probe = -INFINITY;
  idx = 0x7fffffff;
  for (int r = 0; r < world; ++r) {
    const float* c = cands + 4 * (static_cast<long long>(r) * rows + row);
    const int ci = __float_as_int(c[1]);
    if (c[0] > v || (c[0] == v && ci < idx)) { v = c[0]; idx = ci; }
    lse_max = fmaxf(lse_max, c[2]);
    probe = fmaxf(probe, c[3]);
  }
  float s = 0.0f;
  for (int r = 0; r < world; ++r) s += expf(cands[4 * (static_cast<long long>(r) * rows + row) + 2] - lse_max);
  const float lse = lse_max + logf(s);
  lp = v - lse;
  forced = probe - lse;
}

__global__ void advance(const float* __restrict__ cands, int world, int rows, int* __restrict__ state,
                        const int* __restrict__ teacher, int teacher_len, int* __restrict__ out_argmax,
                        float* __restrict__ out_lp, float* __restrict__ out_forced_lp, int* tok,
                        int* __restrict__ n_pend) {
  glm53_pdl::wait();
  const int pos = state[1];
  int last = 0;
  for (int row = 0; row < rows; ++row) {
    int idx;
    float lp, forced;
    row_summary(cands, world, rows, row, idx, lp, forced);
    out_argmax[pos + row] = idx;
    out_lp[pos + row] = lp;
    out_forced_lp[pos + row] = forced;
    last = idx;
  }
  const int next = pos + rows;
  const int tl = teacher_len >= 0 ? teacher_len : state[3];
  for (int t = rows - 1; t >= 0; --t)  // descending: tok == state writes tok[0] (= state[0]) last
    tok[t] = (teacher && next + t < tl) ? teacher[next + t] : last;
  state[0] = tok[0];
  state[1] = next;
  if (n_pend) *n_pend = 0;  // the KDA states now hold every row
}

// Greedy verify of a linear draft chain: row r (position p + r) holds tok[r]: tok[0] the last accepted token (not
// yet processed), tok[1 ..] the drafts. g_r = row r's argmax; n_match = the longest prefix t = 1 .. with
// tok[t] == g_{t-1}. Rows 0 .. n_match are committed (out_*[p + r]; the generated tokens are g_0 .. g_{n_match});
// next: position p + n_match + 1, token g_{n_match}; *n_pend = n_match + 1 (the KDA rows the next step replays).
// stats[0] += 1 (steps), stats[1] += n_match (accepted drafts).
__global__ void advance_verify(const float* __restrict__ cands, int world, int rows, int* __restrict__ state,
                               int* __restrict__ out_argmax, float* __restrict__ out_lp, int* __restrict__ tok,
                               int* __restrict__ n_pend, int* __restrict__ stats, const int* __restrict__ active,
                               float* __restrict__ dlog) {
  glm53_pdl::wait();
  const int pos = state[1];
  const int lim = active ? min(rows, max(1, *active)) : rows;
  int n_match = 0, g = 0;
  for (int row = 0; row < rows; ++row) {
    int idx;
    float lp, forced;
    row_summary(cands, world, rows, row, idx, lp, forced);
    out_argmax[pos + row] = idx;
    out_lp[pos + row] = lp;
    g = idx;
    if (row + 1 < lim && tok[row + 1] == idx) { n_match = row + 1; continue; }
    break;
  }
  if (dlog) {
    const int i = stats[0] & 4095;
    dlog[i * 16] = static_cast<float>(n_match);
    dlog[i * 16 + 15] = static_cast<float>(lim);
  }
  state[0] = g;
  state[1] = pos + n_match + 1;
  tok[0] = g;
  *n_pend = n_match + 1;
  stats[0] += 1;
  stats[1] += n_match;
}

// Test drafter: tok[t] = oracle[p + t] for t = 1 .. rows - 1 (p = state[1]), the oracle being the expected greedy
// sequence; corrupt > 0: (oracle + 1) wherever (p + t) % corrupt == 0. Past the oracle: token 0.
__global__ void oracle_draft(const int* __restrict__ oracle, int oracle_len, int corrupt, const int* __restrict__ state,
                             int rows, int* __restrict__ tok) {
  glm53_pdl::wait();
  const int t = threadIdx.x + 1;
  if (t >= rows) return;
  const int q = state[1] + t;
  int v = q < oracle_len ? oracle[q] : 0;
  if (corrupt > 0 && q % corrupt == 0) v += 1;
  tok[t] = v;
}

__global__ void fp8_to_bf16(const std::uint8_t* __restrict__ w, long long n, float scale,
                            __nv_bfloat16* __restrict__ out) {
  glm53_pdl::wait();
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(w[i]), __NV_E4M3);
  out[i] = __float2bfloat16_rn(__half2float(*reinterpret_cast<const __half*>(&hr)) * scale);
}

}  // namespace

extern "C" {
cudaError_t mirage_glm53_embed_rows_media(const void* embed, const void* slab, const int* tok, int rows, int h, int hc,
                                          void* streams, cudaStream_t s) {
  glm53_pdl::launch(embed_streams, dim3((h + 255) / 256, rows), 256, 0, s, static_cast<const __nv_bfloat16*>(embed),
                    static_cast<const __nv_bfloat16*>(slab), tok, h, hc, static_cast<__nv_bfloat16*>(streams));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_embed_rows(const void* embed, const int* tok, int rows, int h, int hc, void* streams,
                                    cudaStream_t s) {
  return mirage_glm53_embed_rows_media(embed, nullptr, tok, rows, h, hc, streams, s);
}
cudaError_t mirage_glm53_embed_streams(const void* embed, const int* state, int h, int hc, void* streams,
                                       cudaStream_t s) {
  return mirage_glm53_embed_rows(embed, state, 1, h, hc, streams, s);
}
cudaError_t mirage_glm53_to_bf16(const float* x, int n, void* y, cudaStream_t s) {
  glm53_pdl::launch(to_bf16, (n + 255) / 256, 256, 0, s, x, n, static_cast<__nv_bfloat16*>(y));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_write_at_pos_rows(const void* src, int rows, int n, const int* state, void* dst, long long ld,
                                           cudaStream_t s) {
  glm53_pdl::launch(write_at_pos, dim3((n + 255) / 256, rows), 256, 0, s, static_cast<const __nv_bfloat16*>(src), n, state,
                                                           static_cast<__nv_bfloat16*>(dst), ld);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_write_at_pos2(const void* src, int bank, int n, const int* state0, void* dst0,
                                       const int* state1, void* dst1, long long ld, cudaStream_t s) {
  if (bank <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(write_at_pos2, dim3((n + 255) / 256, 2 * bank), 256, 0, s, static_cast<const __nv_bfloat16*>(src), n,
                    state0, static_cast<__nv_bfloat16*>(dst0), state1, static_cast<__nv_bfloat16*>(dst1), ld, bank);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_write_at_pos(const void* src, int n, const int* state, void* dst, long long ld,
                                      cudaStream_t s) {
  glm53_pdl::launch(write_at_pos, (n + 255) / 256, 256, 0, s, static_cast<const __nv_bfloat16*>(src), n, state,
                                               static_cast<__nv_bfloat16*>(dst), ld);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_indexer_entry_rows(const void* key, const void* gate, int rows, const int* state, void* packed,
                                            cudaStream_t s) {
  glm53_pdl::launch(indexer_entry, rows, 128, 0, s, static_cast<const __nv_bfloat16*>(key), static_cast<const __nv_bfloat16*>(gate),
                                     state, static_cast<__nv_bfloat16*>(packed));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_indexer_entry(const void* key, const void* gate, const int* state, void* packed,
                                       cudaStream_t s) {
  glm53_pdl::launch(indexer_entry, 1, 128, 0, s, static_cast<const __nv_bfloat16*>(key), static_cast<const __nv_bfloat16*>(gate),
                                  state, static_cast<__nv_bfloat16*>(packed));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_pool_key_rows(const void* packed, const void* ape, int rows, const int* state, void* pool_keys,
                                        cudaStream_t s) {
  glm53_pdl::launch(pool_key_step, rows, 32, 0, s, static_cast<const __nv_bfloat16*>(packed), static_cast<const __nv_bfloat16*>(ape),
                                    state, static_cast<__nv_bfloat16*>(pool_keys));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_pool_key_step(const void* packed, const void* ape, const int* state, void* pool_keys,
                                       cudaStream_t s) {
  glm53_pdl::launch(pool_key_step, 1, 32, 0, s, static_cast<const __nv_bfloat16*>(packed), static_cast<const __nv_bfloat16*>(ape),
                                 state, static_cast<__nv_bfloat16*>(pool_keys));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_hc_mean_rows(const void* streams, int rows, int h, int hc, void* out, cudaStream_t s) {
  glm53_pdl::launch(hc_mean, dim3((h + 255) / 256, rows), 256, 0, s, static_cast<const __nv_bfloat16*>(streams), h, hc,
                                                      static_cast<__nv_bfloat16*>(out));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_hc_mean(const void* streams, int h, int hc, void* out, cudaStream_t s) {
  glm53_pdl::launch(hc_mean, (h + 255) / 256, 256, 0, s, static_cast<const __nv_bfloat16*>(streams), h, hc,
                                          static_cast<__nv_bfloat16*>(out));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_logits_summary_rows(const float* logits, int rows, int n, int index_base, const int* state,
                                             const int* teacher, int teacher_len, float* cand, cudaStream_t s) {
  glm53_pdl::launch(logits_summary, rows, 1024, 0, s, logits, n, index_base, state, teacher, teacher_len, cand);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_logits_summary(const float* logits, int n, int index_base, const int* state,
                                        const int* teacher, int teacher_len, float* cand, cudaStream_t s) {
  return mirage_glm53_logits_summary_rows(logits, 1, n, index_base, state, teacher, teacher_len, cand, s);
}
cudaError_t mirage_glm53_advance_rows(const float* cands, int world, int rows, int* state, const int* teacher,
                                      int teacher_len, int* out_argmax, float* out_lp, float* out_forced_lp, int* tok,
                                      int* n_pend, cudaStream_t s) {
  glm53_pdl::launch(advance, 1, 1, 0, s, cands, world, rows, state, teacher, teacher_len, out_argmax, out_lp, out_forced_lp, tok,
                          n_pend);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_advance(const float* cands, int world, int* state, const int* teacher, int teacher_len,
                                 int* out_argmax, float* out_lp, float* out_forced_lp, cudaStream_t s) {
  return mirage_glm53_advance_rows(cands, world, 1, state, teacher, teacher_len, out_argmax, out_lp, out_forced_lp,
                                   state, nullptr, s);
}
cudaError_t mirage_glm53_advance_verify(const float* cands, int world, int rows, int* state, int* out_argmax,
                                        float* out_lp, int* tok, int* n_pend, int* stats, const int* active,
                                        float* dlog, cudaStream_t s) {
  if (rows < 2 || rows > 16) return cudaErrorInvalidValue;
  glm53_pdl::launch(advance_verify, 1, 1, 0, s, cands, world, rows, state, out_argmax, out_lp, tok, n_pend, stats,
                    active, dlog);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_oracle_draft(const int* oracle, int oracle_len, int corrupt, const int* state, int rows,
                                      int* tok, cudaStream_t s) {
  if (rows < 2 || rows > 16) return cudaErrorInvalidValue;
  glm53_pdl::launch(oracle_draft, 1, 32, 0, s, oracle, oracle_len, corrupt, state, rows, tok);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_fp8_to_bf16(const void* w, long long n, float scale, void* out, cudaStream_t s) {
  glm53_pdl::launch(fp8_to_bf16, static_cast<unsigned>((n + 255) / 256), 256, 0, s, static_cast<const std::uint8_t*>(w), n, scale,
                                                                     static_cast<__nv_bfloat16*>(out));
  return cudaGetLastError();
}
}
