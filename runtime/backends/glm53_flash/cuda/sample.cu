// GLM-5.3-Flash sampled decoding glue (include/mirage/backends/glm53_flash/sample.h): the per-row sampler parameters,
// the full-row assembly of the tensor-parallel vocab shards, the sampled verify's acceptance walk, the one-row tail and
// the lockstep digest. The indexing and the walk are sample_core.h's (shared with the CPU tests); the token draws are
// the DeepSeek M7 sampler's (mirage_deepseek_v4_sample), launched by the engine between these kernels.
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/sample.h"
#include "mirage/backends/glm53_flash/sample_core.h"
#include "mirage/backends/deepseek_v4_ffn/sampler.hpp"

#include <cstdint>

namespace {

using Params = mirage::backends::deepseek_v4_ffn::SamplerParams;
using Decision = mirage::backends::deepseek_v4_ffn::SamplerDecision;
namespace core = glm53_sample;

__global__ void prep_rows(const int* __restrict__ state, const int* __restrict__ active, int rows,
                          const Params* __restrict__ tmpl, Params* __restrict__ params, int* __restrict__ cnt) {
  glm53_pdl::wait();
  const int lim = core::active_rows(active, rows);
  const int r = static_cast<int>(threadIdx.x);
  if (r < rows) {
    Params p = *tmpl;
    p.mode = core::row_mode(p.mode, r, lim);
    p.position = core::row_position(state[1], r);
    params[r] = p;
  }
  if (r < core::chunks(rows)) cnt[r] = core::chunk_count(lim, rows, r);
}

// grid (x: float4 blocks of a row slice, y: rank, z: row of the chunk)
__global__ void assemble4(const float4* __restrict__ g, int crows, int vr4, int first_row, const int* __restrict__ cnt,
                          int world, float4* __restrict__ full) {
  glm53_pdl::wait();
  const int r = static_cast<int>(blockIdx.z), w = static_cast<int>(blockIdx.y);
  if (r >= (cnt != nullptr ? *cnt : crows)) return;
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= vr4) return;
  full[core::full_index(world * vr4, first_row + r, w, vr4, i)] = g[core::gathered_index(w, crows, vr4, r, i)];
}
__global__ void assemble1(const float* __restrict__ g, int crows, int vr, int first_row, const int* __restrict__ cnt,
                          int world, float* __restrict__ full) {
  glm53_pdl::wait();
  const int r = static_cast<int>(blockIdx.z), w = static_cast<int>(blockIdx.y);
  if (r >= (cnt != nullptr ? *cnt : crows)) return;
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= vr) return;
  full[core::full_index(world * vr, first_row + r, w, vr, i)] = g[core::gathered_index(w, crows, vr, r, i)];
}

// step.cu row_summary (the same code): the row's global argmax and its log-probability from the all-gathered
// per-rank summaries; here only the log-probability is kept (out_lp keeps its "argmax log-prob" meaning).
__device__ __forceinline__ float row_argmax_lp(const float* __restrict__ cands, int world, int rows, int row) {
  float v = -INFINITY, lse_max = -INFINITY;
  int idx = 0x7fffffff;
  for (int r = 0; r < world; ++r) {
    const float* c = cands + 4 * (static_cast<long long>(r) * rows + row);
    const int ci = __float_as_int(c[1]);
    if (c[0] > v || (c[0] == v && ci < idx)) { v = c[0]; idx = ci; }
    lse_max = fmaxf(lse_max, c[2]);
  }
  float s = 0.0f;
  for (int r = 0; r < world; ++r) s += expf(cands[4 * (static_cast<long long>(r) * rows + row) + 2] - lse_max);
  return v - (lse_max + logf(s));
}

__global__ void advance_verify_sampled(const long long* __restrict__ row_tok, const float* __restrict__ cands,
                                       int world, int rows, int* __restrict__ state, int* __restrict__ out_tok,
                                       float* __restrict__ out_lp, int* __restrict__ tok, int* __restrict__ n_pend,
                                       int* __restrict__ stats, const int* __restrict__ active,
                                       float* __restrict__ dlog) {
  glm53_pdl::wait();
  const int pos = state[1];
  const int lim = core::active_rows(active, rows);
  const int e = core::accept(tok, lim, [&](int r) { return static_cast<int>(row_tok[r]); });
  for (int r = 0; r <= e; ++r) {
    out_tok[pos + r] = static_cast<int>(row_tok[r]);
    out_lp[pos + r] = row_argmax_lp(cands, world, rows, r);
  }
  const int g = static_cast<int>(row_tok[e]);
  if (dlog) {
    const int i = stats[0] & 4095;
    dlog[i * 16] = static_cast<float>(e);
    dlog[i * 16 + 15] = static_cast<float>(lim);
  }
  state[0] = g;
  state[1] = pos + e + 1;
  tok[0] = g;
  *n_pend = e + 1;
  stats[0] += 1;
  stats[1] += e;
}

__global__ void stage_row(const float* __restrict__ logits, int vr, const int* __restrict__ row,
                          const int* __restrict__ state, const Params* __restrict__ tmpl, float* __restrict__ stage,
                          Params* __restrict__ params) {
  glm53_pdl::wait();
  const long long base = static_cast<long long>(row != nullptr ? *row : 0) * vr;
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < vr) stage[i] = logits[base + i];
  if (i == 0) {
    Params p = *tmpl;
    p.position = static_cast<std::uint64_t>(state[1]);
    *params = p;
  }
}

__global__ void finish(const long long* __restrict__ tok64, int* __restrict__ state, int* __restrict__ out_tok,
                       int set_next) {
  glm53_pdl::wait();
  const int t = static_cast<int>(*tok64);
  out_tok[state[1] - 1] = t;
  if (set_next) state[0] = t;
}

__global__ void digest(const int* __restrict__ state, const int* __restrict__ n_pend, const int* __restrict__ tok,
                       int ntok, const long long* __restrict__ row_tok, int nrow_max, const int* __restrict__ active,
                       float* __restrict__ out) {
  glm53_pdl::wait();
  std::uint64_t h = core::kFnvSeed;
  h = core::fnv_word(h, static_cast<std::uint32_t>(state[0]));
  h = core::fnv_word(h, static_cast<std::uint32_t>(state[1]));
  h = core::fnv_word(h, static_cast<std::uint32_t>(*n_pend));
  for (int i = 0; i < ntok; ++i) h = core::fnv_word(h, static_cast<std::uint32_t>(tok[i]));
  const int nrow = row_tok != nullptr ? core::active_rows(active, nrow_max) : 0;
  for (int i = 0; i < nrow; ++i) h = core::fnv_word(h, static_cast<std::uint32_t>(row_tok[i]));
  out[0] = __uint_as_float(static_cast<unsigned>(h));
  out[1] = __uint_as_float(static_cast<unsigned>(h >> 32));
}

__global__ void digest_check(const float* __restrict__ digests, int world, int* __restrict__ check) {
  glm53_pdl::wait();
  int differs = 0;
  for (int w = 1; w < world; ++w)
    differs |= (__float_as_uint(digests[2 * w]) != __float_as_uint(digests[0])) |
               (__float_as_uint(digests[2 * w + 1]) != __float_as_uint(digests[1]));
  check[0] += 1;
  check[1] += differs;
}

// Decode #2: M7b candidate-exchange helpers.
__global__ void m7b_prep_row4(const float4* __restrict__ logits, const float* __restrict__ cands, int world, int rows,
                              int row, int vr4, const int* __restrict__ active, float* __restrict__ dst) {
  glm53_pdl::wait();
  if (row >= core::active_rows(active, rows)) return;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid < world) {
    const float* c = cands + 4 * (static_cast<long long>(tid) * rows + row);
    dst[2 * tid] = c[0];
    dst[2 * tid + 1] = static_cast<float>(__float_as_int(c[1]));
  }
  if (tid < vr4) {
    reinterpret_cast<float4*>(dst + 64)[tid] = logits[static_cast<long long>(row) * vr4 + tid];
  }
}

__global__ void m7b_prep_row1(const float* __restrict__ logits, const float* __restrict__ cands, int world, int rows,
                              int row, int vr, const int* __restrict__ active, float* __restrict__ dst) {
  glm53_pdl::wait();
  if (row >= core::active_rows(active, rows)) return;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid < world) {
    const float* c = cands + 4 * (static_cast<long long>(tid) * rows + row);
    dst[2 * tid] = c[0];
    dst[2 * tid + 1] = static_cast<float>(__float_as_int(c[1]));
  }
  if (tid < vr) {
    dst[64 + tid] = logits[static_cast<long long>(row) * vr + tid];
  }
}

__global__ void m7b_transpose_blocks(const std::uint64_t* __restrict__ src, int world, int rows, int block_u64s,
                                     std::uint64_t* __restrict__ dst) {
  glm53_pdl::wait();
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int w = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.z);
  if (i >= block_u64s || w >= world || r >= rows) return;
  const long long src_idx = (static_cast<long long>(w) * rows + r) * block_u64s + i;
  const long long dst_idx = (static_cast<long long>(r) * world + w) * block_u64s + i;
  dst[dst_idx] = src[src_idx];
}

__global__ void m7b_extract(const Decision* __restrict__ dec, int rows, const int* __restrict__ active,
                            long long* __restrict__ row_tok, int* __restrict__ dev_status) {
  glm53_pdl::wait();
  const int lim = core::active_rows(active, rows);
  dev_status[0] = lim;
  for (int r = 0; r < rows; ++r) {
    row_tok[r] = static_cast<long long>(dec[r].token);
    dev_status[1 + r] = r < lim ? static_cast<int>(dec[r].path) : 0;
  }
}

__global__ void m7b_copy_token(const Decision* __restrict__ dec, long long* __restrict__ tok_out) {
  glm53_pdl::wait();
  *tok_out = static_cast<long long>(dec->token);
}

}  // namespace

extern "C" {
cudaError_t mirage_glm53_sample_prep_rows(const int* state, const int* active, int rows, const void* tmpl,
                                          void* params, int* cnt, cudaStream_t s) {
  if (rows < 1 || rows > 16 || core::chunks(rows) > core::kMaxChunks) return cudaErrorInvalidValue;
  glm53_pdl::launch(prep_rows, 1, 32, 0, s, state, active, rows, static_cast<const Params*>(tmpl),
                    static_cast<Params*>(params), cnt);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_sample_assemble(const float* g, int world, int crows, int vr, int first_row, const int* cnt,
                                         float* full, cudaStream_t s) {
  if (world < 1 || crows < 1 || crows > core::kChunkRows || vr < 1) return cudaErrorInvalidValue;
  const bool v4 = vr % 4 == 0 && (reinterpret_cast<std::uintptr_t>(g) | reinterpret_cast<std::uintptr_t>(full)) % 16 == 0;
  if (v4) {
    const int vr4 = vr / 4;
    glm53_pdl::launch(assemble4, dim3((vr4 + 255) / 256, world, crows), 256, 0, s, reinterpret_cast<const float4*>(g),
                      crows, vr4, first_row, cnt, world, reinterpret_cast<float4*>(full));
  } else {
    glm53_pdl::launch(assemble1, dim3((vr + 255) / 256, world, crows), 256, 0, s, g, crows, vr, first_row, cnt, world,
                      full);
  }
  return cudaGetLastError();
}
cudaError_t mirage_glm53_advance_verify_sampled(const long long* row_tok, const float* cands, int world, int rows,
                                                int* state, int* out_tok, float* out_lp, int* tok, int* n_pend,
                                                int* stats, const int* active, float* dlog, cudaStream_t s) {
  if (rows < 2 || rows > 16) return cudaErrorInvalidValue;
  glm53_pdl::launch(advance_verify_sampled, 1, 1, 0, s, row_tok, cands, world, rows, state, out_tok, out_lp, tok, n_pend,
                    stats, active, dlog);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_sample_stage_row(const float* logits, int vr, const int* row, const int* state,
                                          const void* tmpl, float* stage, void* params, cudaStream_t s) {
  if (vr < 1) return cudaErrorInvalidValue;
  glm53_pdl::launch(stage_row, (vr + 255) / 256, 256, 0, s, logits, vr, row, state, static_cast<const Params*>(tmpl),
                    stage, static_cast<Params*>(params));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_sample_finish(const long long* tok64, int* state, int* out_tok, int set_next, cudaStream_t s) {
  glm53_pdl::launch(finish, 1, 1, 0, s, tok64, state, out_tok, set_next);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_sample_digest(const int* state, const int* n_pend, const int* tok, int ntok,
                                       const long long* row_tok, int nrow_max, const int* active, float* out,
                                       cudaStream_t s) {
  glm53_pdl::launch(digest, 1, 1, 0, s, state, n_pend, tok, ntok, row_tok, nrow_max, active, out);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_sample_digest_check(const float* digests, int world, int* check, cudaStream_t s) {
  glm53_pdl::launch(digest_check, 1, 1, 0, s, digests, world, check);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_m7b_prep_row(const float* logits, const float* cands, int world, int rows, int row, int vr,
                                      const int* active, float* m7b_logits, cudaStream_t s) {
  if (world < 2 || rows < 1 || rows > 16 || row < 0 || row >= rows || vr < 1) return cudaErrorInvalidValue;
  const bool v4 = vr % 4 == 0 &&
                  (reinterpret_cast<std::uintptr_t>(logits) | reinterpret_cast<std::uintptr_t>(m7b_logits)) % 16 == 0;
  if (v4) {
    const int vr4 = vr / 4;
    const int n = vr4 > world ? vr4 : world;
    glm53_pdl::launch(m7b_prep_row4, (n + 255) / 256, 256, 0, s, reinterpret_cast<const float4*>(logits), cands, world,
                      rows, row, vr4, active, m7b_logits);
  } else {
    const int n = vr > world ? vr : world;
    glm53_pdl::launch(m7b_prep_row1, (n + 255) / 256, 256, 0, s, logits, cands, world, rows, row, vr, active,
                      m7b_logits);
  }
  return cudaGetLastError();
}
cudaError_t mirage_glm53_m7b_transpose_blocks(const void* recv_wr, int world, int rows, int block_u64s, void* recv_rw,
                                              cudaStream_t s) {
  if (world < 2 || rows < 1 || rows > 16 || block_u64s < 1) return cudaErrorInvalidValue;
  glm53_pdl::launch(m7b_transpose_blocks, dim3((block_u64s + 255) / 256, world, rows), 256, 0, s,
                    static_cast<const std::uint64_t*>(recv_wr), world, rows, block_u64s,
                    static_cast<std::uint64_t*>(recv_rw));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_m7b_extract(const void* decisions, int rows, const int* active, long long* row_tok,
                                     int* dev_status, cudaStream_t s) {
  if (rows < 1 || rows > 16) return cudaErrorInvalidValue;
  glm53_pdl::launch(m7b_extract, 1, 1, 0, s, static_cast<const Decision*>(decisions), rows, active, row_tok,
                    dev_status);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_m7b_copy_token(const void* decision, long long* tok_out, cudaStream_t s) {
  glm53_pdl::launch(m7b_copy_token, 1, 1, 0, s, static_cast<const Decision*>(decision), tok_out);
  return cudaGetLastError();
}
}
