// Memory M1 (docs/plans/glm-memory.md section 2.2; entry_ring.h): step.cu's indexer_entry / pool_key_step on a slot's
// ring of indexer entries instead of the [T][257] table. Each kernel is step.cu's (indexer_entry :69-77, pool_key_step
// :82-106) verbatim except for the row address (position q -> ring row q & mask) and the position tag (written with
// the row; checked, integer-only, before the pool key's FP chain): the same loads of the same values and the same FP
// operations in the same order, so every pool key is the table's, bit for bit. Launched with step.cu's grids and PDL
// (glm53_pdl::launch), so a captured graph has the same nodes. New functions only: step.cu is unchanged.
#include "mirage/backends/glm53_flash/entry_ring.h"
#include "mirage/backends/glm53_flash/pdl.cuh"

#include <cuda_bf16.h>

namespace {

// step.cu indexer_entry, the row at ring row q & mask; tags[q & mask] = q (written by the row's thread 0 with the
// valid flag).
__global__ void indexer_entry_ring(const __nv_bfloat16* __restrict__ key, const __nv_bfloat16* __restrict__ gate,
                                   const int* __restrict__ state, __nv_bfloat16* __restrict__ ring,
                                   int* __restrict__ tags, int mask) {
  glm53_pdl::wait();
  const int i = threadIdx.x, r = blockIdx.x;  // 128 threads per row
  const int q = state[1] + r;
  __nv_bfloat16* row = ring + static_cast<long long>(q & mask) * 257;
  row[i] = key[r * 128 + i];
  row[128 + i] = gate[r * 128 + i];
  if (i == 0) {
    row[256] = __float2bfloat16_rn(1.0f);
    tags[q & mask] = q;
  }
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// step.cu pool_key_step (one warp per row), the pool's 4 rows at ring rows (4 p & mask) + j: mask + 1 is a multiple
// of 4, so they are contiguous. Lanes 0 .. 3 first compare the rows' tags with their positions 4 p + j; the first
// mismatch of the slot sets err = {1, layer, 4 p + j, tag} (err[0] by atomicCAS: only its winner writes the rest).
__global__ void pool_key_ring(const __nv_bfloat16* __restrict__ ring, const __nv_bfloat16* __restrict__ ape,
                              const int* __restrict__ state, __nv_bfloat16* __restrict__ out,
                              const int* __restrict__ tags, int mask, int* __restrict__ err, int layer) {
  glm53_pdl::wait();
  const int tokens = state[1] + 1 + static_cast<int>(blockIdx.x);  // row blockIdx.x
  if (tokens % 4 != 0) return;
  const int p = tokens / 4 - 1;
  const int lane = threadIdx.x;
  const long long base = static_cast<long long>((4 * p) & mask);
  if (lane < 4) {
    const int want = 4 * p + lane, got = tags[base + lane];
    if (got != want && atomicCAS(err, 0, 1) == 0) {
      err[1] = layer;
      err[2] = want;
      err[3] = got;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = lane + 32 * i;
    float logit[4], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      logit[j] = __bfloat162float(ring[(base + j) * 257 + 128 + c]) + __bfloat162float(ape[j * 128 + c]);
      mx = fmaxf(mx, logit[j]);
    }
    float e[4], s = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) { e[j] = expf(logit[j] - mx); s += e[j]; }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc += bf16r(bf16r(e[j] / s) * __bfloat162float(ring[(base + j) * 257 + c]));
    out[static_cast<long long>(p) * 128 + c] = __float2bfloat16_rn(acc);
  }
}

}  // namespace

extern "C" {
cudaError_t mirage_glm53_indexer_entry_ring_rows(const void* key, const void* gate, int rows, const int* state,
                                                 void* ring, int* tags, int ring_rows, cudaStream_t s) {
  if (!glm53_entry_ring::launch_ok(rows, ring_rows)) return cudaErrorInvalidValue;
  glm53_pdl::launch(indexer_entry_ring, rows, 128, 0, s, static_cast<const __nv_bfloat16*>(key),
                    static_cast<const __nv_bfloat16*>(gate), state, static_cast<__nv_bfloat16*>(ring), tags,
                    ring_rows - 1);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_pool_key_ring_rows(const void* ring, const void* ape, int rows, const int* state,
                                            void* pool_keys, const int* tags, int ring_rows, int* err, int layer,
                                            cudaStream_t s) {
  if (!glm53_entry_ring::launch_ok(rows, ring_rows)) return cudaErrorInvalidValue;
  glm53_pdl::launch(pool_key_ring, rows, 32, 0, s, static_cast<const __nv_bfloat16*>(ring),
                    static_cast<const __nv_bfloat16*>(ape), state, static_cast<__nv_bfloat16*>(pool_keys), tags,
                    ring_rows - 1, err, layer);
  return cudaGetLastError();
}
}
