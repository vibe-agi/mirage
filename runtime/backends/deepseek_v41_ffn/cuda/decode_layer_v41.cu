// One TP rank's (world 2 or 4) decode step of one DeepSeek-V4.1 attention layer over the
// rank-local Plan's session state; C ABI and semantics:
// include/mirage/backends/deepseek_v41_ffn/decode_layer_v41.h. Composes the
// gated entry points (scores, candidates, top-k, lists, twin) and adds only
// the c <= 512 prefix list and the host-known count of reuse layers.
#include "mirage/backends/deepseek_v41_ffn/decode_layer_v41.h"
#include "pdl_launch_v41.hpp"
#include "pdl_v41.cuh"

#include "mirage/backends/deepseek_v41_ffn/candidates_v41.h"
#include "mirage/backends/deepseek_v41_ffn/indexer_score_v41.h"
#include "mirage/backends/deepseek_v41_ffn/long_context_v41.h"
#include "mirage/backends/deepseek_v41_ffn/sparse_attention_v41.h"

#include <cstdint>

namespace {

constexpr int kTopK = 512;
constexpr int kTopBlocks = 2048;
constexpr int kBlockSize = 8;
constexpr int kWindow = 128;

// topk[0 .. c) = 0 .. c - 1 (when topk is given) and *count = k.
__global__ void topk_prefix_kernel(int* __restrict__ topk, int c, int* __restrict__ count, int k) {
  MIRAGE_V41_PDL_ENTRY();
  const int i = static_cast<int>(threadIdx.x);
  if (topk)
    for (int e = i; e < c; e += static_cast<int>(blockDim.x)) topk[e] = e;
  if (i == 0) *count = k;
}

struct Step {
  MirageV41LayerKind kind{};
  int rows = 0;       // compressed rows of the kv source (N / ratio)
  int c = 0;          // visible compressed rows
  int k = 0;          // min(512, c)
  int split = 0;      // window rows of the list: 1 at p = 0, else 128
  int index_heads = 0;      // 32 / world
  int attention_heads = 0;  // 64 / world
  bool index = false; // this layer selects (an index source)
  bool select = false;  // an index source with c > 512: scores + all-reduce + top-k
  MirageV41DecodeWorkspace ws{};
  unsigned char* base = nullptr;
};

cudaError_t plan(const MirageV41DecodeLayer* l, Step* s) {
  if (!l || !s || (l->world != 2 && l->world != 4) || l->position < 0 || l->max_positions < 1 ||
      l->max_positions > MIRAGE_V41_MAX_POSITIONS || l->position >= l->max_positions ||
      mirage_v41_layer_kind(l->layer, &s->kind) != 0 ||
      mirage_v41_decode_workspace(static_cast<std::uint64_t>(l->max_positions), &s->ws) != 0 ||
      !l->workspace || l->workspace_bytes < s->ws.total ||
      reinterpret_cast<std::uintptr_t>(l->workspace) % 256 != 0 || !l->window_kv || !l->q ||
      !l->sink || !l->out)
    return cudaErrorInvalidValue;
  const MirageV41LayerKind& kind = s->kind;
  s->base = static_cast<unsigned char*>(l->workspace);
  s->index_heads = 32 / l->world;
  s->attention_heads = 64 / l->world;
  s->split = l->position == 0 ? 1 : kWindow;
  if (kind.ratio == 0) return cudaSuccess;
  s->rows = static_cast<int>(l->max_positions / kind.ratio);
  const long long visible = (l->position + 1) / kind.ratio;
  s->c = static_cast<int>(visible < s->rows ? visible : s->rows);
  s->k = s->c < kTopK ? s->c : kTopK;
  s->index = kind.index_source == l->layer;
  s->select = s->index && s->c > kTopK;
  if ((s->c > 0 && (!l->compressed_kv || !l->topk)) ||
      (s->select && (!l->index_k || !l->index_q || !l->index_weights)) ||
      (s->select && (kind.candidate_source || kind.uses_candidates) && !l->candidates))
    return cudaErrorInvalidValue;
  return cudaSuccess;
}

int* ws_int(const Step& s, std::uint64_t offset) {
  return reinterpret_cast<int*>(s.base + offset);
}
void* ws_ptr(const Step& s, std::uint64_t offset) { return s.base + offset; }

int max_candidate_blocks(int c) {
  const int blocks = (c + kBlockSize - 1) / kBlockSize;
  return blocks < kTopBlocks ? blocks : kTopBlocks;
}

}  // namespace

extern "C" unsigned long long mirage_v41_decode_layer_workspace_bytes(long long max_positions) {
  MirageV41DecodeWorkspace ws{};
  if (max_positions < 1 || max_positions > MIRAGE_V41_MAX_POSITIONS ||
      mirage_v41_decode_workspace(static_cast<std::uint64_t>(max_positions), &ws) != 0)
    return 0;
  return ws.total;
}

extern "C" cudaError_t mirage_v41_decode_layer_scores(const MirageV41DecodeLayer* layer,
                                                      void** buffer, long long* count,
                                                      cudaStream_t stream) {
  if (!buffer || !count) return cudaErrorInvalidValue;
  *buffer = nullptr;
  *count = 0;
  Step s;
  const cudaError_t status = plan(layer, &s);
  if (status != cudaSuccess || !s.select) return status;
  const MirageV41DecodeLayer& l = *layer;
  if (s.kind.uses_candidates) {
    // Layers 24/28/32/36: the candidate positions of layer 20's blocks (same step).
    const int* blocks = static_cast<const int*>(l.candidates);
    const int max_blocks = max_candidate_blocks(s.c);
    void* out = ws_ptr(s, s.ws.compact);
    const cudaError_t launched = mirage_v41_indexer_partial_scores_candidates_heads(
        s.index_heads, l.index_q, l.index_weights, 1, l.index_k, s.rows, s.kind.ratio, nullptr, l.position,
        blocks, kTopBlocks, blocks + kTopBlocks, max_blocks, out, kBlockSize * max_blocks, stream);
    if (launched != cudaSuccess) return launched;
    *buffer = out;
    *count = static_cast<long long>(kBlockSize) * max_blocks;
    return cudaSuccess;
  }
  void* out = ws_ptr(s, s.ws.scores);
  const cudaError_t launched = mirage_v41_indexer_partial_scores_heads(
      s.index_heads, l.index_q, l.index_weights, 1, l.index_k, s.rows, s.kind.ratio, nullptr, l.position, 0, s.c,
      out, s.c, stream);
  if (launched != cudaSuccess) return launched;
  *buffer = out;
  *count = s.c;
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_decode_layer_attend(const MirageV41DecodeLayer* layer,
                                                      cudaStream_t stream) {
  Step s;
  cudaError_t status = plan(layer, &s);
  if (status != cudaSuccess) return status;
  const MirageV41DecodeLayer& l = *layer;
  int* count = ws_int(s, s.ws.topk);  // the list's top-k count
  int* list = ws_int(s, s.ws.list);
  int* length = list + MIRAGE_V41_ATTENTION_LIST_MAX;
  const bool compressed = s.kind.ratio != 0 && s.c > 0;
  if (s.select) {
    int* topk = static_cast<int*>(l.topk);
    if (s.kind.uses_candidates) {
      const int* blocks = static_cast<const int*>(l.candidates);
      status = mirage_v41_index_topk(ws_ptr(s, s.ws.compact), kBlockSize * max_candidate_blocks(s.c),
                                     blocks, kTopBlocks, blocks + kTopBlocks, 1, s.rows,
                                     s.kind.ratio, nullptr, l.position,
                                     ws_ptr(s, s.ws.topk_scratch),
                                     s.ws.candidate_scratch - s.ws.topk_scratch, topk, kTopK, count,
                                     stream);
    } else {
      const void* scores = ws_ptr(s, s.ws.scores);
      if (s.kind.candidate_source) {
        int* blocks = static_cast<int*>(l.candidates);
        status = mirage_v41_candidate_blocks(
            scores, s.c, 1, s.rows, s.kind.ratio, nullptr, l.position,
            ws_ptr(s, s.ws.candidate_scratch), s.ws.attention_scratch - s.ws.candidate_scratch,
            blocks, kTopBlocks, blocks + kTopBlocks, stream);
      }
      if (status == cudaSuccess)
        status = mirage_v41_index_topk(scores, s.c, nullptr, 0, nullptr, 1, s.rows, s.kind.ratio,
                                       nullptr, l.position, ws_ptr(s, s.ws.topk_scratch),
                                       s.ws.candidate_scratch - s.ws.topk_scratch, topk, kTopK,
                                       count, stream);
    }
  } else if (compressed) {
    // Every position (an index source with c <= 512: also its top-k state), or
    // a reuse layer: its source's top-k of this step, k = min(512, c) entries.
    // Programmatic dependent launch (the kernel waits at entry, pdl_v41.cuh).
    status = mirage_v41_pdl_launch(topk_prefix_kernel, dim3(1), dim3(kTopK), 0, stream,
                                   s.index ? static_cast<int*>(l.topk) : nullptr, s.c, count,
                                   s.k);
    if (status == cudaSuccess) status = cudaGetLastError();
  }
  if (status == cudaSuccess)
    status = mirage_v41_attention_list(compressed ? l.topk : nullptr, kTopK, count, 1, nullptr,
                                       l.position, 0, s.split, list, MIRAGE_V41_ATTENTION_LIST_MAX,
                                       length, 0, stream);
  if (status != cudaSuccess) return status;
  const int topk_length = s.split + (compressed ? s.k : 0);
  return mirage_v41_sparse_attention_split_heads(
      s.attention_heads, l.sink, l.window_kv, s.split, compressed ? l.compressed_kv : nullptr,
      compressed ? s.c : 0, l.out, l.q, list, topk_length, 1, ws_ptr(s, s.ws.attention_scratch),
      s.ws.total - s.ws.attention_scratch, stream);
}
