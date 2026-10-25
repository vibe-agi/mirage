// DeepSeek-V4.1 long-context decode helpers: Indexer top-512 lists (dense and
// candidate-compact), attention index lists, the per-rank session state layout
// and the RoPE tables. C ABI and definitions:
// include/mirage/backends/deepseek_v41_ffn/long_context_v41.h.
#include "mirage/backends/deepseek_v41_ffn/long_context_v41.h"
#include "pdl_launch_v41.hpp"
#include "pdl_v41.cuh"

#include "mirage/backends/deepseek_v41_ffn/candidates_v41.h"
#include "mirage/backends/deepseek_v41_ffn/sparse_attention_v41.h"

#include "topk_v41.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

using namespace mirage_v41_lc;

constexpr int kLayers = 40;
constexpr std::uint64_t kRingBytes = static_cast<std::uint64_t>(kWindow) * 512 * 2;  // 131072
constexpr std::uint64_t kTailBytes = 2 * 512 * 4;                                    // 4096
constexpr int kKvSources[4] = {2, 8, 14, 20};

// Scratch is sized for the multi-CTA schedule (>= the one-CTA layout).
int select_ctas(int queries, long long max_elements, int few = kFewQueries) {
  if (queries > few) return 1;
  const long long ctas = (max_elements + 4095) / 4096;
  return ctas < 1 ? 1 : (ctas > kMaxSelectCtas ? kMaxSelectCtas : static_cast<int>(ctas));
}
SelectLayout topk_layout(int queries, long long max_elements, int few = kFewQueries) {
  return select_layout(kIndexTopK, select_ctas(queries, max_elements, few), 0, false);
}
constexpr long long kCompactElements = static_cast<long long>(kTopBlocks) * kBlockSize;

__global__ void attention_list_kernel(const int* __restrict__ topk, int topk_stride,
                                      const int* __restrict__ counts,
                                      const std::uint64_t* __restrict__ cursor,
                                      long long position, long long window_row_offset,
                                      long long compressed_row_offset, int* __restrict__ list,
                                      int list_stride, int* __restrict__ lengths, int pad_to) {
  MIRAGE_V41_PDL_ENTRY();
  const int s = static_cast<int>(blockIdx.y);
  const long long p = query_position(cursor, position, s);
  const int base = p == 0 ? 1 : kWindow;
  const int count = topk ? counts[s] : 0;
  const int length = base + count;
  const int limit = length > pad_to ? length : pad_to;
  int* row = list + static_cast<std::size_t>(s) * list_stride;
  const int* positions = topk ? topk + static_cast<std::size_t>(s) * topk_stride : nullptr;
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < limit;
       i += static_cast<int>(gridDim.x * blockDim.x)) {
    int value = -1;
    if (i < base) {
      const int slot = window_entry(p, i);
      if (slot >= 0) value = static_cast<int>(window_row_offset + slot);
    } else if (i < length) {
      value = static_cast<int>(compressed_row_offset + positions[i - base]);
    }
    row[i] = value;
  }
  if (lengths && blockIdx.x == 0 && threadIdx.x == 0) lengths[s] = length;
}

__global__ void fill_float_kernel(float* __restrict__ target, int count, float value) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) target[i] = value;
}

// RoPE table rows [first, first + positions): torch's operation sequence on the
// device (see the header); low/high/inv_range are the host-side YaRN ramp
// constants (Python floats, as in precompute_freqs_cis).
__global__ void rope_table_kernel(float* __restrict__ table, long long first, long long positions,
                                  float base, int yarn, float low, float inv_range,
                                  float factor_inverse) {
  __shared__ float freqs[32];
  if (threadIdx.x < 32) {
    const int i = static_cast<int>(threadIdx.x);
    // arange(0, 64, 2) / 64 (exact), base ** x, then reciprocal (IEEE division).
    const float exponent = f_mul(static_cast<float>(2 * i), 0.015625F);
    float f = __fdiv_rn(1.0F, powf(base, exponent));
    if (yarn) {
      // ramp = ((arange(32) - low) / (high - low)).clamp(0, 1); division by a
      // CPU scalar is torch's multiplication by the host reciprocal.
      float ramp = f_mul(f_add(static_cast<float>(i), -low), inv_range);
      ramp = fminf(fmaxf(ramp, 0.0F), 1.0F);
      const float smooth = f_add(1.0F, -ramp);
      const float keep = f_add(1.0F, -smooth);
      f = f_add(f_mul(f_mul(f, factor_inverse), keep), f_mul(f, smooth));
    }
    freqs[i] = f;
  }
  __syncthreads();
  const long long total = positions * 32;
  for (long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += static_cast<long long>(gridDim.x) * blockDim.x) {
    const long long p = first + e / 32;
    const float angle = f_mul(static_cast<float>(p), freqs[e % 32]);
    // torch.polar(ones, angle): (1 * cos(angle), 1 * sin(angle)).
    const float c = cosf(angle), s = sinf(angle);
    table[2 * e] = f_mul(1.0F, c);
    table[2 * e + 1] = f_mul(1.0F, s);
  }
}

double yarn_corrected_dim(double rotations, double dim, double original, double base) {
  // Python: dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))
  return dim * std::log(original / (rotations * 2 * 3.141592653589793)) / (2 * std::log(base));
}

}  // namespace

extern "C" int mirage_v41_layer_kind(int layer, MirageV41LayerKind* kind) {
  if (!kind || layer < 0 || layer >= kLayers) return -1;
  MirageV41LayerKind k{};
  if (layer < 2) {
    k.ratio = 0;
    k.kv_source = -1;
    k.index_source = -1;
  } else if (layer < 20) {
    k.ratio = 2;
    k.kv_source = 2 + (layer - 2) / 6 * 6;
    k.index_source = k.kv_source;
  } else {
    k.ratio = 1;
    k.kv_source = 20;
    k.index_source = 20 + (layer - 20) / 4 * 4;
    k.candidate_source = layer == 20;
    k.uses_candidates = layer == k.index_source && layer > 20;
  }
  *kind = k;
  return 0;
}

extern "C" unsigned long long mirage_v41_index_topk_scratch_bytes(int queries, int max_rows) {
  if (queries <= 0 || max_rows < 0) return 0;
  const long long elements = max_rows > kCompactElements ? max_rows : kCompactElements;
  return static_cast<unsigned long long>(topk_layout(queries, elements).total) *
         static_cast<unsigned long long>(queries);
}

extern "C" cudaError_t mirage_v41_index_topk(const void* scores, int score_stride,
                                             const void* blocks, int block_stride,
                                             const void* block_counts, int queries, int rows,
                                             int ratio, const void* cursor, long long position,
                                             void* scratch, unsigned long long scratch_bytes,
                                             void* topk, int topk_stride, void* counts,
                                             cudaStream_t stream) {
  if (queries < 0 || rows < 0 || (ratio != 1 && ratio != 2) || position < 0 || queries > 65535)
    return cudaErrorInvalidValue;
  if (queries == 0) return cudaSuccess;
  const int few = few_query_limit();
  if (few < 0) return cudaErrorInvalidValue;
  const bool compact = blocks != nullptr;
  const long long elements = compact ? kCompactElements : rows;
  if (!topk || !counts || !scratch || topk_stride < kIndexTopK || (rows > 0 && !scores) ||
      (compact && (!block_counts || block_stride < 1)) ||
      (queries > 1 && score_stride < (compact ? block_stride * kBlockSize : rows)) ||
      reinterpret_cast<std::uintptr_t>(scratch) % 256 != 0)
    return cudaErrorInvalidValue;
  SelectArgs a{};
  a.scores = static_cast<const unsigned short*>(scores);
  a.score_stride = score_stride;
  a.blocks = static_cast<const int*>(blocks);
  a.block_stride = block_stride;
  a.block_counts = static_cast<const int*>(block_counts);
  a.rows = rows;
  a.ratio = ratio;
  a.cursor = static_cast<const std::uint64_t*>(cursor);
  a.position = position;
  a.scratch = static_cast<unsigned char*>(scratch);
  a.layout = topk_layout(queries, elements, few);
  a.query_scratch = a.layout.total;
  a.kmax = kIndexTopK;
  if (scratch_bytes < static_cast<unsigned long long>(a.layout.total) * queries)
    return cudaErrorInvalidValue;
  const int ctas = select_ctas(queries, elements, few);
  return compact ? launch_select<SelectMode::kCompact>(a, queries, elements, ctas,
                                                       static_cast<int*>(topk), topk_stride,
                                                       static_cast<int*>(counts), stream)
                 : launch_select<SelectMode::kDense>(a, queries, elements, ctas,
                                                     static_cast<int*>(topk), topk_stride,
                                                     static_cast<int*>(counts), stream);
}

extern "C" cudaError_t mirage_v41_attention_list(const void* topk, int topk_stride,
                                                 const void* counts, int queries,
                                                 const void* cursor, long long position,
                                                 long long window_row_offset,
                                                 long long compressed_row_offset, void* list,
                                                 int list_stride, void* lengths, int pad_to,
                                                 cudaStream_t stream) {
  constexpr long long kIntMax = 2147483647LL;
  if (queries < 0 || position < 0 || pad_to < 0 || pad_to > list_stride || queries > 65535 ||
      window_row_offset < 0 || window_row_offset + kWindow > kIntMax ||
      compressed_row_offset < 0 || compressed_row_offset + MIRAGE_V41_MAX_POSITIONS > kIntMax)
    return cudaErrorInvalidValue;
  if (queries == 0) return cudaSuccess;
  const int longest = kWindow + (topk ? kIndexTopK : 0);
  if (!list || list_stride < longest || (topk && (!counts || topk_stride < 1)))
    return cudaErrorInvalidValue;
  const int limit = longest > pad_to ? longest : pad_to;
  // Programmatic dependent launch (the kernel waits at entry, pdl_v41.cuh).
  const cudaError_t launched = mirage_v41_pdl_launch(
      attention_list_kernel,
      dim3(static_cast<unsigned>((limit + 255) / 256), static_cast<unsigned>(queries)), dim3(256),
      0, stream, static_cast<const int*>(topk), topk_stride, static_cast<const int*>(counts),
      static_cast<const std::uint64_t*>(cursor), position, window_row_offset,
      compressed_row_offset, static_cast<int*>(list), list_stride, static_cast<int*>(lengths),
      pad_to);
  if (launched != cudaSuccess) return launched;
  return cudaGetLastError();
}

extern "C" int mirage_v41_state_layout(uint64_t max_positions, MirageV41StateLayout* layout) {
  if (!layout || max_positions < 128 || max_positions > MIRAGE_V41_MAX_POSITIONS ||
      max_positions % 64 != 0)
    return -1;
  MirageV41StateLayout l{};
  l.max_positions = max_positions;
  std::uint64_t at = 0;
  for (int i = 0; i < kLayers; ++i, at += kRingBytes) l.ring[i] = at;
  for (int i = 0; i < 3; ++i) {
    l.tail_kv[i] = at;
    at += kTailBytes;
    l.tail_score[i] = at;
    at += kTailBytes;
  }
  l.checkpoint_bytes = at;  // rings + tails, 5,267,456 B
  for (int i = 0; i < 4; ++i) {
    l.rows[i] = kKvSources[i] == 20 ? max_positions : max_positions / 2;
    l.kv[i] = at;
    at += l.rows[i] * 1024;
  }
  for (int i = 0; i < 4; ++i) {
    l.index_k[i] = at;
    at += l.rows[i] * 256;
  }
  l.total_bytes = at;
  *layout = l;
  return 0;
}

extern "C" int mirage_v41_decode_workspace(uint64_t max_positions,
                                           MirageV41DecodeWorkspace* workspace) {
  if (!workspace || max_positions < 1 || max_positions > MIRAGE_V41_MAX_POSITIONS) return -1;
  const auto align = [](std::uint64_t x) { return (x + 255) & ~static_cast<std::uint64_t>(255); };
  const int rows = static_cast<int>(max_positions);
  MirageV41DecodeWorkspace w{};
  std::uint64_t at = 0;
  const auto take = [&](std::uint64_t bytes) {
    const std::uint64_t offset = at;
    at += align(bytes);
    return offset;
  };
  w.scores = take(max_positions * 2);
  w.compact = take(static_cast<std::uint64_t>(kTopBlocks) * kBlockSize * 2);
  w.blocks = take((kTopBlocks + 1) * 4);
  w.topk = take((kIndexTopK + 1) * 4);
  w.list = take((MIRAGE_V41_ATTENTION_LIST_MAX + 1) * 4);
  w.topk_scratch = take(mirage_v41_index_topk_scratch_bytes(1, rows));
  w.candidate_scratch = take(mirage_v41_candidate_scratch_bytes(1, rows));
  w.attention_scratch = take(mirage_v41_sparse_attention_scratch_bytes(1, MIRAGE_V41_ATTENTION_LIST_MAX));
  w.total = at;
  *workspace = w;
  return 0;
}

extern "C" long long mirage_v41_state_row_offset(const MirageV41StateLayout* layout, int layer) {
  MirageV41LayerKind kind{};
  if (!layout || mirage_v41_layer_kind(layer, &kind) != 0 || kind.kv_source < 0) return -1;
  int source = 0;
  while (kKvSources[source] != kind.kv_source) ++source;
  return static_cast<long long>((layout->kv[source] - layout->ring[layer]) / 1024);
}

extern "C" cudaError_t mirage_v41_state_reset(void* state, const MirageV41StateLayout* layout,
                                              cudaStream_t stream) {
  if (!state || !layout) return cudaErrorInvalidValue;
  auto* base = static_cast<unsigned char*>(state);
  cudaError_t status = cudaMemsetAsync(base, 0, layout->checkpoint_bytes, stream);
  for (int i = 0; status == cudaSuccess && i < 3; ++i) {
    fill_float_kernel<<<4, 256, 0, stream>>>(
        reinterpret_cast<float*>(base + layout->tail_score[i]), 1024, -INFINITY);
    status = cudaGetLastError();
  }
  return status;
}

extern "C" cudaError_t mirage_v41_state_checkpoint(const void* state, void* checkpoint,
                                                   const MirageV41StateLayout* layout,
                                                   cudaStream_t stream) {
  if (!state || !checkpoint || !layout) return cudaErrorInvalidValue;
  return cudaMemcpyAsync(checkpoint, state, layout->checkpoint_bytes, cudaMemcpyDefault, stream);
}

extern "C" cudaError_t mirage_v41_state_restore(void* state, const void* checkpoint,
                                                const MirageV41StateLayout* layout,
                                                cudaStream_t stream) {
  if (!state || !checkpoint || !layout) return cudaErrorInvalidValue;
  return cudaMemcpyAsync(state, checkpoint, layout->checkpoint_bytes, cudaMemcpyDefault, stream);
}

extern "C" cudaError_t mirage_v41_rope_table(void* table, long long first, long long positions,
                                             int kind, cudaStream_t stream) {
  if (first < 0 || positions < 0 || first + positions > (1LL << 24) || (kind != 0 && kind != 1))
    return cudaErrorInvalidValue;
  if (positions == 0) return cudaSuccess;
  if (!table) return cudaErrorInvalidValue;
  float low = 0.0F, inv_range = 0.0F;
  if (kind == 0) {
    // precompute_freqs_cis(64, ..., original_seq_len=65536, base=160000,
    // factor=16, beta_fast=32, beta_slow=1).
    const double lo = std::floor(yarn_corrected_dim(32, 64, 65536, 160000));
    const double hi = std::ceil(yarn_corrected_dim(1, 64, 65536, 160000));
    const long long low_i = lo > 0 ? static_cast<long long>(lo) : 0;
    const long long high_i = hi < 63 ? static_cast<long long>(hi) : 63;
    const double range = static_cast<double>(high_i - low_i) > 1e-3
                             ? static_cast<double>(high_i - low_i) : 1e-3;
    low = static_cast<float>(low_i);
    inv_range = 1.0F / static_cast<float>(range);  // host float reciprocal, as torch
  }
  const long long total = positions * 32;
  long long blocks = (total + 255) / 256;
  if (blocks > 4096) blocks = 4096;
  rope_table_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
      static_cast<float*>(table), first, positions, kind == 0 ? 160000.0F : 10000.0F,
      kind == 0 ? 1 : 0, low, inv_range, 0.0625F);
  return cudaGetLastError();
}
