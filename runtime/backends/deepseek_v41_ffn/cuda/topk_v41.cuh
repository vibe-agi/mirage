#pragma once
// Exact torch.topk selection sets for the DeepSeek-V4.1 Indexer (included by
// candidates_v41.cu and long_context_v41.cu).
//
// Official uses: index_score.topk(k, sorted=False).indices.sort() (k = 512 over
// the compressed positions) and scores.topk(min(2048, blocks)) over block
// maxima (then only the kept set matters). torch 2.13 CUDA selects with
// gatherTopK / mbtopk: the k-th largest TopKTypeConfig<bf16> key by radix
// select, every element strictly above it, then the elements equal to it in
// ascending index order until k are taken. So the SET is "key descending,
// index ascending" and never depends on c or on how the selection is
// scheduled (probed on GB10: docs/plans/deepseek-v41-long-context.md).
//
// Passes (grid = (ctas, queries); CTA r of a query owns a contiguous chunk of
// its elements, so chunk order is element order):
//   hist_hi  256-bin histogram of key >> 8           (block mode: also stores
//                                                     the block keys)
//   hist_lo  256-bin histogram of the low byte inside the k-th high bin
//   collect  kth, rows above it (any order), and per chunk the first
//            `take` rows equal to it (in order)
//   finalize one CTA per query: the k selected elements as ascending
//            positions (or kept blocks), plus the count.
// Elements (per query at position p, c = min((p + 1) / ratio, rows)):
//   Dense    i < c, key(scores[i])                         -> position i
//   Compact  e < 8 * blocks, position 8 blocks[e / 8] + e % 8 (absent when
//            >= c); positions outside the blocks are implicitly -inf
//   Blocks   b < ceil(c / 8), key = amax of scores[8b .. 8b + 7] (NaN wins),
//            the newest block (c - 1) / 8 pinned at +inf; kept = selected and
//            -inf < value (NaN and -inf blocks are dropped, as in
//            `keep = scatter(top.indices, top.values > -inf)`)
#include "lc_common_v41.cuh"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace mirage_v41_lc {

// L1: calls of up to kFewQueries queries (verify spans) run the multi-CTA passes
// per query like one query does; more queries (prefill tiles) keep one CTA per
// query. The selected set never depends on the CTA count (chunk order is
// element order). MIRAGE_V41_SPAN_SELECT_CTAS=0: one CTA per query whenever
// queries > 1 (the pre-L1 schedule); unset or 1: on; anything else fails the
// selection entries (cudaErrorInvalidValue). Read per call (a gate compares
// both schedules in one process).
constexpr int kFewQueries = 8;
inline int few_query_limit() {
  const char* value = std::getenv("MIRAGE_V41_SPAN_SELECT_CTAS");
  if (value == nullptr || (value[0] == '1' && value[1] == '\0')) return kFewQueries;
  if (value[0] == '0' && value[1] == '\0') return 1;
  return -1;
}

enum class SelectMode { kDense, kCompact, kBlocks };

constexpr int kSelectThreads = 256;
constexpr int kFinalizeThreads = 1024;
constexpr int kMaxSelectCtas = 96;
constexpr unsigned kKeyAbsent = 0;  // below every real key; never selected

// Per-query scratch (bytes), all offsets 256-aligned.
struct SelectLayout {
  std::size_t hist_hi, hist_lo, counters, zeroed;  // zeroed: bytes cleared per call
  std::size_t greater, equal_count, equal, block_keys, total;
};
__host__ __device__ constexpr std::size_t select_align(std::size_t x) {
  return (x + 255) & ~static_cast<std::size_t>(255);
}
__host__ __device__ inline SelectLayout select_layout(int kmax, int ctas, long long max_elements,
                                                      bool block_keys) {
  SelectLayout l{};
  l.hist_hi = 0;
  l.hist_lo = 1024;
  l.counters = 2048;  // [0] rows above kth
  l.zeroed = 2048 + 16;
  l.greater = select_align(l.zeroed);
  l.equal_count = l.greater + select_align(static_cast<std::size_t>(kmax) * 4);
  l.equal = l.equal_count + select_align(static_cast<std::size_t>(ctas) * 4);
  l.block_keys = l.equal + select_align(static_cast<std::size_t>(ctas) * kmax * 4);
  l.total = l.block_keys + (block_keys ? select_align(static_cast<std::size_t>(max_elements) * 2)
                                       : 0);
  return l;
}

struct SelectArgs {
  const unsigned short* scores;
  long long score_stride;       // per query (elements)
  const int* blocks;            // compact: candidate block lists
  int block_stride;
  const int* block_counts;
  int rows, ratio;
  const std::uint64_t* cursor;
  long long position;
  unsigned char* scratch;
  std::size_t query_scratch;    // per-query stride of `scratch`
  SelectLayout layout;
  int kmax;
};

struct QueryView {
  const unsigned short* scores;
  const int* blocks;
  int c;            // visible positions
  long long n;      // elements
  int k;            // selection size
  int last_block;   // blocks mode: pinned block
  long long implicit;  // compact: positions outside the blocks (implicitly -inf)
  bool all;         // every element (dense/blocks) or every position (compact) is selected
};

template <SelectMode Mode>
__device__ __forceinline__ QueryView query_view(const SelectArgs& a, int s) {
  QueryView v{};
  const long long p = query_position(a.cursor, a.position, s);
  v.c = visible_rows(p, a.ratio, a.rows);
  v.scores = a.scores + static_cast<std::size_t>(s) * a.score_stride;
  if constexpr (Mode == SelectMode::kDense) {
    v.n = v.c;
    v.k = v.c < a.kmax ? v.c : a.kmax;
    v.all = v.n <= v.k;
  } else if constexpr (Mode == SelectMode::kCompact) {
    v.blocks = a.blocks + static_cast<std::size_t>(s) * a.block_stride;
    const int nblk = a.block_counts[s];
    v.n = static_cast<long long>(nblk) * kBlockSize;
    v.k = v.c < a.kmax ? v.c : a.kmax;
    long long present = 0;
    if (nblk > 0) {
      const long long tail = static_cast<long long>(v.c) - static_cast<long long>(v.blocks[nblk - 1]) * kBlockSize;
      present = static_cast<long long>(nblk - 1) * kBlockSize +
                (tail < kBlockSize ? (tail > 0 ? tail : 0) : kBlockSize);
    }
    v.implicit = v.c - present;
    // c <= k takes every position [0, c), candidates or not.
    v.all = v.c <= v.k;
  } else {
    v.n = (static_cast<long long>(v.c) + kBlockSize - 1) / kBlockSize;
    v.k = v.n < a.kmax ? static_cast<int>(v.n) : a.kmax;
    v.last_block = v.c > 0 ? (v.c - 1) / kBlockSize : -1;
    v.all = v.n <= v.k;
  }
  return v;
}

template <SelectMode Mode>
__device__ __forceinline__ unsigned element_key(const QueryView& v, long long e) {
  if constexpr (Mode == SelectMode::kDense) {
    return topk_key(v.scores[e]);
  } else if constexpr (Mode == SelectMode::kCompact) {
    const long long pos = static_cast<long long>(v.blocks[e >> 3]) * kBlockSize + (e & 7);
    return pos < v.c ? topk_key(v.scores[e]) : kKeyAbsent;
  } else {
    if (e == v.last_block) return kKeyPosInf;
    unsigned best = kKeyNegInf;  // F.pad(value=-inf) fills a short block
    const long long first = e * kBlockSize;
#pragma unroll
    for (int r = 0; r < kBlockSize; ++r) {
      if (first + r >= v.c) break;
      const unsigned key = topk_key(v.scores[first + r]);
      if (key == kKeyNaN) return kKeyNaN;  // amax propagates NaN
      best = key > best ? key : best;
    }
    return best;
  }
}
template <SelectMode Mode>
__device__ __forceinline__ long long element_position(const QueryView& v, long long e) {
  if constexpr (Mode == SelectMode::kCompact)
    return static_cast<long long>(v.blocks[e >> 3]) * kBlockSize + (e & 7);
  else
    return e;
}

__device__ __forceinline__ unsigned char* query_scratch(const SelectArgs& a, int s) {
  return a.scratch + static_cast<std::size_t>(s) * a.query_scratch;
}
// Chunk of CTA r: [begin, end), a multiple of 8 long.
__device__ __forceinline__ void cta_chunk(long long n, long long* begin, long long* end) {
  const long long ctas = gridDim.x;
  const long long chunk = (((n + ctas - 1) / ctas) + 7) & ~7LL;
  *begin = static_cast<long long>(blockIdx.x) * chunk;
  *end = *begin + chunk < n ? *begin + chunk : n;
}

// bin b with sum(hist[b+1..255]) < target <= sum(hist[b..255]); *above =
// sum(hist[b+1..255]). Every thread of the block calls it (>= 256 threads).
__device__ inline void select_bin(const unsigned* hist, unsigned* scan, unsigned target, int* bin,
                                  unsigned* above) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 256) scan[tid] = hist[255 - tid];
  __syncthreads();
  for (int offset = 1; offset < 256; offset <<= 1) {
    unsigned add = 0;
    if (tid < 256 && tid >= offset) add = scan[tid - offset];
    __syncthreads();
    if (tid < 256) scan[tid] += add;
    __syncthreads();
  }
  if (tid < 256) {
    const unsigned inclusive = scan[tid];
    const unsigned exclusive = tid ? scan[tid - 1] : 0U;
    if (exclusive < target && inclusive >= target) {
      *bin = 255 - tid;
      *above = exclusive;
    }
  }
  __syncthreads();
}

struct Kth {
  unsigned key;
  unsigned above;  // elements (incl. implicit) with key > kth
  int take;        // elements equal to kth that are selected
};
// Resolves the k-th key from the two histograms (all threads call it).
__device__ inline Kth resolve_kth(const unsigned* g_hi, const unsigned* g_lo, int k,
                                  unsigned* s_hist, unsigned* s_scan, int* s_bin,
                                  unsigned* s_above) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 256) s_hist[tid] = g_hi[tid];
  __syncthreads();
  select_bin(s_hist, s_scan, static_cast<unsigned>(k), s_bin, s_above);
  const int hi = *s_bin;
  const unsigned above_hi = *s_above;
  __syncthreads();
  if (tid < 256) s_hist[tid] = g_lo[tid];
  __syncthreads();
  select_bin(s_hist, s_scan, static_cast<unsigned>(k) - above_hi, s_bin, s_above);
  Kth r{};
  r.key = (static_cast<unsigned>(hi) << 8) | static_cast<unsigned>(*s_bin);
  r.above = above_hi + *s_above;
  r.take = k - static_cast<int>(r.above);
  __syncthreads();
  return r;
}

// ------------------------------------------------------------- pass 1
template <SelectMode Mode>
__global__ void __launch_bounds__(kSelectThreads) select_hist_hi_kernel(SelectArgs a) {
  __shared__ unsigned hist[256];
  const int s = static_cast<int>(blockIdx.y);
  const QueryView v = query_view<Mode>(a, s);
  if (v.all) return;  // everything is selected
  const int tid = static_cast<int>(threadIdx.x);
  unsigned char* qs = query_scratch(a, s);
  auto* g_hi = reinterpret_cast<unsigned*>(qs + a.layout.hist_hi);
  auto* keys = reinterpret_cast<unsigned short*>(qs + a.layout.block_keys);
  hist[tid] = 0;
  __syncthreads();
  long long begin, end;
  cta_chunk(v.n, &begin, &end);
  for (long long e = begin + tid; e < end; e += kSelectThreads) {
    const unsigned key = element_key<Mode>(v, e);
    if constexpr (Mode == SelectMode::kBlocks) keys[e] = static_cast<unsigned short>(key);
    atomicAdd(&hist[key >> 8], 1U);
  }
  __syncthreads();
  if (hist[tid]) atomicAdd(&g_hi[tid], hist[tid]);
  if constexpr (Mode == SelectMode::kCompact) {
    // Positions outside the candidate blocks are -inf (key 0x007f); their low
    // byte is added in pass 2 when the k-th key falls into their high bin.
    if (blockIdx.x == 0 && tid == 0 && v.implicit > 0)
      atomicAdd(&g_hi[kKeyNegInf >> 8], static_cast<unsigned>(v.implicit));
  }
}

// ------------------------------------------------------------- pass 2
template <SelectMode Mode>
__global__ void __launch_bounds__(kSelectThreads) select_hist_lo_kernel(SelectArgs a) {
  __shared__ unsigned hist[256], scan[256], low[256];
  __shared__ int bin;
  __shared__ unsigned above;
  const int s = static_cast<int>(blockIdx.y);
  const QueryView v = query_view<Mode>(a, s);
  if (v.all) return;
  const int tid = static_cast<int>(threadIdx.x);
  unsigned char* qs = query_scratch(a, s);
  const auto* g_hi = reinterpret_cast<const unsigned*>(qs + a.layout.hist_hi);
  auto* g_lo = reinterpret_cast<unsigned*>(qs + a.layout.hist_lo);
  const auto* keys = reinterpret_cast<const unsigned short*>(qs + a.layout.block_keys);
  hist[tid] = g_hi[tid];
  low[tid] = 0;
  __syncthreads();
  select_bin(hist, scan, static_cast<unsigned>(v.k), &bin, &above);
  const unsigned high = static_cast<unsigned>(bin);
  long long begin, end;
  cta_chunk(v.n, &begin, &end);
  for (long long e = begin + tid; e < end; e += kSelectThreads) {
    const unsigned key =
        Mode == SelectMode::kBlocks ? static_cast<unsigned>(keys[e]) : element_key<Mode>(v, e);
    if ((key >> 8) == high) atomicAdd(&low[key & 255U], 1U);
  }
  __syncthreads();
  if (low[tid]) atomicAdd(&g_lo[tid], low[tid]);
  if constexpr (Mode == SelectMode::kCompact) {
    if (blockIdx.x == 0 && tid == 0 && v.implicit > 0 && high == (kKeyNegInf >> 8))
      atomicAdd(&g_lo[kKeyNegInf & 255U], static_cast<unsigned>(v.implicit));
  }
}

// ------------------------------------------------------------- pass 3
template <SelectMode Mode>
__global__ void __launch_bounds__(kSelectThreads) select_collect_kernel(SelectArgs a) {
  __shared__ unsigned hist[256], scan[256];
  __shared__ unsigned warp_equal[kSelectThreads / 32];
  __shared__ int bin;
  __shared__ unsigned above;
  __shared__ unsigned running;
  const int s = static_cast<int>(blockIdx.y);
  const QueryView v = query_view<Mode>(a, s);
  if (v.all) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  unsigned char* qs = query_scratch(a, s);
  const Kth kth = resolve_kth(reinterpret_cast<const unsigned*>(qs + a.layout.hist_hi),
                              reinterpret_cast<const unsigned*>(qs + a.layout.hist_lo), v.k,
                              hist, scan, &bin, &above);
  auto* greater_count = reinterpret_cast<unsigned*>(qs + a.layout.counters);
  auto* greater = reinterpret_cast<int*>(qs + a.layout.greater);
  auto* equal = reinterpret_cast<int*>(qs + a.layout.equal) +
                static_cast<std::size_t>(blockIdx.x) * a.kmax;
  const auto* keys = reinterpret_cast<const unsigned short*>(qs + a.layout.block_keys);
  // Compact with kth = -inf: the -inf positions (candidates or not) are
  // resolved by position in the finalize pass.
  const bool collect_equal = !(Mode == SelectMode::kCompact && kth.key == kKeyNegInf);
  if (tid == 0) running = 0;
  __syncthreads();
  long long begin, end;
  cta_chunk(v.n, &begin, &end);
  for (long long base = begin; base < end; base += kSelectThreads) {
    const long long e = base + tid;
    unsigned key = kKeyAbsent;
    if (e < end)
      key = Mode == SelectMode::kBlocks ? static_cast<unsigned>(keys[e])
                                        : element_key<Mode>(v, e);
    if (e < end && key > kth.key) greater[atomicAdd(greater_count, 1U)] = static_cast<int>(e);
    const bool is_equal = collect_equal && e < end && key == kth.key;
    const unsigned mask = __ballot_sync(0xffffffffU, is_equal);
    if (lane == 0) warp_equal[warp] = static_cast<unsigned>(__popc(mask));
    __syncthreads();
    unsigned slot = running + static_cast<unsigned>(__popc(mask & ((1U << lane) - 1U)));
    for (int w = 0; w < warp; ++w) slot += warp_equal[w];
    if (is_equal && slot < static_cast<unsigned>(kth.take)) equal[slot] = static_cast<int>(e);
    __syncthreads();
    if (tid == 0) {
      unsigned total = 0;
      for (int w = 0; w < kSelectThreads / 32; ++w) total += warp_equal[w];
      running += total;
    }
    __syncthreads();
  }
  if (tid == 0)
    reinterpret_cast<unsigned*>(qs + a.layout.equal_count)[blockIdx.x] = running;
}

// ------------------------------------------------------------- pass 4
constexpr int kSingleMax = 16384;  // elements of the fused one-CTA selection

// Ascending bitonic sort of v[0..n) (n <= capacity, padded with INT_MAX).
__device__ inline void sort_ascending(int* v, int n, int capacity) {
  const int tid = static_cast<int>(threadIdx.x);
  int size = 1;
  while (size < n) size <<= 1;
  for (int i = n + tid; i < size && i < capacity; i += blockDim.x) v[i] = 0x7fffffff;
  __syncthreads();
  for (int k = 2; k <= size; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < size; i += blockDim.x) {
        const int partner = i ^ j;
        if (partner > i) {
          const bool up = (i & k) == 0;
          const int x = v[i], y = v[partner];
          if ((x > y) == up) {
            v[i] = y;
            v[partner] = x;
          }
        }
      }
      __syncthreads();
    }
  }
}
// Exclusive scan of one value per thread over the block (blockDim.x <= 1024).
__device__ inline unsigned block_exclusive(unsigned value, unsigned* scan, unsigned* total) {
  const int tid = static_cast<int>(threadIdx.x), n = static_cast<int>(blockDim.x);
  scan[tid] = value;
  __syncthreads();
  for (int offset = 1; offset < n; offset <<= 1) {
    const unsigned add = tid >= offset ? scan[tid - offset] : 0U;
    __syncthreads();
    scan[tid] += add;
    __syncthreads();
  }
  const unsigned inclusive = scan[tid];
  *total = scan[n - 1];
  __syncthreads();
  return inclusive - value;
}
// Keeps, in order, the blocks v[0..n) whose key is above -inf and not NaN
// (`keep = top.values > -inf`); returns the kept count (n <= 2 * blockDim.x).
template <typename KeyOf>
__device__ inline int keep_blocks(int* v, int n, unsigned* scan, KeyOf key_of) {
  const int tid = static_cast<int>(threadIdx.x);
  int mine[2] = {0, 0};
  unsigned count = 0;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = 2 * tid + j;
    if (i < n) {
      const int b = v[i];
      const unsigned key = key_of(b);
      if (key > kKeyNegInf && key != kKeyNaN) mine[count++] = b;
    }
  }
  unsigned total;
  const unsigned at = block_exclusive(count, scan, &total);  // all reads of v are done
  for (unsigned j = 0; j < count; ++j) v[at + j] = mine[j];
  __syncthreads();
  return static_cast<int>(total);
}
// Compact queries with kth = -inf: the positions above -inf (v[0..above),
// sorted), then the first `take` positions of [0, c) outside them -- every one
// of them is -inf in the official masked score vector. Single thread; only
// reachable with NaN / -inf scores.
__device__ inline void walk_negative_infinity(int* v, int above, int take) {
  if (threadIdx.x == 0) {
    int placed = above, next_above = 0, taken = 0;
    for (int position = 0; taken < take; ++position) {
      if (next_above < above && v[next_above] == position) {
        ++next_above;
      } else {
        v[placed++] = position;
        ++taken;
      }
    }
  }
  __syncthreads();
}
// "Everything is selected": dense / compact k = c -> positions 0 .. c - 1;
// blocks -> every block that is kept, ascending.
template <SelectMode Mode, typename KeyOf>
__device__ inline int select_all(const QueryView& v, int* value, unsigned* scan, KeyOf key_of) {
  if constexpr (Mode == SelectMode::kBlocks) {
    for (int b = static_cast<int>(threadIdx.x); b < v.n; b += blockDim.x) value[b] = b;
    __syncthreads();
    return keep_blocks(value, static_cast<int>(v.n), scan, key_of);
  } else {
    for (int i = static_cast<int>(threadIdx.x); i < v.c; i += blockDim.x) value[i] = i;
    __syncthreads();
    return v.c;
  }
}

struct FinalizeSmem {
  unsigned hist[256];
  unsigned scan[kFinalizeThreads];
  unsigned prefix[kMaxSelectCtas + 1];
  int bin;
  unsigned above;
  int value[kTopBlocks];  // selected positions / blocks
};

// out int32 [queries][out_stride]: ascending positions (dense / compact) or
// kept blocks (blocks); counts int32 [queries].
template <SelectMode Mode>
__global__ void __launch_bounds__(kFinalizeThreads) select_finalize_kernel(
    SelectArgs a, int ctas, int* __restrict__ out, int out_stride, int* __restrict__ counts) {
  __shared__ FinalizeSmem sm;
  const int s = static_cast<int>(blockIdx.x);
  const QueryView v = query_view<Mode>(a, s);
  const int tid = static_cast<int>(threadIdx.x);
  int* row = out + static_cast<std::size_t>(s) * out_stride;
  unsigned char* qs = query_scratch(a, s);
  const auto* block_keys = reinterpret_cast<const unsigned short*>(qs + a.layout.block_keys);
  int selected;
  if (v.all) {
    selected = select_all<Mode>(v, sm.value, sm.scan,
                                [&](int b) { return element_key<Mode>(v, b); });
  } else {
    const Kth kth = resolve_kth(reinterpret_cast<const unsigned*>(qs + a.layout.hist_hi),
                                reinterpret_cast<const unsigned*>(qs + a.layout.hist_lo), v.k,
                                sm.hist, sm.scan, &sm.bin, &sm.above);
    const int above = static_cast<int>(kth.above);
    const auto* greater = reinterpret_cast<const int*>(qs + a.layout.greater);
    const auto* equal_count = reinterpret_cast<const unsigned*>(qs + a.layout.equal_count);
    const auto* equal = reinterpret_cast<const int*>(qs + a.layout.equal);
    for (int i = tid; i < above; i += kFinalizeThreads)
      sm.value[i] = static_cast<int>(element_position<Mode>(v, greater[i]));
    if (Mode == SelectMode::kCompact && kth.key == kKeyNegInf) {
      __syncthreads();
      sort_ascending(sm.value, above, kTopBlocks);
      walk_negative_infinity(sm.value, above, kth.take);
    } else {
      if (tid == 0) {
        unsigned prefix = 0;
        for (int r = 0; r < ctas; ++r) {
          sm.prefix[r] = prefix;
          prefix += equal_count[r];
        }
        sm.prefix[ctas] = prefix;
      }
      __syncthreads();
      for (int j = tid; j < kth.take; j += kFinalizeThreads) {
        int r = ctas - 1;
        while (sm.prefix[r] > static_cast<unsigned>(j)) --r;
        sm.value[above + j] = static_cast<int>(element_position<Mode>(
            v, equal[static_cast<std::size_t>(r) * a.kmax + (j - static_cast<int>(sm.prefix[r]))]));
      }
      __syncthreads();
    }
    selected = v.k;
    sort_ascending(sm.value, selected, kTopBlocks);
    if constexpr (Mode == SelectMode::kBlocks)
      selected = keep_blocks(sm.value, selected, sm.scan,
                             [&](int b) { return static_cast<unsigned>(block_keys[b]); });
  }
  for (int i = tid; i < selected; i += kFinalizeThreads) row[i] = sm.value[i];
  if (tid == 0) counts[s] = selected;
}

// ------------------------------------------------------------- fused path
// One CTA per query for at most kSingleMax elements: the keys stay in shared
// memory and the four passes run in one launch (same selection).
struct SingleSmem {
  unsigned short keys[kSingleMax];
  int value[kTopBlocks];
  unsigned hist[256];
  unsigned scan[kFinalizeThreads];
  int bin;
  unsigned above;
  int count;
};

template <SelectMode Mode>
__global__ void __launch_bounds__(kFinalizeThreads) select_single_kernel(
    SelectArgs a, int* __restrict__ out, int out_stride, int* __restrict__ counts) {
  __shared__ SingleSmem sm;
  const int s = static_cast<int>(blockIdx.x);
  const QueryView v = query_view<Mode>(a, s);
  const int tid = static_cast<int>(threadIdx.x);
  const int n = static_cast<int>(v.n);
  int* row = out + static_cast<std::size_t>(s) * out_stride;
  int selected;
  if (v.all) {
    selected = select_all<Mode>(v, sm.value, sm.scan,
                                [&](int b) { return element_key<Mode>(v, b); });
  } else {
    if (tid < 256) sm.hist[tid] = 0;
    if (tid == 0) sm.count = 0;
    __syncthreads();
    for (int e = tid; e < n; e += kFinalizeThreads) {
      const unsigned key = element_key<Mode>(v, e);
      sm.keys[e] = static_cast<unsigned short>(key);
      atomicAdd(&sm.hist[key >> 8], 1U);
    }
    if (Mode == SelectMode::kCompact && tid == 0 && v.implicit > 0)
      atomicAdd(&sm.hist[kKeyNegInf >> 8], static_cast<unsigned>(v.implicit));
    __syncthreads();
    select_bin(sm.hist, sm.scan, static_cast<unsigned>(v.k), &sm.bin, &sm.above);
    const unsigned high = static_cast<unsigned>(sm.bin);
    const unsigned above_high = sm.above;
    __syncthreads();
    if (tid < 256) sm.hist[tid] = 0;
    __syncthreads();
    for (int e = tid; e < n; e += kFinalizeThreads) {
      const unsigned key = sm.keys[e];
      if ((key >> 8) == high) atomicAdd(&sm.hist[key & 255U], 1U);
    }
    if (Mode == SelectMode::kCompact && tid == 0 && v.implicit > 0 && high == (kKeyNegInf >> 8))
      atomicAdd(&sm.hist[kKeyNegInf & 255U], static_cast<unsigned>(v.implicit));
    __syncthreads();
    select_bin(sm.hist, sm.scan, static_cast<unsigned>(v.k) - above_high, &sm.bin, &sm.above);
    const unsigned kth = (high << 8) | static_cast<unsigned>(sm.bin);
    const int above = static_cast<int>(above_high + sm.above);
    const int take = v.k - above;
    __syncthreads();
    for (int e = tid; e < n; e += kFinalizeThreads)
      if (sm.keys[e] > kth)
        sm.value[atomicAdd(&sm.count, 1)] = static_cast<int>(element_position<Mode>(v, e));
    if (Mode == SelectMode::kCompact && kth == kKeyNegInf) {
      __syncthreads();
      sort_ascending(sm.value, above, kTopBlocks);
      walk_negative_infinity(sm.value, above, take);
    } else {
      // The first `take` elements equal to kth, in element order.
      const int segment = (n + kFinalizeThreads - 1) / kFinalizeThreads;
      const int first = tid * segment, last = first + segment < n ? first + segment : n;
      unsigned mine = 0;
      for (int e = first; e < last; ++e) mine += sm.keys[e] == kth;
      unsigned total;
      unsigned rank = block_exclusive(mine, sm.scan, &total);
      for (int e = first; e < last && rank < static_cast<unsigned>(take); ++e)
        if (sm.keys[e] == kth)
          sm.value[above + static_cast<int>(rank++)] =
              static_cast<int>(element_position<Mode>(v, e));
      __syncthreads();
    }
    selected = v.k;
    sort_ascending(sm.value, selected, kTopBlocks);
    if constexpr (Mode == SelectMode::kBlocks)
      selected = keep_blocks(sm.value, selected, sm.scan,
                             [&](int b) { return static_cast<unsigned>(sm.keys[b]); });
  }
  for (int i = tid; i < selected; i += kFinalizeThreads) row[i] = sm.value[i];
  if (tid == 0) counts[s] = selected;
}

// Host launcher: at most kSingleMax elements (by capacity) -> the fused
// one-CTA kernel; otherwise zero the counters and run the four passes.
template <SelectMode Mode>
inline cudaError_t launch_select(const SelectArgs& a, int queries, long long max_elements,
                                 int ctas, int* out, int out_stride, int* counts,
                                 cudaStream_t stream) {
  if (max_elements <= kSingleMax) {
    select_single_kernel<Mode><<<queries, kFinalizeThreads, 0, stream>>>(a, out, out_stride,
                                                                        counts);
    return cudaGetLastError();
  }
  cudaError_t status =
      queries == 1 ? cudaMemsetAsync(a.scratch, 0, a.layout.zeroed, stream)
                   : cudaMemset2DAsync(a.scratch, a.query_scratch, 0, a.layout.zeroed,
                                       static_cast<std::size_t>(queries), stream);
  if (status != cudaSuccess) return status;
  const dim3 grid(static_cast<unsigned>(ctas), static_cast<unsigned>(queries));
  select_hist_hi_kernel<Mode><<<grid, kSelectThreads, 0, stream>>>(a);
  select_hist_lo_kernel<Mode><<<grid, kSelectThreads, 0, stream>>>(a);
  select_collect_kernel<Mode><<<grid, kSelectThreads, 0, stream>>>(a);
  select_finalize_kernel<Mode><<<queries, kFinalizeThreads, 0, stream>>>(a, ctas, out, out_stride,
                                                                        counts);
  return cudaGetLastError();
}

}  // namespace mirage_v41_lc
