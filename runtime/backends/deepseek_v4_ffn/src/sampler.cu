// Device token sampler: greedy / temperature / top-k / top-p with the exact
// definition in include/mirage/backends/deepseek_v4_ffn/sampler.hpp.
//
// No host synchronization and all state in the device parameter buffer and
// the workspace, so the draw is captured once and replayed for every request.
// Every quantity that decides the token is an integer (exact sums in any
// order) or a fixed per-element fp32 sequence, so the result does not depend
// on block scheduling, reduction or atomic order.
//
// Pipeline (one memset node + five kernels of kGrid blocks; each block owns a
// contiguous vocab chunk; the last block of a kernel to finish, found with an
// atomic ticket, does that kernel's global step):
//   K1 argmax   per-chunk (value desc, id asc) argmax; last block: the greedy
//               token and m; greedy / degenerate draws end here.
//   K2 keys     sort key per token (w bits, 0 = no mass) into the workspace and
//               a level-1 histogram (count and mass per 1/16 octave of w,
//               merged with integer atomics); last block: totals P and Q and
//               the boundary bucket of the first selection (top-k by count
//               when active, else top-p by mass).
//   K3 gather   every block appends its chunk's tokens of the boundary bucket
//               to a candidate list; last block: bitonic sort in shared
//               memory ((w desc, id asc)) and the exact boundary; after top-k
//               it either resolves top-p in the same bucket or names the
//               (higher) top-p bucket for K4. A bucket holding more than kCap
//               tokens (flat distributions) is refined by the last block alone
//               with 10-bit and 9-bit sub-histograms and, among identical keys,
//               ranked by id (correct but slower).
//   K4 gather   the same kernel for the top-p bucket when K3 left it pending.
//   K5 draw     per-chunk nucleus mass; last block: the chunk that holds the
//               Philox draw u and, inside it, the token (inverse CDF in id
//               order).
#include "mirage/backends/deepseek_v4_ffn/sampler.hpp"
#include "sampler_math.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {
namespace math = mirage::backends::deepseek_v4_ffn::sampler_math;
using Params = mirage::backends::deepseek_v4_ffn::SamplerParams;
using Trace = mirage::backends::deepseek_v4_ffn::SamplerTrace;
using u64 = unsigned long long;

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kGrid = 48;       // blocks of the vocab passes (GB10: one per SM)
constexpr int kBuckets = 1024;  // histogram digits (level 1 uses 0..640)
constexpr int kCap = 4096;      // candidates sorted in shared memory
constexpr int kPerThread = kCap / kThreads;
static_assert(kGrid <= kThreads && kCap % kThreads == 0);

// Keys of tokens with mass lie in [min_key, one_key]; rk = key - min_key has
// 29 bits: level 1 = rk >> 19 (0..640), level 2 = bits 18..9, level 3 = 8..0.
__device__ __forceinline__ int level_shift(int level) {
  return level == 1 ? 19 : level == 2 ? 9 : 0;
}
__device__ __forceinline__ unsigned level_mask(int level) { return level == 3 ? 511U : 1023U; }

struct Boundary {
  unsigned key;
  unsigned id;
  u64 count_before;  // tokens strictly before the boundary token in the order
  u64 mass_before;
};

// Cross-kernel state; zeroed by a memset node before every draw.
struct Control {
  unsigned ticket[5];
  unsigned done;  // the token was written (greedy / degenerate)
  float max_value;
  int max_index;
  unsigned phase;  // 1 gather for top-k, 2 gather for top-p, 3 nucleus resolved
  unsigned lo, hi;
  unsigned ncand;
  unsigned flags;
  unsigned top_k_active;
  u64 above_count, above_mass;
  u64 total_count, total_mass;
  u64 kept_mass, tau;
  u64 nucleus_mass, draw;
  Boundary boundary;
};

struct Workspace {
  Control* control;
  float* partial_value;  // [kGrid]
  int* partial_index;    // [kGrid]
  unsigned* count;       // [kBuckets] global level-1 histogram
  u64* mass;             // [kBuckets]
  u64* block_mass;       // [kGrid]
  unsigned* keys;        // [vocab]
  u64* cand;             // [vocab] (~key << 32) | id
};

constexpr std::size_t align256(std::size_t value) { return (value + 255) & ~std::size_t{255}; }
constexpr std::size_t control_bytes = align256(sizeof(Control));
constexpr std::size_t partial_bytes = align256(kGrid * sizeof(float)) + align256(kGrid * sizeof(int));
constexpr std::size_t histogram_bytes =
    align256(kBuckets * sizeof(unsigned)) + align256(kBuckets * sizeof(u64));
// Everything before the keys is reset by one memset per draw.
constexpr std::size_t reset_bytes =
    control_bytes + partial_bytes + histogram_bytes + align256(kGrid * sizeof(u64));

Workspace carve(void* base, int vocab) {
  auto* p = static_cast<unsigned char*>(base);
  Workspace w{};
  w.control = reinterpret_cast<Control*>(p);
  p += control_bytes;
  w.partial_value = reinterpret_cast<float*>(p);
  p += align256(kGrid * sizeof(float));
  w.partial_index = reinterpret_cast<int*>(p);
  p += align256(kGrid * sizeof(int));
  w.count = reinterpret_cast<unsigned*>(p);
  p += align256(kBuckets * sizeof(unsigned));
  w.mass = reinterpret_cast<u64*>(p);
  p += align256(kBuckets * sizeof(u64));
  w.block_mass = reinterpret_cast<u64*>(p);
  p += align256(kGrid * sizeof(u64));
  w.keys = reinterpret_cast<unsigned*>(p);
  p += align256(static_cast<std::size_t>(vocab) * sizeof(unsigned));
  w.cand = reinterpret_cast<u64*>(p);
  return w;
}

struct Shared {
  union {
    struct {
      unsigned count[kBuckets];
      u64 mass[kBuckets];
    } hist;
    u64 cand[kCap];
  } u;
  u64 scratch[kThreads];  // per-warp histogram staging
  u64 warp_total[kWarps];
  float warp_value[kWarps];
  int warp_index[kWarps];
  unsigned ncand;
  unsigned found;
  unsigned last;
  u64 found_a;
  u64 found_b;
  Boundary boundary;
};

__device__ __forceinline__ unsigned lane_id() { return threadIdx.x & 31U; }

__device__ __forceinline__ void chunk_of(int vocab, int block, int& begin, int& end) {
  const int chunk = (vocab + kGrid - 1) / kGrid;
  begin = block * chunk < vocab ? block * chunk : vocab;
  end = begin + chunk < vocab ? begin + chunk : vocab;
}

// Inclusive scan over the block in thread order (exact integer sums).
__device__ u64 block_scan(u64 value, Shared& s) {
  const unsigned lane = lane_id(), warp = threadIdx.x >> 5;
  for (int d = 1; d < 32; d <<= 1) {
    const u64 other = __shfl_up_sync(0xffffffffU, value, d);
    if (lane >= static_cast<unsigned>(d)) value += other;
  }
  if (lane == 31) s.warp_total[warp] = value;
  __syncthreads();
  if (warp == 0) {
    u64 total = lane < kWarps ? s.warp_total[lane] : 0;
    for (int d = 1; d < 32; d <<= 1) {
      const u64 other = __shfl_up_sync(0xffffffffU, total, d);
      if (lane >= static_cast<unsigned>(d)) total += other;
    }
    if (lane < kWarps) s.warp_total[lane] = total;
  }
  __syncthreads();
  if (warp > 0) value += s.warp_total[warp - 1];
  __syncthreads();
  return value;
}

__device__ u64 block_sum(u64 value, Shared& s) {
  const u64 inclusive = block_scan(value, s);
  if (threadIdx.x == kThreads - 1) s.found_a = inclusive;
  __syncthreads();
  const u64 total = s.found_a;
  __syncthreads();
  return total;
}

// Argmax with the greedy order: larger value, then smaller index; NaN never.
__device__ __forceinline__ void better(float& value, int& index, float other, int other_index) {
  if (other > value || (other == value && other_index < index)) {
    value = other;
    index = other_index;
  }
}

__device__ void block_argmax(float& value, int& index, Shared& s) {
  const unsigned lane = lane_id(), warp = threadIdx.x >> 5;
  for (int d = 16; d > 0; d >>= 1)
    better(value, index, __shfl_down_sync(0xffffffffU, value, d),
           __shfl_down_sync(0xffffffffU, index, d));
  if (lane == 0) {
    s.warp_value[warp] = value;
    s.warp_index[warp] = index;
  }
  __syncthreads();
  if (warp == 0) {
    value = lane < kWarps ? s.warp_value[lane] : -__int_as_float(0x7f800000);
    index = lane < kWarps ? s.warp_index[lane] : 0x7fffffff;
    for (int d = 16; d > 0; d >>= 1)
      better(value, index, __shfl_down_sync(0xffffffffU, value, d),
             __shfl_down_sync(0xffffffffU, index, d));
    if (lane == 0) {
      s.warp_value[0] = value;
      s.warp_index[0] = index;
    }
  }
  __syncthreads();
  value = s.warp_value[0];
  index = s.warp_index[0];
  __syncthreads();
}

// True in the last block to finish; its global writes before the call and
// those of every other block are then visible to it.
__device__ bool arrive_last(unsigned* ticket, Shared& s) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s.last = atomicAdd(ticket, 1U) == gridDim.x - 1 ? 1U : 0U;
  __syncthreads();
  const bool last = s.last != 0;
  if (last) __threadfence();
  return last;
}

// Warp-aggregated shared histogram update (all 32 lanes must call it).
__device__ void histogram_add(Shared& s, bool valid, unsigned bucket, u64 mass) {
  const unsigned lane = lane_id();
  u64* stage = s.scratch + (threadIdx.x & ~31U);
  const unsigned peers = __match_any_sync(0xffffffffU, valid ? bucket : 0xffffffffU);
  stage[lane] = mass;
  __syncwarp();
  if (valid && lane == static_cast<unsigned>(__ffs(peers) - 1)) {
    u64 sum = 0;
    for (unsigned rest = peers; rest != 0; rest &= rest - 1) sum += stage[__ffs(rest) - 1];
    atomicAdd(&s.u.hist.count[bucket], static_cast<unsigned>(__popc(peers)));
    atomicAdd(&s.u.hist.mass[bucket], sum);
  }
  __syncwarp();
}

__device__ void clear_histogram(Shared& s) {
  for (int b = static_cast<int>(threadIdx.x); b < kBuckets; b += kThreads) {
    s.u.hist.count[b] = 0;
    s.u.hist.mass[b] = 0;
  }
}

// Single-block histogram of `level` over the keys in [lo, hi].
__device__ void build_histogram(Shared& s, const unsigned* keys, int vocab, int level,
                                unsigned lo, unsigned hi) {
  clear_histogram(s);
  __syncthreads();
  for (int base = 0; base < vocab; base += kThreads) {
    const int i = base + static_cast<int>(threadIdx.x);
    const unsigned key = i < vocab ? keys[i] : 0U;
    const bool valid = key != 0 && key >= lo && key <= hi;
    const unsigned bucket = ((key - math::min_key) >> level_shift(level)) & level_mask(level);
    histogram_add(s, valid, bucket, valid ? math::key_mass(key) : 0);
  }
  __syncthreads();
}

// The bucket (scanning from the largest keys down) in which the measure
// (count or mass), starting from `above`, reaches `target`; adds the buckets
// above it to above_count/above_mass. Buckets 2t and 2t+1 per thread.
__device__ unsigned find_bucket(Shared& s, bool by_mass, u64 target, u64& above_count,
                                u64& above_mass) {
  if (threadIdx.x == 0) {
    s.found = 0;
    s.found_a = 0;
    s.found_b = 0;
  }
  const int high = kBuckets - 1 - 2 * static_cast<int>(threadIdx.x);  // then high - 1
  const u64 c0 = s.u.hist.count[high], c1 = s.u.hist.count[high - 1];
  const u64 m0 = s.u.hist.mass[high], m1 = s.u.hist.mass[high - 1];
  const u64 count_inclusive = block_scan(c0 + c1, s);
  const u64 mass_inclusive = block_scan(m0 + m1, s);
  const u64 base = by_mass ? above_mass : above_count;
  u64 before_count = count_inclusive - c0 - c1, before_mass = mass_inclusive - m0 - m1;
  const u64 counts[2]{c0, c1}, masses[2]{m0, m1};
  for (int t = 0; t < 2; ++t) {
    const u64 measure = by_mass ? masses[t] : counts[t];
    const u64 before = by_mass ? before_mass : before_count;
    if (measure != 0 && base + before < target && base + before + measure >= target) {
      s.found = static_cast<unsigned>(high - t);
      s.found_a = before_count;
      s.found_b = before_mass;
    }
    before_count += counts[t];
    before_mass += masses[t];
  }
  __syncthreads();
  above_count += s.found_a;
  above_mass += s.found_b;
  const unsigned found = s.found;
  __syncthreads();
  return found;
}

// Bitonic sort of s.u.cand[0, n) ascending (n <= kCap; padded with ~0).
__device__ void sort_candidates(Shared& s, unsigned n) {
  unsigned width = 1;
  while (width < n) width <<= 1;
  for (unsigned i = n + threadIdx.x; i < width; i += kThreads) s.u.cand[i] = ~0ULL;
  __syncthreads();
  for (unsigned k = 2; k <= width; k <<= 1) {
    for (unsigned j = k >> 1; j > 0; j >>= 1) {
      for (unsigned i = threadIdx.x; i < width; i += kThreads) {
        const unsigned partner = i ^ j;
        if (partner > i) {
          const u64 a = s.u.cand[i], b = s.u.cand[partner];
          if ((a > b) == ((i & k) == 0)) {
            s.u.cand[i] = b;
            s.u.cand[partner] = a;
          }
        }
      }
      __syncthreads();
    }
  }
}

// Single-block gather of the keys in [lo, hi] into s.u.cand, sorted.
__device__ unsigned gather_block(Shared& s, const unsigned* keys, int vocab, unsigned lo,
                                 unsigned hi) {
  if (threadIdx.x == 0) s.ncand = 0;
  __syncthreads();
  const unsigned lane = lane_id();
  for (int base = 0; base < vocab; base += kThreads) {
    const int i = base + static_cast<int>(threadIdx.x);
    const unsigned key = i < vocab ? keys[i] : 0U;
    const bool hit = key != 0 && key >= lo && key <= hi;
    const unsigned mask = __ballot_sync(0xffffffffU, hit);
    if (mask == 0) continue;
    unsigned slot = 0;
    if (lane == static_cast<unsigned>(__ffs(mask) - 1)) slot = atomicAdd(&s.ncand, __popc(mask));
    slot = __shfl_sync(0xffffffffU, slot, __ffs(mask) - 1);
    if (hit)
      s.u.cand[slot + __popc(mask & ((1U << lane) - 1U))] =
          (static_cast<u64>(~key) << 32) | static_cast<unsigned>(i);
  }
  __syncthreads();
  const unsigned n = s.ncand;
  sort_candidates(s, n);
  return n;
}

// Boundary among n sorted candidates, given the measure of everything above.
__device__ Boundary resolve_sorted(Shared& s, unsigned n, bool by_mass, u64 target,
                                   u64 above_count, u64 above_mass) {
  const unsigned first = kPerThread * threadIdx.x;
  u64 local[kPerThread];
  u64 total = 0;
  for (unsigned t = 0; t < kPerThread; ++t) {
    local[t] = first + t < n ? math::key_mass(~static_cast<unsigned>(s.u.cand[first + t] >> 32)) : 0;
    total += local[t];
  }
  u64 before = block_scan(total, s) - total;
  for (unsigned t = 0; t < kPerThread; ++t) {
    const unsigned j = first + t;
    if (j >= n) break;
    const bool hit = by_mass ? (above_mass + before < target &&
                                above_mass + before + local[t] >= target)
                             : (above_count + j + 1 == target);
    if (hit)
      s.boundary = {~static_cast<unsigned>(s.u.cand[j] >> 32), static_cast<unsigned>(s.u.cand[j]),
                    above_count + j, above_mass + before};
    before += local[t];
  }
  __syncthreads();
  const Boundary result = s.boundary;
  __syncthreads();
  return result;
}

// Boundary among tied tokens that all have key `key`: rank by id with
// contiguous id chunks per thread.
__device__ Boundary resolve_ties(Shared& s, const unsigned* keys, int vocab, unsigned key,
                                 bool by_mass, u64 target, u64 above_count, u64 above_mass) {
  const u64 q = math::key_mass(key);
  const u64 rank = by_mass ? (target - above_mass + q - 1) / q - 1 : target - 1 - above_count;
  const int chunk = (vocab + kThreads - 1) / kThreads;
  const int begin = static_cast<int>(threadIdx.x) * chunk;
  const int end = begin + chunk < vocab ? begin + chunk : vocab;
  u64 local = 0;
  for (int i = begin; i < end; ++i) local += keys[i] == key ? 1 : 0;
  const u64 before = block_scan(local, s) - local;
  if (before <= rank && rank < before + local) {
    u64 seen = before;
    for (int i = begin; i < end; ++i) {
      if (keys[i] != key) continue;
      if (seen == rank) {
        s.boundary = {key, static_cast<unsigned>(i), above_count + rank, above_mass + rank * q};
        break;
      }
      ++seen;
    }
  }
  __syncthreads();
  const Boundary result = s.boundary;
  __syncthreads();
  return result;
}

// Single-block refinement of a level-1 bucket [lo, hi] that holds more than
// kCap tokens: level-2/3 sub-histograms, then gather or rank by id.
__device__ Boundary refine(Shared& s, const unsigned* keys, int vocab, bool by_mass, u64 target,
                           unsigned lo, unsigned hi, u64 above_count, u64 above_mass,
                           bool& ranked) {
  for (int level = 2;; ++level) {
    build_histogram(s, keys, vocab, level, lo, hi);
    const unsigned bucket = find_bucket(s, by_mass, target, above_count, above_mass);
    lo += bucket << level_shift(level);  // lo is aligned to this level's width
    hi = lo + (1U << level_shift(level)) - 1;
    const unsigned inside = s.u.hist.count[bucket];
    __syncthreads();
    if (inside <= static_cast<unsigned>(kCap)) {
      const unsigned n = gather_block(s, keys, vocab, lo, hi);
      return resolve_sorted(s, n, by_mass, target, above_count, above_mass);
    }
    if (level == 3) {
      ranked = true;
      return resolve_ties(s, keys, vocab, lo, by_mass, target, above_count, above_mass);
    }
  }
}

__device__ void load_histogram(Shared& s, const Workspace& w) {
  for (int b = static_cast<int>(threadIdx.x); b < kBuckets; b += kThreads) {
    s.u.hist.count[b] = w.count[b];
    s.u.hist.mass[b] = w.mass[b];
  }
  __syncthreads();
}

__device__ void write_trace(Trace* trace, long long token, long long greedy, const Control& c,
                            unsigned flags) {
  if (!trace) return;
  Trace t{};
  t.token = token;
  t.greedy = greedy;
  t.max_logit = c.max_value;
  t.flags = flags;
  if (flags & 1U) {
    t.positive = static_cast<std::uint32_t>(c.total_count);
    t.total_mass = c.total_mass;
    t.kept_mass = c.kept_mass;
    t.threshold = c.tau;
    t.nucleus_mass = c.nucleus_mass;
    t.draw = c.draw;
    t.boundary_key = c.boundary.key;
    t.boundary_id = c.boundary.id;
    t.nucleus_count = static_cast<std::uint32_t>(c.boundary.count_before + 1);
  }
  *trace = t;
}

// K1: argmax partials; the last block decides greedy / degenerate.
__global__ void __launch_bounds__(kThreads)
argmax_kernel(const float* __restrict__ logits, int vocab, const Params* __restrict__ params,
              Workspace w, long long* __restrict__ token, Trace* __restrict__ trace) {
  __shared__ Shared s;
  int begin, end;
  chunk_of(vocab, static_cast<int>(blockIdx.x), begin, end);
  float best = -__int_as_float(0x7f800000);
  int best_index = 0x7fffffff;
  for (int i = begin + static_cast<int>(threadIdx.x); i < end; i += kThreads)
    better(best, best_index, logits[i], i);
  block_argmax(best, best_index, s);
  if (threadIdx.x == 0) {
    w.partial_value[blockIdx.x] = best;
    w.partial_index[blockIdx.x] = best_index;
  }
  if (!arrive_last(&w.control->ticket[0], s)) return;
  best = threadIdx.x < gridDim.x ? w.partial_value[threadIdx.x] : -__int_as_float(0x7f800000);
  best_index = threadIdx.x < gridDim.x ? w.partial_index[threadIdx.x] : 0x7fffffff;
  block_argmax(best, best_index, s);
  if (threadIdx.x != 0) return;
  const Params p = *params;
  const long long greedy = best_index < vocab ? best_index : 0;
  Control& c = *w.control;
  c.max_value = best;
  c.max_index = static_cast<int>(greedy);
  const bool sample = p.mode == 1 && p.temperature > 0.0F;
  const bool degenerate = sample && !(best > -__int_as_float(0x7f800000));
  if (!sample || degenerate) {
    c.done = 1;
    *token = greedy;
    write_trace(trace, greedy, greedy, c, degenerate ? 2U : 0U);
  } else {
    *token = -1;  // replaced by K5; the caller rejects -1
  }
}

// K2: keys and the level-1 histogram; the last block starts the selection.
__global__ void __launch_bounds__(kThreads)
keys_kernel(const float* __restrict__ logits, int vocab, const Params* __restrict__ params,
            Workspace w) {
  __shared__ Shared s;
  Control& c = *w.control;
  if (c.done) return;
  const Params p = *params;
  const float m = c.max_value;
  const float inv = math::inverse_temperature(p.temperature);
  int begin, end;
  chunk_of(vocab, static_cast<int>(blockIdx.x), begin, end);
  clear_histogram(s);
  __syncthreads();
  for (int base = begin; base < end; base += kThreads) {
    const int i = base + static_cast<int>(threadIdx.x);
    const unsigned key = i < end ? math::weight_key(logits[i], m, inv) : 0U;
    if (i < end) w.keys[i] = key;
    const bool valid = key != 0;
    histogram_add(s, valid, (key - math::min_key) >> level_shift(1),
                  valid ? math::key_mass(key) : 0);
  }
  __syncthreads();
  for (int b = static_cast<int>(threadIdx.x); b < kBuckets; b += kThreads)
    if (s.u.hist.count[b] != 0) {
      atomicAdd(&w.count[b], s.u.hist.count[b]);
      atomicAdd(&w.mass[b], s.u.hist.mass[b]);
    }
  if (!arrive_last(&c.ticket[1], s)) return;
  load_histogram(s, w);
  u64 count = 0, mass = 0;
  for (int b = static_cast<int>(threadIdx.x); b < kBuckets; b += kThreads) {
    count += s.u.hist.count[b];
    mass += s.u.hist.mass[b];
  }
  const u64 total_count = block_sum(count, s), total_mass = block_sum(mass, s);
  const bool top_k = p.top_k != 0 && p.top_k < total_count;
  u64 above_count = 0, above_mass = 0, tau = 0;
  u64 target = p.top_k;
  if (!top_k) target = tau = math::nucleus_threshold(math::top_p_24(p.top_p), total_mass);
  const unsigned bucket = find_bucket(s, !top_k, target, above_count, above_mass);
  if (threadIdx.x != 0) return;
  c.total_count = total_count;
  c.total_mass = total_mass;
  c.top_k_active = top_k ? 1U : 0U;
  c.kept_mass = total_mass;
  c.tau = tau;
  c.phase = top_k ? 1U : 2U;
  c.lo = math::min_key + (bucket << level_shift(1));
  c.hi = c.lo + (1U << level_shift(1)) - 1;
  c.above_count = above_count;
  c.above_mass = above_mass;
  c.flags = 1U | (top_k ? 4U : 0U);
}

__device__ void finalize(Control& c, const Params& p, const Boundary& b) {
  c.boundary = b;
  c.nucleus_mass = b.mass_before + math::key_mass(b.key);
  c.draw = math::draw(p.seed, p.position, c.nucleus_mass);
  c.phase = 3;
}

// K3/K4: gather the pending bucket; the last block resolves the boundary.
__global__ void __launch_bounds__(kThreads)
gather_kernel(int vocab, const Params* __restrict__ params, Workspace w, int round) {
  __shared__ Shared s;
  Control& c = *w.control;
  if (c.done) return;
  const unsigned phase = c.phase;
  if (round == 2 && phase != 2) return;
  const unsigned lo = c.lo, hi = c.hi;
  int begin, end;
  chunk_of(vocab, static_cast<int>(blockIdx.x), begin, end);
  const unsigned lane = lane_id();
  for (int base = begin; base < end; base += kThreads) {
    const int i = base + static_cast<int>(threadIdx.x);
    const unsigned key = i < end ? w.keys[i] : 0U;
    const bool hit = key != 0 && key >= lo && key <= hi;
    const unsigned mask = __ballot_sync(0xffffffffU, hit);
    if (mask == 0) continue;
    unsigned slot = 0;
    if (lane == static_cast<unsigned>(__ffs(mask) - 1)) slot = atomicAdd(&c.ncand, __popc(mask));
    slot = __shfl_sync(0xffffffffU, slot, __ffs(mask) - 1);
    if (hit)
      w.cand[slot + __popc(mask & ((1U << lane) - 1U))] =
          (static_cast<u64>(~key) << 32) | static_cast<unsigned>(i);
  }
  if (!arrive_last(&c.ticket[1 + round], s)) return;
  const Params p = *params;
  const unsigned n = c.ncand;
  const bool by_mass = phase == 2;
  const u64 target = by_mass ? c.tau : p.top_k;
  const u64 above_count = c.above_count, above_mass = c.above_mass;
  bool ranked = false;
  Boundary b;
  const bool fits = n <= static_cast<unsigned>(kCap);
  if (fits) {
    for (unsigned i = threadIdx.x; i < n; i += kThreads) s.u.cand[i] = w.cand[i];
    __syncthreads();
    sort_candidates(s, n);
    b = resolve_sorted(s, n, by_mass, target, above_count, above_mass);
  } else {
    b = refine(s, w.keys, vocab, by_mass, target, lo, hi, above_count, above_mass, ranked);
  }
  unsigned flags = c.flags | (fits ? 0U : (by_mass ? 16U : 8U)) | (ranked ? 32U : 0U);
  if (phase == 2) {
    if (threadIdx.x == 0) {
      c.flags = flags;
      finalize(c, p, b);
    }
    return;
  }
  // After top-k: the kept mass, then top-p on the same order.
  const u64 kept = b.mass_before + math::key_mass(b.key);
  const u64 tau = math::nucleus_threshold(math::top_p_24(p.top_p), kept);
  if (tau > above_mass) {
    // The nucleus ends inside this bucket (tau <= kept).
    Boundary nucleus;
    if (fits) {
      nucleus = resolve_sorted(s, n, true, tau, above_count, above_mass);
    } else {
      bool ranked_p = false;
      nucleus = refine(s, w.keys, vocab, true, tau, lo, hi, above_count, above_mass, ranked_p);
      flags |= 16U | (ranked_p ? 32U : 0U);
    }
    if (threadIdx.x == 0) {
      c.kept_mass = kept;
      c.tau = tau;
      c.flags = flags;
      finalize(c, p, nucleus);
    }
    return;
  }
  // The nucleus ends in a higher bucket: name it for the second gather.
  load_histogram(s, w);
  u64 above_count_p = 0, above_mass_p = 0;
  const unsigned bucket = find_bucket(s, true, tau, above_count_p, above_mass_p);
  if (threadIdx.x != 0) return;
  c.kept_mass = kept;
  c.tau = tau;
  c.flags = flags;
  c.phase = 2;
  c.lo = math::min_key + (bucket << level_shift(1));
  c.hi = c.lo + (1U << level_shift(1)) - 1;
  c.above_count = above_count_p;
  c.above_mass = above_mass_p;
  c.ncand = 0;
}

__device__ __forceinline__ bool member(unsigned key, int i, const Boundary& b) {
  return key > b.key || (key == b.key && key != 0 && static_cast<unsigned>(i) <= b.id);
}

// K5: per-chunk nucleus mass; the last block finds the drawn token.
__global__ void __launch_bounds__(kThreads)
draw_kernel(int vocab, Workspace w, long long* __restrict__ token, Trace* __restrict__ trace) {
  __shared__ Shared s;
  Control& c = *w.control;
  if (c.done) return;
  const Boundary b = c.boundary;
  int begin, end;
  chunk_of(vocab, static_cast<int>(blockIdx.x), begin, end);
  u64 local = 0;
  for (int i = begin + static_cast<int>(threadIdx.x); i < end; i += kThreads) {
    const unsigned key = w.keys[i];
    if (member(key, i, b)) local += math::key_mass(key);
  }
  const u64 total = block_sum(local, s);
  if (threadIdx.x == 0) w.block_mass[blockIdx.x] = total;
  if (!arrive_last(&c.ticket[4], s)) return;
  const u64 u = c.draw;
  // The chunk that holds u.
  const u64 mine = threadIdx.x < gridDim.x ? w.block_mass[threadIdx.x] : 0;
  const u64 before = block_scan(mine, s) - mine;
  if (threadIdx.x == 0) s.found = 0xffffffffU;
  __syncthreads();
  if (mine != 0 && before <= u && u < before + mine) {
    s.found = threadIdx.x;
    s.found_a = u - before;
  }
  __syncthreads();
  const int chunk = static_cast<int>(s.found);
  const u64 offset = s.found_a;
  __syncthreads();
  chunk_of(vocab, chunk, begin, end);
  // Inside it: contiguous sub-chunks per thread, block scan, walk.
  const int span = (end - begin + kThreads - 1) / kThreads;
  const int first = begin + static_cast<int>(threadIdx.x) * span;
  const int last = first + span < end ? first + span : end;
  u64 sub = 0;
  for (int i = first; i < last; ++i) {
    const unsigned key = w.keys[i];
    if (member(key, i, b)) sub += math::key_mass(key);
  }
  const u64 sub_before = block_scan(sub, s) - sub;
  if (sub != 0 && sub_before <= offset && offset < sub_before + sub) {
    u64 acc = sub_before;
    for (int i = first; i < last; ++i) {
      const unsigned key = w.keys[i];
      if (!member(key, i, b)) continue;
      acc += math::key_mass(key);
      if (acc > offset) {
        *token = i;
        write_trace(trace, i, c.max_index, c, c.flags);
        break;
      }
    }
  }
}

// ---- TP candidate exchange (M7b; protocol in sampler.hpp) ----
using Decision = mirage::backends::deepseek_v4_ffn::SamplerDecision;
constexpr int kTpHeaderWords = 8;
constexpr u64 kTpMagic = 0x4D37544200000001ULL;  // "M7TB", version 1
constexpr std::size_t tp_state_bytes = 256;
enum TpWord : int {
  tp_magic, tp_theta, tp_listed, tp_rest_count, tp_rest_mass, tp_mass, tp_base, tp_flags
};

__host__ __device__ __forceinline__ int tp_candidates(int world) {
  return world >= 1 && world <= 8 ? kCap / world : 0;
}

struct TpState {
  unsigned ticket;
  unsigned status;  // 1: not a sampled draw or degenerate logits (full path)
  unsigned ncand;
  unsigned bucket;
  u64 theta;
};
static_assert(sizeof(TpState) <= tp_state_bytes);

// Local stage 1: keys of this rank's shard (m from the all-reduced
// local-argmax header: one (value, id) pair per rank at the buffer start),
// the shard's level-1 histogram, and, in the last block, theta and the exact
// rest summary in this rank's block header.
__global__ void __launch_bounds__(kThreads)
tp_keys_kernel(const float* __restrict__ logits, int offset, int count, int rank, int world,
               const Params* __restrict__ params, TpState* __restrict__ state, Workspace w,
               u64* __restrict__ block) {
  __shared__ Shared s;
  const Params p = *params;
  float m = -__int_as_float(0x7f800000);
  int greedy = 0x7fffffff;
  for (int r = 0; r < world; ++r)
    better(m, greedy, logits[2 * r], static_cast<int>(logits[2 * r + 1]));
  const bool usable = world >= 2 && p.mode == 1 && p.temperature > 0.0F &&
                      m > -__int_as_float(0x7f800000);
  if (!usable) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      state->status = 1;
      for (int word = 0; word < kTpHeaderWords; ++word) block[word] = 0;
      block[tp_magic] = kTpMagic;
      block[tp_flags] = 1;
    }
    return;
  }
  const float inv = math::inverse_temperature(p.temperature);
  const float* shard = logits + offset;
  int begin, end;
  chunk_of(count, static_cast<int>(blockIdx.x), begin, end);
  clear_histogram(s);
  __syncthreads();
  for (int base = begin; base < end; base += kThreads) {
    const int i = base + static_cast<int>(threadIdx.x);
    const unsigned key = i < end ? math::weight_key(shard[i], m, inv) : 0U;
    if (i < end) w.keys[i] = key;
    const bool valid = key != 0;
    histogram_add(s, valid, (key - math::min_key) >> level_shift(1),
                  valid ? math::key_mass(key) : 0);
  }
  __syncthreads();
  for (int b = static_cast<int>(threadIdx.x); b < kBuckets; b += kThreads)
    if (s.u.hist.count[b] != 0) {
      atomicAdd(&w.count[b], s.u.hist.count[b]);
      atomicAdd(&w.mass[b], s.u.hist.mass[b]);
    }
  if (!arrive_last(&state->ticket, s)) return;
  load_histogram(s, w);
  // The lowest bucket b with at most M tokens in buckets >= b.
  const unsigned limit = static_cast<unsigned>(tp_candidates(world));
  const int high = kBuckets - 1 - 2 * static_cast<int>(threadIdx.x);  // and high - 1
  const u64 c0 = s.u.hist.count[high], c1 = s.u.hist.count[high - 1];
  const u64 inclusive = block_scan(c0 + c1, s);
  if (threadIdx.x == 0) s.found = kBuckets;
  __syncthreads();
  unsigned best = kBuckets;
  if (inclusive - c1 <= limit) best = static_cast<unsigned>(high);
  if (inclusive <= limit) best = static_cast<unsigned>(high - 1);
  if (best < static_cast<unsigned>(kBuckets)) atomicMin(&s.found, best);
  __syncthreads();
  const unsigned bucket = s.found;
  __syncthreads();
  u64 all_count = 0, all_mass = 0, rest_count = 0, rest_mass = 0;
  for (int b = static_cast<int>(threadIdx.x); b < kBuckets; b += kThreads) {
    all_count += s.u.hist.count[b];
    all_mass += s.u.hist.mass[b];
    if (static_cast<unsigned>(b) < bucket) {
      rest_count += s.u.hist.count[b];
      rest_mass += s.u.hist.mass[b];
    }
  }
  all_count = block_sum(all_count, s);
  all_mass = block_sum(all_mass, s);
  rest_count = block_sum(rest_count, s);
  rest_mass = block_sum(rest_mass, s);
  if (threadIdx.x != 0) return;
  // Buckets above 640 hold no key: theta then exceeds every key.
  const u64 theta = static_cast<u64>(math::min_key) + (static_cast<u64>(bucket) << level_shift(1));
  state->theta = theta;
  state->bucket = bucket;
  block[tp_magic] = kTpMagic;
  block[tp_theta] = theta;
  block[tp_listed] = all_count - rest_count;
  block[tp_rest_count] = rest_count;
  block[tp_rest_mass] = rest_mass;
  block[tp_mass] = all_mass;
  block[tp_base] = static_cast<u64>(rank) * static_cast<u64>(count);
  block[tp_flags] = 0;
}

// Local stage 2: list every shard token with key >= theta (any order).
__global__ void __launch_bounds__(kThreads)
tp_compact_kernel(int count, int rank, TpState* __restrict__ state, Workspace w,
                  u64* __restrict__ block) {
  if (state->status) return;
  const u64 theta = state->theta;
  const unsigned base = static_cast<unsigned>(rank) * static_cast<unsigned>(count);
  int begin, end;
  chunk_of(count, static_cast<int>(blockIdx.x), begin, end);
  const unsigned lane = lane_id();
  for (int first = begin; first < end; first += kThreads) {
    const int i = first + static_cast<int>(threadIdx.x);
    const unsigned key = i < end ? w.keys[i] : 0U;
    const bool hit = key != 0 && key >= theta;
    const unsigned mask = __ballot_sync(0xffffffffU, hit);
    if (mask == 0) continue;
    unsigned slot = 0;
    if (lane == static_cast<unsigned>(__ffs(mask) - 1)) slot = atomicAdd(&state->ncand, __popc(mask));
    slot = __shfl_sync(0xffffffffU, slot, __ffs(mask) - 1);
    if (hit)
      block[kTpHeaderWords + slot + __popc(mask & ((1U << lane) - 1U))] =
          (static_cast<u64>(~key) << 32) | (base + static_cast<unsigned>(i));
  }
}

// Merge stage (one block): the decision every rank computes identically from
// the gathered blocks. The merged prefix S (every listed token with key >=
// Theta) is histogrammed first, so only its tokens down to the bucket that
// holds the top-k / nucleus boundary are sorted.
__global__ void __launch_bounds__(kThreads)
tp_merge_kernel(const u64* __restrict__ blocks, int world, const Params* __restrict__ params,
                Decision* __restrict__ out) {
  __shared__ Shared s;
  const Params p = *params;
  const int per_rank = tp_candidates(world);
  const int stride = kTpHeaderWords + per_rank;
  bool full = per_rank == 0;
  u64 positive = 0, total = 0, theta = 0;
  for (int r = 0; r < world && !full; ++r) {
    const u64* h = blocks + static_cast<std::size_t>(r) * stride;
    if (h[tp_magic] != kTpMagic || h[tp_flags] != 0 ||
        h[tp_listed] > static_cast<u64>(per_rank)) {
      full = true;
      break;
    }
    positive += h[tp_listed] + h[tp_rest_count];
    total += h[tp_mass];
    const u64 bound = h[tp_rest_count] == 0 ? static_cast<u64>(math::min_key) : h[tp_theta];
    theta = bound > theta ? bound : theta;
  }
  Decision d{};
  d.token = -1;
  d.path = 2;
  d.positive = positive;
  d.total_mass = total;
  if (full || !(p.mode == 1 && p.temperature > 0.0F)) {
    if (threadIdx.x == 0) *out = d;
    return;
  }
  // Level-1 histogram (count, mass) of S.
  clear_histogram(s);
  __syncthreads();
  for (int r = 0; r < world; ++r) {
    const u64* h = blocks + static_cast<std::size_t>(r) * stride;
    const unsigned listed = static_cast<unsigned>(h[tp_listed]);
    for (unsigned first = 0; first < listed; first += kThreads) {
      const unsigned j = first + threadIdx.x;
      const unsigned key = j < listed ? ~static_cast<unsigned>(h[kTpHeaderWords + j] >> 32) : 0U;
      const bool valid = j < listed && key >= theta;
      histogram_add(s, valid, valid ? (key - math::min_key) >> level_shift(1) : 0U,
                    valid ? math::key_mass(key) : 0);
    }
  }
  __syncthreads();
  u64 count = 0, mass = 0;
  for (int b = static_cast<int>(threadIdx.x); b < kBuckets; b += kThreads) {
    count += s.u.hist.count[b];
    mass += s.u.hist.mass[b];
  }
  const u64 n = block_sum(count, s), prefix = block_sum(mass, s);
  const bool top_k = p.top_k != 0 && p.top_k < positive;
  const std::uint32_t p24 = math::top_p_24(p.top_p);
  d.listed = static_cast<std::uint32_t>(n);
  u64 tau = top_k ? 0 : math::nucleus_threshold(p24, total);
  if ((top_k && p.top_k > n) || (!top_k && (n == 0 || prefix < tau))) {
    if (!top_k && tau == total) {
      // The nucleus is every positive token: the owner of u scans its shard.
      const u64 u = math::draw(p.seed, p.position, total);
      u64 below = 0;
      int owner = 0;
      for (int r = 0; r < world; ++r) {
        const u64 rank_mass = blocks[static_cast<std::size_t>(r) * stride + tp_mass];
        owner = r;
        if (u < below + rank_mass) break;
        below += rank_mass;
      }
      d.path = 1;
      d.owner = static_cast<std::uint32_t>(owner);
      d.offset = u - below;
      d.kept_mass = total;
      d.threshold = tau;
      d.nucleus_mass = total;
      d.draw = u;
    }
    if (threadIdx.x == 0) *out = d;
    return;
  }
  // Resolved: the K-th token (top-k) or the nucleus boundary lies in S. The
  // tokens of S with key >= the lower bound of its bucket are an exact prefix
  // of the order that contains the nucleus; sort only those.
  u64 above_count = 0, above_mass = 0;
  const unsigned bucket = find_bucket(s, !top_k, top_k ? static_cast<u64>(p.top_k) : tau,
                                      above_count, above_mass);
  const u64 lo_bound = static_cast<u64>(math::min_key) +
                       (static_cast<u64>(bucket) << level_shift(1));
  const u64 lo = lo_bound > theta ? lo_bound : theta;
  if (threadIdx.x == 0) s.ncand = 0;
  __syncthreads();
  const unsigned lane = lane_id();
  for (int r = 0; r < world; ++r) {
    const u64* h = blocks + static_cast<std::size_t>(r) * stride;
    const unsigned listed = static_cast<unsigned>(h[tp_listed]);
    for (unsigned first = 0; first < listed; first += kThreads) {
      const unsigned j = first + threadIdx.x;
      const u64 entry = j < listed ? h[kTpHeaderWords + j] : 0ULL;
      const unsigned key = ~static_cast<unsigned>(entry >> 32);
      const bool hit = j < listed && key >= lo;
      const unsigned mask = __ballot_sync(0xffffffffU, hit);
      if (mask == 0) continue;
      unsigned slot = 0;
      if (lane == static_cast<unsigned>(__ffs(mask) - 1)) slot = atomicAdd(&s.ncand, __popc(mask));
      slot = __shfl_sync(0xffffffffU, slot, __ffs(mask) - 1);
      if (hit) s.u.cand[slot + __popc(mask & ((1U << lane) - 1U))] = entry;
    }
  }
  __syncthreads();
  const unsigned sorted = s.ncand;
  sort_candidates(s, sorted);
  u64 kept = total;
  if (top_k) {
    const Boundary k = resolve_sorted(s, sorted, false, p.top_k, 0, 0);
    kept = k.mass_before + math::key_mass(k.key);
    tau = math::nucleus_threshold(p24, kept);
  }
  d.kept_mass = kept;
  d.threshold = tau;
  // The nucleus: the first `nucleus_count` sorted tokens.
  const Boundary b = resolve_sorted(s, sorted, true, tau, 0, 0);
  const u64 nucleus = b.mass_before + math::key_mass(b.key);
  const u64 u = math::draw(p.seed, p.position, nucleus);
  const unsigned nucleus_count = static_cast<unsigned>(b.count_before) + 1;
  // Id order over the nucleus: (id << 32) | key, ascending.
  for (unsigned j = threadIdx.x; j < sorted; j += kThreads) {
    const u64 e = s.u.cand[j];
    s.u.cand[j] = j < nucleus_count ? (static_cast<u64>(static_cast<unsigned>(e)) << 32) |
                                          ~static_cast<unsigned>(e >> 32)
                                    : ~0ULL;
  }
  __syncthreads();
  sort_candidates(s, nucleus_count);
  const unsigned first = kPerThread * threadIdx.x;
  u64 masses[kPerThread];
  u64 sum = 0;
  for (unsigned t = 0; t < kPerThread; ++t) {
    masses[t] = first + t < nucleus_count
                    ? math::key_mass(static_cast<unsigned>(s.u.cand[first + t]))
                    : 0;
    sum += masses[t];
  }
  u64 before = block_scan(sum, s) - sum;
  if (threadIdx.x == 0) s.found = 0xffffffffU;
  __syncthreads();
  for (unsigned t = 0; t < kPerThread; ++t) {
    if (first + t >= nucleus_count) break;
    if (before <= u && u < before + masses[t])
      s.found = static_cast<unsigned>(s.u.cand[first + t] >> 32);
    before += masses[t];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    d.path = 0;
    d.token = s.found == 0xffffffffU ? -1 : static_cast<std::int64_t>(s.found);
    d.nucleus_mass = nucleus;
    d.draw = u;
    d.boundary_key = b.key;
    d.boundary_id = b.id;
    d.nucleus_count = nucleus_count;
    *out = d;
  }
}

// Owner scan (the owner's shard keys are still in its workspace).
__global__ void tp_scan_setup_kernel(const Decision* __restrict__ d, int rank, Workspace w,
                                     long long* __restrict__ slot) {
  Control& c = *w.control;
  *slot = -1;
  c.done = d->path == 1 && d->owner == static_cast<std::uint32_t>(rank) ? 0U : 1U;
  c.boundary = Boundary{0U, 0U, 0ULL, 0ULL};  // every positive key is a member
  c.draw = d->offset;
  c.flags = 0;
  c.ticket[4] = 0;
}

__global__ void tp_scan_fix_kernel(const Decision* __restrict__ d, int rank, int base,
                                   long long* __restrict__ slot) {
  if (d->path == 1 && d->owner == static_cast<std::uint32_t>(rank) && *slot >= 0) *slot += base;
}

__global__ void tp_finish_kernel(const long long* __restrict__ slots, Decision* __restrict__ d) {
  if (d->path == 1) d->token = slots[d->owner];
}

struct TpWorkspace {
  TpState* state;
  Workspace w;
};

TpWorkspace carve_tp(void* base, int count) {
  return {static_cast<TpState*>(base),
          carve(static_cast<unsigned char*>(base) + tp_state_bytes, count)};
}

// Logits layout of the last V4 lm_head launch (see the header).
std::atomic<int> lm_head_layout{0};
std::atomic<int> lm_head_shard_offset{0};
std::atomic<int> lm_head_shard_count{0};

}  // namespace

extern "C" std::size_t mirage_deepseek_v4_sampler_workspace_bytes(int vocab) {
  if (vocab <= 0) return 0;
  return reset_bytes + align256(static_cast<std::size_t>(vocab) * sizeof(unsigned)) +
         align256(static_cast<std::size_t>(vocab) * sizeof(u64));
}

extern "C" int mirage_deepseek_v4_sample(const void* logits, int vocab, const void* params,
                                         void* workspace, void* token, void* trace,
                                         void* stream) {
  if (!logits || vocab <= 0 || vocab > (1 << 24) || !params || !workspace || !token ||
      reinterpret_cast<std::uintptr_t>(workspace) % 256 != 0)
    return static_cast<int>(cudaErrorInvalidValue);
  const auto s = static_cast<cudaStream_t>(stream);
  const auto* x = static_cast<const float*>(logits);
  const auto* p = static_cast<const Params*>(params);
  auto* t = static_cast<long long*>(token);
  auto* r = static_cast<Trace*>(trace);
  const Workspace w = carve(workspace, vocab);
  cudaError_t status = cudaMemsetAsync(workspace, 0, reset_bytes, s);
  if (status != cudaSuccess) return static_cast<int>(status);
  argmax_kernel<<<kGrid, kThreads, 0, s>>>(x, vocab, p, w, t, r);
  keys_kernel<<<kGrid, kThreads, 0, s>>>(x, vocab, p, w);
  gather_kernel<<<kGrid, kThreads, 0, s>>>(vocab, p, w, 1);
  gather_kernel<<<kGrid, kThreads, 0, s>>>(vocab, p, w, 2);
  draw_kernel<<<kGrid, kThreads, 0, s>>>(vocab, w, t, r);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mirage_deepseek_v4_sample_shard_exchange(
    const void* logits, int vocab, int shard_offset, int shard_count, void* gathered,
    mirage::backends::deepseek_v4_ffn::SamplerAllGather gather, void* gather_opaque,
    const void* params, void* workspace, void* token, void* trace, void* stream) {
  if (!logits || !gathered || !gather || vocab <= 0 || shard_count <= 0 ||
      vocab % shard_count != 0 || shard_offset < 0 || shard_offset + shard_count > vocab)
    return static_cast<int>(cudaErrorInvalidValue);
  if (!gather(gather_opaque, static_cast<const float*>(logits) + shard_offset, gathered,
              static_cast<std::size_t>(shard_count), stream))
    return static_cast<int>(cudaErrorLaunchFailure);
  return mirage_deepseek_v4_sample(gathered, vocab, params, workspace, token, trace, stream);
}

extern "C" int mirage_deepseek_v4_sample_lm_head(
    const void* logits, int vocab, void* gathered,
    mirage::backends::deepseek_v4_ffn::SamplerAllGather gather, void* gather_opaque,
    const void* params, void* workspace, void* token, void* trace, void* stream) {
  int offset = 0, count = 0;
  const int layout = mirage_deepseek_v4_lm_head_layout(&offset, &count);
  if (layout == 1)
    return mirage_deepseek_v4_sample(logits, vocab, params, workspace, token, trace, stream);
  if (layout != 2) return static_cast<int>(cudaErrorInvalidValue);
  return mirage_deepseek_v4_sample_shard_exchange(logits, vocab, offset, count, gathered, gather,
                                                  gather_opaque, params, workspace, token, trace,
                                                  stream);
}

// Called by the V4 lm_head node whenever it is launched or captured.
extern "C" void mirage_deepseek_v4_record_lm_head_layout(int layout, int shard_offset,
                                                         int shard_count) {
  lm_head_shard_offset.store(shard_offset, std::memory_order_relaxed);
  lm_head_shard_count.store(shard_count, std::memory_order_relaxed);
  lm_head_layout.store(layout, std::memory_order_release);
}

extern "C" int mirage_deepseek_v4_lm_head_layout(int* shard_offset, int* shard_count) {
  const int layout = lm_head_layout.load(std::memory_order_acquire);
  if (shard_offset) *shard_offset = lm_head_shard_offset.load(std::memory_order_relaxed);
  if (shard_count) *shard_count = lm_head_shard_count.load(std::memory_order_relaxed);
  return layout;
}

// ---- TP candidate exchange (M7b) ----
extern "C" int mirage_deepseek_v4_sampler_tp_candidates(int world) { return tp_candidates(world); }

extern "C" std::size_t mirage_deepseek_v4_sampler_tp_block_bytes(int world) {
  const int per_rank = tp_candidates(world);
  return per_rank == 0 ? 0 : static_cast<std::size_t>(kTpHeaderWords + per_rank) * sizeof(u64);
}

extern "C" std::size_t mirage_deepseek_v4_sampler_tp_workspace_bytes(int shard_count) {
  return shard_count <= 0 ? 0
                          : tp_state_bytes + mirage_deepseek_v4_sampler_workspace_bytes(shard_count);
}

extern "C" int mirage_deepseek_v4_sample_tp_local(const void* logits, int shard_offset,
                                                  int shard_count, int rank, int world,
                                                  const void* params, void* workspace,
                                                  void* send_block, void* stream) {
  // The header [0, 2 * world) must not overlap the shard; ids must fit 32 bits.
  if (!logits || shard_count <= 0 || tp_candidates(world) == 0 || world < 2 || rank < 0 ||
      rank >= world || shard_offset < 2 * world ||
      static_cast<long long>(shard_count) * world > (1LL << 31) || !params || !workspace ||
      !send_block || reinterpret_cast<std::uintptr_t>(workspace) % 256 != 0 ||
      reinterpret_cast<std::uintptr_t>(send_block) % 8 != 0)
    return static_cast<int>(cudaErrorInvalidValue);
  const auto s = static_cast<cudaStream_t>(stream);
  const TpWorkspace t = carve_tp(workspace, shard_count);
  cudaError_t status = cudaMemsetAsync(workspace, 0, tp_state_bytes + reset_bytes, s);
  if (status != cudaSuccess) return static_cast<int>(status);
  auto* block = static_cast<u64*>(send_block);
  tp_keys_kernel<<<kGrid, kThreads, 0, s>>>(static_cast<const float*>(logits), shard_offset,
                                            shard_count, rank, world,
                                            static_cast<const Params*>(params), t.state, t.w,
                                            block);
  tp_compact_kernel<<<kGrid, kThreads, 0, s>>>(shard_count, rank, t.state, t.w, block);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mirage_deepseek_v4_sample_tp_merge(const void* recv_blocks, int world,
                                                  const void* params, void* decision,
                                                  void* stream) {
  if (!recv_blocks || tp_candidates(world) == 0 || !params || !decision ||
      reinterpret_cast<std::uintptr_t>(recv_blocks) % 8 != 0)
    return static_cast<int>(cudaErrorInvalidValue);
  tp_merge_kernel<<<1, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const u64*>(recv_blocks), world, static_cast<const Params*>(params),
      static_cast<Decision*>(decision));
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mirage_deepseek_v4_sample_tp_scan(const void* decision, int shard_offset,
                                                 int shard_count, int rank, void* workspace,
                                                 void* token_slot, void* stream) {
  if (!decision || shard_count <= 0 || shard_offset < 0 || rank < 0 || !workspace ||
      !token_slot || reinterpret_cast<std::uintptr_t>(workspace) % 256 != 0)
    return static_cast<int>(cudaErrorInvalidValue);
  const auto s = static_cast<cudaStream_t>(stream);
  const TpWorkspace t = carve_tp(workspace, shard_count);
  const auto* d = static_cast<const Decision*>(decision);
  auto* slot = static_cast<long long*>(token_slot);
  tp_scan_setup_kernel<<<1, 1, 0, s>>>(d, rank, t.w, slot);
  draw_kernel<<<kGrid, kThreads, 0, s>>>(shard_count, t.w, slot, nullptr);
  tp_scan_fix_kernel<<<1, 1, 0, s>>>(d, rank, rank * shard_count, slot);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mirage_deepseek_v4_sample_tp_finish(const void* recv_slots, void* decision,
                                                   void* stream) {
  if (!recv_slots || !decision) return static_cast<int>(cudaErrorInvalidValue);
  tp_finish_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const long long*>(recv_slots), static_cast<Decision*>(decision));
  return static_cast<int>(cudaGetLastError());
}
