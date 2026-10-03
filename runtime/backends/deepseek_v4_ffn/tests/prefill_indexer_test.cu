// Gate and benchmark of the prefill Indexer (src/prefill_indexer.cu) against
// M2's contract R-idx entries (src/indexer_score.cu), zero tolerance.
//
// Gate (default): for every case (chunk p0, M queries, `columns` Indexer rows,
// operand kind, forced ties) the new scorer, list and fused entries must equal
// byte for byte what the prefill layer runs today:
//   scores: mirage_v4_indexer_prefill_scorer (the whole [M][columns] buffer,
//           poisoned beforehand, so -inf fills and untouched bytes count too);
//   lists:  mirage_deepseek_v4_prefill_index_lists(legacy 0) (whole [M][640]
//           buffer), and the general form vs mirage_v4_indexer_list with -1
//           padding and lengths;
//   decode: a sample of queries through the one-query decode entries
//           (mirage_v4_indexer_scores + mirage_v4_indexer_list with the
//           histogram and the multi-CTA select scratch, as the Plugin runs them).
// c covers 1..32 (torch's bitonic network), 33..512 (all rows), > 512 (radix
// select) incl. 100, 512, 600, 8192, 32768; M in {1, 64, 2048}; operands:
// normal BF16, wide-exponent BF16, FP4 grid (serving: e2m1 x 2^e per 32-block),
// wide FP4 grid, coarse {-0.5, 0, 0.5} (dense ties), special (NaN/Inf/subnormal).
//
// --loops: the prefill layer's score_rows() row-block loop (blocks < M rows:
// 1006 at 128K, 3615 + 481 at 32K M = 4096, 991 at 128K M = 4096, 128 at 1M
// capacity), every block's scores and the whole list buffer vs M2, and two
// M = 4096 chunks in one call.  --bench: p0 = 32K and 128K, M = 2048 and 4096
// (+ the 1M loop): old (M2 scorer + list) vs new (scorer + list, fused), median
// of 7.  --peak: BF16 mma.sync throughput.  The exhaustive instruction checks
// (cvt.rn.bf16x2, max.NaN.bf16x2 relu) run with --gate.
// Usage: prefill_indexer_test [--gate] [--loops] [--bench] [--peak] [--quick]
#include "../src/prefill_indexer.cuh"
#include "../src/prefill_layer.hpp"
#include "mirage/backends/deepseek_v4_ffn/indexer_score.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

struct Buffer {
  void* data{};
  std::size_t bytes{};
  explicit Buffer(std::size_t n) : bytes(n) { check(cudaMalloc(&data, n ? n : 16), "cudaMalloc"); }
  ~Buffer() { if (data) cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T> T* as() const { return static_cast<T*>(data); }
  template <class T> std::vector<T> download(std::size_t count) const {
    std::vector<T> v(count);
    check(cudaMemcpy(v.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
  }
};

// ------------------------------------------------------------ operands
enum Kind { kNormal = 0, kWide, kFp4, kFp4Wide, kCoarse, kSpecial, kKinds };
const char* kind_name(int kind) {
  static const char* names[] = {"normal", "wide", "fp4", "fp4wide", "coarse", "special"};
  return names[kind];
}

__device__ __host__ inline std::uint64_t mix64(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
__device__ inline float normalish(std::uint64_t z) {
  const float u = static_cast<float>((z >> 40) & 0xffffff) * 0x1p-24F;
  const float v = static_cast<float>((z >> 16) & 0xffffff) * 0x1p-24F;
  return (u + v - 1.0F) * 2.4F;
}
// Rows of 128 values (query heads or Indexer keys).
__global__ void fill_rows(__nv_bfloat16* out, long long rows, std::uint64_t seed, int kind) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * 128) return;
  const long long row = i / 128;
  const int block = static_cast<int>(i % 128) / 32;
  const std::uint64_t z = mix64(seed ^ (static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL));
  const std::uint64_t zb = mix64(seed ^ (static_cast<std::uint64_t>(row * 4 + block) * 0xd1b54a32d192ed03ULL) ^ 0x5555ULL);
  const float grid[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
  const float sign = (z >> 3) & 1 ? -1.0F : 1.0F;
  float x = 0.0F;
  switch (kind) {
    case kNormal: x = normalish(z); break;
    case kWide: x = ldexpf(normalish(z), static_cast<int>((z >> 5) % 41) - 20); break;
    case kFp4: x = grid[z & 7] * sign * ldexpf(1.0F, static_cast<int>(zb % 6) - 4); break;
    case kFp4Wide: x = grid[z & 7] * sign * ldexpf(1.0F, static_cast<int>(zb % 24) - 12); break;
    case kCoarse: x = static_cast<float>(static_cast<int>(z % 3) - 1) * 0.5F; break;
    default: {  // special
      const int r = static_cast<int>((z >> 8) % 4096);
      x = normalish(z);
      if (r == 0) x = __int_as_float(0x7fc00000);
      else if (r == 1) x = __int_as_float(0x7f800000);
      else if (r == 2) x = __int_as_float(0xff800000);
      else if (r < 16) x = ldexpf(normalish(z), -130);
      else if (r < 24) x = 0.0F;
      else if (r < 32) x = -0.0F;
    }
  }
  out[i] = __float2bfloat16_rn(x);
}
// weights_proj output [queries][64].
__global__ void fill_weights(__nv_bfloat16* out, long long n, std::uint64_t seed, int kind) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::uint64_t z = mix64(seed ^ (static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL));
  float x = normalish(z);
  if (kind == kCoarse) x = 1.0F;
  if (kind == kSpecial && i / 64 == 5 && i % 64 == 7) x = __int_as_float(0x7fc00000);  // query 5: NaN scores
  out[i] = __float2bfloat16_rn(x);
}
// Forced ties: row t (t >= 8, t % 7 == 1) = row t - 5.
__global__ void duplicate_rows(__nv_bfloat16* keys, int rows) {
  for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
    if (r < 8 || r % 7 != 1) continue;
    keys[static_cast<std::size_t>(r) * 128 + threadIdx.x] = keys[static_cast<std::size_t>(r - 5) * 128 + threadIdx.x];
  }
}

void fill(Buffer& q, Buffer& w, Buffer& keys, int m, int columns, int kind, bool ties, std::uint64_t seed) {
  const long long qrows = static_cast<long long>(m) * 64;
  fill_rows<<<static_cast<unsigned>((qrows * 128 + 255) / 256), 256>>>(q.as<__nv_bfloat16>(), qrows, seed * 3 + 1, kind);
  fill_weights<<<static_cast<unsigned>((qrows + 255) / 256), 256>>>(w.as<__nv_bfloat16>(), qrows, seed * 5 + 2, kind);
  fill_rows<<<static_cast<unsigned>((static_cast<long long>(columns) * 128 + 255) / 256), 256>>>(
      keys.as<__nv_bfloat16>(), columns, seed * 7 + 3, kind);
  check(cudaGetLastError(), "fill");
  // (a source row r - 5 is never itself a duplicate: (r - 5) % 7 == 3)
  if (ties) duplicate_rows<<<1, 128>>>(keys.as<__nv_bfloat16>(), columns);
  check(cudaGetLastError(), "ties");
  // The fills run on the legacy stream, the entries under test on a
  // non-blocking stream: finish the operands before anyone reads them.
  check(cudaDeviceSynchronize(), "fill sync");
}

// ------------------------------------------- instruction substitutions
// The epilogue differs from M2's per-element code in two instructions only:
// (1) two logits / products are rounded by one cvt.rn.bf16x2.f32 instead of two
//     cvt.rn.bf16.f32; (2) relu is max.NaN.bf16x2(x, +0) on the rounded logit
//     instead of torch_relu on its float (M2: x > 0 ? x : (x != x ? x : +0)).
// Both are checked exhaustively: every f32 bit pattern in both halves, every
// bf16 bit pattern. (2) may return -0 for x <= 0, which cannot change a score:
// every head-sum partial starts as +0 + x.
__device__ inline bool bf16_is_nan(unsigned bits) { return (bits & 0x7f80U) == 0x7f80U && (bits & 0x7fU) != 0U; }
__global__ void check_pack(unsigned long long* bad) {
  for (unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < (1ULL << 32);
       i += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
    const unsigned u = static_cast<unsigned>(i), v = u * 2654435761U + 0x9e3779b9U;
    const float x = __uint_as_float(u), y = __uint_as_float(v);
    unsigned short sx, sy;
    unsigned packed;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(sx) : "f"(x));
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(sy) : "f"(y));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(x), "f"(y));
    const unsigned hi = packed >> 16, lo = packed & 0xffffU;
    const bool ok_hi = bf16_is_nan(sx) ? bf16_is_nan(hi) : hi == sx;
    const bool ok_lo = bf16_is_nan(sy) ? bf16_is_nan(lo) : lo == sy;
    if (!ok_hi || !ok_lo) atomicAdd(bad, 1ULL);
  }
}
__global__ void check_relu(unsigned long long* bad) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= 65536U) return;
  const unsigned y = (x * 40503U + 12345U) & 0xffffU;
  unsigned r;
  asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(x | (y << 16)), "r"(0U));
  const auto expect = [](unsigned in, unsigned out) {
    const float f = __uint_as_float(in << 16);
    if (f != f) return bf16_is_nan(out);            // NaN stays NaN
    if (f > 0.0F) return out == in;                  // positive (incl. subnormal) unchanged
    return out == 0x0000U || out == 0x8000U;         // everything else -> a zero
  };
  if (!expect(x, r & 0xffffU) || !expect(y, r >> 16)) atomicAdd(bad, 1ULL);
}
bool check_instructions() {
  Buffer bad(16);
  check(cudaMemset(bad.data, 0, 16), "zero");
  check_pack<<<48 * 32, 256>>>(bad.as<unsigned long long>());
  check_relu<<<256, 256>>>(bad.as<unsigned long long>() + 1);
  check(cudaDeviceSynchronize(), "instruction checks");
  const auto v = bad.download<unsigned long long>(2);
  std::printf("instructions: cvt.rn.bf16x2.f32 == 2 x cvt.rn.bf16.f32 over all 2^32 f32 patterns: mismatched=%llu\n",
              v[0]);
  std::printf("instructions: max.NaN.bf16x2(x, 0) == torch relu (zero sign free) over all 2^16 bf16 patterns: "
              "mismatched=%llu\n", v[1]);
  return v[0] == 0 && v[1] == 0;
}

// ------------------------------------------------------------------ gate
struct Totals {
  unsigned long long compared = 0, mismatched = 0;
  void add(unsigned long long c, unsigned long long m) { compared += c; mismatched += m; }
};
Totals scores_scorer, scores_fused, scores_split, lists_new, lists_fused, lists_split, lists_general,
    lengths_general, decode_scores, decode_lists, weights_kept;

template <class T> unsigned long long count_diff(const std::vector<T>& a, const std::vector<T>& b) {
  unsigned long long d = 0;
  for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
  return d;
}

struct Case {
  int p0, m, columns, kind;
  bool ties;
};

bool run_case(const Case& cs, cudaStream_t stream, bool verbose) {
  const int m = cs.m, columns = cs.columns, width = 640, general = 768, pad = 700;
  Buffer q(static_cast<std::size_t>(m) * 64 * 128 * 2), w(static_cast<std::size_t>(m) * 64 * 2),
      keys(static_cast<std::size_t>(columns) * 256);
  fill(q, w, keys, m, columns, cs.kind, cs.ties, static_cast<std::uint64_t>(cs.p0) * 1315423911ULL + m * 31 + cs.kind);
  const auto w_before = w.download<std::uint16_t>(static_cast<std::size_t>(m) * 64);
  const std::size_t score_elems = static_cast<std::size_t>(m) * columns;
  Buffer s_old(score_elems * 2), s_new(score_elems * 2), s_fused(score_elems * 2), s_split(score_elems * 2);
  Buffer l_old(static_cast<std::size_t>(m) * width * 4), l_new(static_cast<std::size_t>(m) * width * 4),
      l_fused(static_cast<std::size_t>(m) * width * 4), l_split(static_cast<std::size_t>(m) * width * 4);
  Buffer scratch(mirage_v4_prefill_indexer_fused_scratch_bytes(m));
  check(cudaMemsetAsync(scratch.data, 0xa5, scratch.bytes, stream), "dirty scratch");
  Buffer g_old(static_cast<std::size_t>(m) * general * 4), g_new(static_cast<std::size_t>(m) * general * 4),
      n_old(static_cast<std::size_t>(m) * 4), n_new(static_cast<std::size_t>(m) * 4);
  for (Buffer* b : {&s_old, &s_new, &s_fused, &s_split, &l_old, &l_new, &l_fused, &l_split, &g_old, &g_new, &n_old,
                    &n_new})
    check(cudaMemsetAsync(b->data, 0x5a, b->bytes, stream), "poison");
  const int row0 = 128 + m;
  // Today's prefill path (M2's entries).
  check(mirage_v4_indexer_prefill_scorer(nullptr, q.data, w.data, keys.data, s_old.data, columns, columns, cs.p0, m,
                                         stream), "M2 scorer");
  check(mirage_deepseek_v4_prefill_index_lists(s_old.data, columns, columns, cs.p0, m, l_old.data, width, row0, 0,
                                               stream), "M2 prefill lists");
  check(mirage_v4_indexer_list(s_old.data, columns, nullptr, m, columns, nullptr, cs.p0, g_old.data, general,
                               n_old.data, pad, nullptr, stream), "M2 list");
  check(mirage_v4_prefill_indexer_list_ex(s_old.data, columns, m, columns, cs.p0, g_new.data, general, n_new.data,
                                          pad, 128, stream), "new general list");
  check(cudaStreamSynchronize(stream), "gate run");
  unsigned long long bad = 0, d;
  const auto so = s_old.download<std::uint16_t>(score_elems);
  const auto lo = l_old.download<int>(static_cast<std::size_t>(m) * width);
  // New entries: the drop-in scorer, the drop-in list (on M2's scores), the
  // fused entry without and with the split-key scratch.
  check(mirage_v4_prefill_indexer_scorer(nullptr, q.data, w.data, keys.data, s_new.data, columns, columns, cs.p0, m,
                                         stream), "new scorer");
  check(mirage_v4_prefill_indexer_lists(s_old.data, columns, columns, cs.p0, m, l_new.data, width, row0, 0, stream),
        "new lists");
  check(mirage_v4_prefill_indexer_fused(q.data, w.data, keys.data, columns, cs.p0, m, s_fused.data, columns,
                                        l_fused.data, width, row0, nullptr, stream), "fused");
  check(mirage_v4_prefill_indexer_fused(q.data, w.data, keys.data, columns, cs.p0, m, s_split.data, columns,
                                        l_split.data, width, row0, scratch.data, stream), "fused split");
  check(cudaStreamSynchronize(stream), "gate run");
  {
    const auto sn = s_new.download<std::uint16_t>(score_elems);
    const auto ss = s_split.download<std::uint16_t>(score_elems);
    const auto ln = l_new.download<int>(static_cast<std::size_t>(m) * width);
    const auto ls = l_split.download<int>(static_cast<std::size_t>(m) * width);
    scores_scorer.add(score_elems, d = count_diff(so, sn)); bad += d;
    scores_split.add(score_elems, d = count_diff(so, ss)); bad += d;
    lists_new.add(lo.size(), d = count_diff(lo, ln)); bad += d;
    lists_split.add(lo.size(), d = count_diff(lo, ls)); bad += d;
  }
  const auto sf = s_fused.download<std::uint16_t>(score_elems);
  const auto lf = l_fused.download<int>(static_cast<std::size_t>(m) * width);
  scores_fused.add(score_elems, d = count_diff(so, sf)); bad += d;
  lists_fused.add(lo.size(), d = count_diff(lo, lf)); bad += d;
  const auto go = g_old.download<int>(static_cast<std::size_t>(m) * general);
  const auto gn = g_new.download<int>(static_cast<std::size_t>(m) * general);
  const auto no = n_old.download<int>(m), nn = n_new.download<int>(m);
  lists_general.add(go.size(), d = count_diff(go, gn)); bad += d;
  lengths_general.add(no.size(), d = count_diff(no, nn)); bad += d;
  weights_kept.add(w_before.size(), d = count_diff(w_before, w.download<std::uint16_t>(w_before.size()))); bad += d;

  // Decode sample: the one-query decode entries at each sampled position.
  {
    Buffer ds(static_cast<std::size_t>(columns) * 2), dl(width * 4), dn(4), hist(256 * 4),
        scratch(mirage_v4_indexer_list_scratch_bytes());
    std::vector<int> sample{0, m - 1};
    for (int i = 1; i < 7 && i < m - 1; ++i) sample.push_back(static_cast<int>(mix64(cs.p0 * 7 + i) % (m - 1)));
    for (const int r : sample) {
      const int p = cs.p0 + r;
      check(cudaMemsetAsync(ds.data, 0x5a, ds.bytes, stream), "poison");
      check(cudaMemsetAsync(dl.data, 0x5a, dl.bytes, stream), "poison");
      check(cudaMemsetAsync(hist.data, 0, hist.bytes, stream), "hist");
      check(mirage_v4_indexer_scores(q.as<char>() + static_cast<std::size_t>(r) * 16384, w.as<char>() + r * 128, 1,
                                     keys.data, columns, nullptr, p, ds.data, columns, columns, hist.data, stream),
            "decode scores");
      check(mirage_v4_indexer_list(ds.data, columns, hist.data, 1, columns, nullptr, p, dl.data, width, dn.data, 0,
                                   scratch.data, stream), "decode list");
      check(cudaStreamSynchronize(stream), "decode");
      const auto dsv = ds.download<std::uint16_t>(columns);
      const auto dlv = dl.download<int>(width);
      const int length = dn.download<int>(1)[0];
      const int k = length - (p == 0 ? 1 : 128);
      unsigned long long ds_bad = 0, dl_bad = 0;
      for (int t = 0; t < columns; ++t) ds_bad += dsv[t] != sf[static_cast<std::size_t>(r) * columns + t];
      for (int i = 0; i < 128; ++i) dl_bad += dlv[i] != lf[static_cast<std::size_t>(r) * width + i];
      for (int i = 0; i < k; ++i)
        dl_bad += dlv[128 + i] - 128 + row0 != lf[static_cast<std::size_t>(r) * width + 128 + i];
      decode_scores.add(columns, ds_bad);
      decode_lists.add(128 + k, dl_bad);
      bad += ds_bad + dl_bad;
    }
  }
  if (verbose || bad)
    std::printf("case p0=%d M=%d columns=%d %s%s: c=%d..%d mismatched=%llu\n", cs.p0, m, columns, kind_name(cs.kind),
                cs.ties ? "+ties" : "", std::min((cs.p0 + 1) / 4, columns), std::min((cs.p0 + m) / 4, columns), bad);
  return bad == 0;
}

// The prefill layer's Indexer loop (prefill_layer.cu): row blocks of
// score_rows(M, capacity) = min(M, 64 MiB / (2 capacity)) rows, one score
// buffer reused per block at stride compressed_total = (p0 + M) / 4, lists
// [M][640] at row0 = 128 + M. Old: M2 scorer + mirage_deepseek_v4_prefill_index_lists
// per block. New: (a) drop-in scorer + drop-in list, (b) fused with split
// scratch, (c) fused without scratch. Every block's scores and the whole list
// buffer (poisoned) are compared.
Totals loop_scores, loop_lists;
bool run_loop(int p0, int m, int capacity, int kind, bool ties, cudaStream_t stream) {
  const int columns = (p0 + m) / 4, width = 640, row0 = 128 + m;
  const int block = static_cast<int>(std::max<long long>(1, std::min<long long>(m, (64LL << 20) / (2LL * capacity))));
  Buffer q(static_cast<std::size_t>(m) * 16384), w(static_cast<std::size_t>(m) * 128),
      keys(static_cast<std::size_t>(columns) * 256);
  fill(q, w, keys, m, columns, kind, ties, 0x51ULL * p0 + m + kind);
  const std::size_t block_elems = static_cast<std::size_t>(block) * columns;
  Buffer s_old(block_elems * 2), s_new(block_elems * 2), s_fa(block_elems * 2), s_fb(block_elems * 2),
      scratch(mirage_v4_prefill_indexer_fused_scratch_bytes(block));
  Buffer l_old(static_cast<std::size_t>(m) * width * 4), l_new(static_cast<std::size_t>(m) * width * 4),
      l_fa(static_cast<std::size_t>(m) * width * 4), l_fb(static_cast<std::size_t>(m) * width * 4);
  for (Buffer* b : {&l_old, &l_new, &l_fa, &l_fb}) check(cudaMemsetAsync(b->data, 0x5a, b->bytes, stream), "poison");
  unsigned long long bad = 0, d;
  int blocks = 0;
  for (int r0 = 0; r0 < m; r0 += block, ++blocks) {
    const int n = std::min(block, m - r0);
    const char* qb = q.as<char>() + static_cast<std::size_t>(r0) * 16384;
    const char* wb = w.as<char>() + static_cast<std::size_t>(r0) * 128;
    const std::size_t lrow = static_cast<std::size_t>(r0) * width;
    for (Buffer* b : {&s_old, &s_new, &s_fa, &s_fb}) check(cudaMemsetAsync(b->data, 0x5a, b->bytes, stream), "poison");
    check(mirage_v4_indexer_prefill_scorer(nullptr, qb, const_cast<char*>(wb), keys.data, s_old.data, columns, columns,
                                           p0 + r0, n, stream), "loop M2 scorer");
    check(mirage_deepseek_v4_prefill_index_lists(s_old.data, columns, columns, p0 + r0, n, l_old.as<int>() + lrow,
                                                 width, row0, 0, stream), "loop M2 lists");
    check(mirage_v4_prefill_indexer_scorer(nullptr, qb, const_cast<char*>(wb), keys.data, s_new.data, columns, columns,
                                           p0 + r0, n, stream), "loop scorer");
    check(mirage_v4_prefill_indexer_lists(s_new.data, columns, columns, p0 + r0, n, l_new.as<int>() + lrow, width,
                                          row0, 0, stream), "loop lists");
    check(mirage_v4_prefill_indexer_fused(qb, wb, keys.data, columns, p0 + r0, n, s_fa.data, columns,
                                          l_fa.as<int>() + lrow, width, row0, scratch.data, stream), "loop fused");
    check(mirage_v4_prefill_indexer_fused(qb, wb, keys.data, columns, p0 + r0, n, s_fb.data, columns,
                                          l_fb.as<int>() + lrow, width, row0, nullptr, stream), "loop fused 1");
    check(cudaStreamSynchronize(stream), "loop");
    const auto so = s_old.download<std::uint16_t>(block_elems);
    for (Buffer* b : {&s_new, &s_fa, &s_fb}) {
      loop_scores.add(block_elems, d = count_diff(so, b->download<std::uint16_t>(block_elems)));
      bad += d;
    }
  }
  const auto lo = l_old.download<int>(static_cast<std::size_t>(m) * width);
  for (Buffer* b : {&l_new, &l_fa, &l_fb}) {
    loop_lists.add(lo.size(), d = count_diff(lo, b->download<int>(lo.size())));
    bad += d;
  }
  std::printf("loop p0=%d M=%d capacity=%d %s%s: %d blocks of <= %d rows, c=%d..%d, mismatched=%llu\n", p0, m, capacity,
              kind_name(kind), ties ? "+ties" : "", blocks, block, (p0 + 1) / 4, (p0 + m) / 4, bad);
  return bad == 0;
}

bool gate_loops(cudaStream_t stream) {
  struct Loop { int p0, m, kind; bool ties; int capacity; };
  const auto bench_capacity = [](int p0, int m) { return (p0 + m + 256) / 4 + 1; };  // prefill_attention_bench
  std::vector<Loop> loops = {
      {131072, 2048, kFp4, true, bench_capacity(131072, 2048)},     // blocks of 1006 rows
      {131072, 2048, kNormal, false, bench_capacity(131072, 2048)},
      {131072, 2048, kWide, true, bench_capacity(131072, 2048)},
      {32768, 4096, kFp4, true, bench_capacity(32768, 4096)},       // 3615 + 481
      {32768, 4096, kNormal, true, bench_capacity(32768, 4096)},
      {131072, 4096, kFp4, true, bench_capacity(131072, 4096)},     // blocks of 991 rows
      {0, 4096, kFp4, true, 131072 / 4},                            // 128K Plan at p0 = 0: c = 0..1024, 2 blocks
      {1046528, 2048, kFp4, true, 262144},                          // 1M Plan: 16 blocks of 128 rows
  };
  bool ok = true;
  for (const auto& l : loops) ok = run_loop(l.p0, l.m, l.capacity, l.kind, l.ties, stream) && ok;
  // One M = 4096 chunk in a single call (the whole-buffer comparison of run_case).
  ok = run_case({4 * 8192 - 4096, 4096, 8192, kFp4, true}, stream, true) && ok;
  ok = run_case({4 * 8192 - 4096, 4096, 8192, kNormal, false}, stream, true) && ok;
  const auto line = [](const char* what, const Totals& t) {
    std::printf("  %-58s compared=%llu mismatched=%llu\n", what, t.compared, t.mismatched);
  };
  std::printf("loops: %zu prefill loops + 2 M=4096 chunks\n", loops.size());
  line("loop scores: scorer / fused / fused 1-split == M2, per block", loop_scores);
  line("loop lists: lists / fused / fused 1-split == M2 (whole [M][640])", loop_lists);
  line("M=4096 chunks: scores new scorer == M2", scores_scorer);
  line("M=4096 chunks: scores fused (both) == M2", scores_fused);
  line("M=4096 chunks: lists new / fused / split == M2", lists_new);
  line("M=4096 chunks: decode sample scores + lists", decode_scores);
  std::printf("LOOPS %s\n", ok ? "PASS (0 mismatches)" : "FAIL");
  return ok;
}

bool gate(cudaStream_t stream, bool quick) {
  const bool instructions_ok = check_instructions();
  std::vector<Case> cases;
  const int kinds_all[] = {kNormal, kWide, kFp4, kFp4Wide, kCoarse, kSpecial};
  // M = 1: c = 1..32 (bitonic), 100, 512, 600, 8192, 32768 (p = 4c - 1, columns = c).
  std::vector<int> c1;
  for (int c = 1; c <= 32; ++c) c1.push_back(c);
  for (int c : {0, 100, 512, 513, 600, 8192, 32768}) c1.push_back(c);
  for (const int c : c1)
    for (const int kind : kinds_all) {
      if (quick && kind != kFp4 && kind != kWide) continue;
      const int p = c == 0 ? 2 : 4 * c - 1;
      cases.push_back({p, 1, std::max(c, 1), kind, true});
    }
  // M = 64: windows of 16 c values around each target.
  for (const int c : {16, 32, 100, 512, 600, 8192, 32768})
    for (const int kind : kinds_all) {
      if (quick && kind != kFp4 && kind != kNormal) continue;
      const int p0 = std::max(0, 4 * c - 64);
      cases.push_back({p0, 64, (p0 + 64) / 4, kind, kind != kNormal});
    }
  cases.push_back({0, 64, 16, kFp4, true});
  cases.push_back({5000, 64, 1100, kWide, true});  // columns < c: capacity clamp
  cases.push_back({5000, 64, 1100, kCoarse, true});
  // M = 2048: c = 0..512 (all small paths), 100..612, 7680..8192, 31744..32768.
  for (const int p0 : {0, 400, 4 * 8192 - 2048, 4 * 32768 - 2048})
    for (const int kind : kinds_all) {
      if (quick && kind != kFp4) continue;
      if (p0 > 4 * 8192 && (kind == kCoarse || kind == kFp4Wide)) continue;
      cases.push_back({p0, 2048, (p0 + 2048) / 4, kind, kind != kNormal});
    }
  cases.push_back({4 * 8192 - 2048, 2048, (4 * 8192) / 4, kNormal, false});
  cases.push_back({4 * 8192 - 2051, 2051, (4 * 8192) / 4, kFp4, true});  // M % 4 != 0, odd stride
  bool ok = instructions_ok;
  int failed = 0;
  for (const auto& cs : cases) {
    const bool pass = run_case(cs, stream, cs.m >= 2048);
    ok = ok && pass;
    failed += pass ? 0 : 1;
  }
  const auto line = [](const char* what, const Totals& t) {
    std::printf("  %-58s compared=%llu mismatched=%llu\n", what, t.compared, t.mismatched);
  };
  std::printf("gate: %zu cases, %d failed\n", cases.size(), failed);
  line("scores: new scorer == M2 prefill scorer (whole buffer)", scores_scorer);
  line("scores: fused == M2 prefill scorer (whole buffer)", scores_fused);
  line("lists: new lists == M2 prefill lists (whole buffer)", lists_new);
  line("lists: fused == M2 prefill lists (whole buffer)", lists_fused);
  line("scores: fused, split keys == M2 prefill scorer", scores_split);
  line("lists: fused, split keys == M2 prefill lists", lists_split);
  line("lists: general form == mirage_v4_indexer_list (pad 700)", lists_general);
  line("lengths: general form == mirage_v4_indexer_list", lengths_general);
  line("decode sample: scores == one-query decode scores", decode_scores);
  line("decode sample: lists == one-query decode list (multi-CTA)", decode_lists);
  line("weights not modified", weights_kept);
  std::printf("GATE %s\n", ok ? "PASS (0 mismatches)" : "FAIL");
  return ok;
}

// ----------------------------------------------------------------- bench
float time_ms(cudaStream_t stream, int reps, const std::function<void()>& body) {
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  for (int i = 0; i < 2; ++i) body();
  std::vector<float> samples;
  for (int r = 0; r < reps; ++r) {
    check(cudaEventRecord(start, stream), "record");
    body();
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    samples.push_back(ms);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

// One call of every kernel at p0 = 32K, M = 2048 (FP4 grid), for a profiler.
void profile_once(cudaStream_t stream) {
  const int m = 2048, p0 = 32768, columns = (p0 + m) / 4, width = 640, row0 = 128 + m;
  Buffer q(static_cast<std::size_t>(m) * 16384), w(static_cast<std::size_t>(m) * 128),
      keys(static_cast<std::size_t>(columns) * 256), s(static_cast<std::size_t>(m) * columns * 2),
      l(static_cast<std::size_t>(m) * width * 4), scratch(mirage_v4_prefill_indexer_fused_scratch_bytes(m));
  fill(q, w, keys, m, columns, kFp4, false, 777);
  check(mirage_v4_indexer_prefill_scorer(nullptr, q.data, w.data, keys.data, s.data, columns, columns, p0, m, stream),
        "old scorer");
  check(mirage_deepseek_v4_prefill_index_lists(s.data, columns, columns, p0, m, l.data, width, row0, 0, stream),
        "old lists");
  check(mirage_v4_prefill_indexer_lists(s.data, columns, columns, p0, m, l.data, width, row0, 0, stream),
        "new lists");
  check(mirage_v4_prefill_indexer_scorer(nullptr, q.data, w.data, keys.data, s.data, columns, columns, p0, m, stream),
        "new scorer");
  check(mirage_v4_prefill_indexer_fused(q.data, w.data, keys.data, columns, p0, m, s.data, columns, l.data, width,
                                        row0, scratch.data, stream), "fused");
  check(cudaStreamSynchronize(stream), "profile");
  std::printf("profile: one call each done\n");
}

// 1M positions (capacity 262144, as M2's long-context Plan): the prefill loop
// only (64 MiB score blocks = 128 rows), old scorer + lists vs fused.
void bench_1m(cudaStream_t stream, int reps) {
  const int m = 2048, capacity = 262144, p0 = 4 * capacity - m, columns = (p0 + m) / 4, width = 640, row0 = 128 + m;
  const int block = static_cast<int>(std::min<long long>(m, (64LL << 20) / (2LL * capacity)));
  Buffer q(static_cast<std::size_t>(m) * 16384), w(static_cast<std::size_t>(m) * 128),
      keys(static_cast<std::size_t>(columns) * 256), s_old(static_cast<std::size_t>(block) * columns * 2),
      s_new(static_cast<std::size_t>(block) * columns * 2), l_old(static_cast<std::size_t>(m) * width * 4),
      l_new(static_cast<std::size_t>(m) * width * 4), scratch(mirage_v4_prefill_indexer_fused_scratch_bytes(block));
  fill(q, w, keys, m, columns, kFp4, false, 4242);
  check(cudaDeviceSynchronize(), "fill");
  const float loop_old = time_ms(stream, reps, [&] {
    for (int r0 = 0; r0 < m; r0 += block) {
      const int n = std::min(block, m - r0);
      check(mirage_v4_indexer_prefill_scorer(nullptr, q.as<char>() + static_cast<std::size_t>(r0) * 16384,
                                             w.as<char>() + static_cast<std::size_t>(r0) * 128, keys.data, s_old.data,
                                             columns, columns, p0 + r0, n, stream), "1M scorer");
      check(mirage_deepseek_v4_prefill_index_lists(s_old.data, columns, columns, p0 + r0, n,
                                                   l_old.as<int>() + static_cast<std::size_t>(r0) * width, width, row0,
                                                   0, stream), "1M lists");
    }
  });
  const float loop_new = time_ms(stream, reps, [&] {
    for (int r0 = 0; r0 < m; r0 += block) {
      const int n = std::min(block, m - r0);
      check(mirage_v4_prefill_indexer_fused(q.as<char>() + static_cast<std::size_t>(r0) * 16384,
                                            w.as<char>() + static_cast<std::size_t>(r0) * 128, keys.data, columns,
                                            p0 + r0, n, s_new.data, columns,
                                            l_new.as<int>() + static_cast<std::size_t>(r0) * width, width, row0,
                                            scratch.data, stream), "1M fused");
    }
  });
  check(cudaDeviceSynchronize(), "1M");
  const unsigned long long diff = count_diff(l_old.download<int>(static_cast<std::size_t>(m) * width),
                                             l_new.download<int>(static_cast<std::size_t>(m) * width));
  double pairs = 0;
  for (int r = 0; r < m; ++r) pairs += std::min((p0 + r + 1) / 4, columns);
  std::printf("p0=%7d M=%4d fp4    prefill loop (blocks of %d rows, capacity %d): old %8.2f ms (%.2f us/token) new "
              "fused %8.2f ms (%.2f us/token, %.1f TFLOPS) speedup %.2fx | list diff %llu\n", p0, m, block, capacity,
              loop_old, loop_old * 1000.0 / m, loop_new, loop_new * 1000.0 / m, 2.0 * 64 * 128 * pairs / loop_new * 1e-9,
              loop_old / loop_new, diff);
}

void bench(cudaStream_t stream, int reps) {
  std::printf("bench (median of %d, one GPU): ms per call over M queries at p0 .. p0+M-1, c = (p+1)/4\n", reps);
  for (const int p0 : {32768, 131072})
    for (const int m : {2048, 4096})
      for (const int kind : {kFp4, kNormal}) {
        const int columns = (p0 + m) / 4, width = 640, row0 = 128 + m;
        Buffer q(static_cast<std::size_t>(m) * 16384), w(static_cast<std::size_t>(m) * 128),
            keys(static_cast<std::size_t>(columns) * 256), s_old(static_cast<std::size_t>(m) * columns * 2),
            s_new(static_cast<std::size_t>(m) * columns * 2), l_old(static_cast<std::size_t>(m) * width * 4),
            l_new(static_cast<std::size_t>(m) * width * 4), scratch(mirage_v4_prefill_indexer_fused_scratch_bytes(m));
        fill(q, w, keys, m, columns, kind, false, 99 + p0 + m);
        check(cudaDeviceSynchronize(), "fill");
        const float old_scorer = time_ms(stream, reps, [&] {
          check(mirage_v4_indexer_prefill_scorer(nullptr, q.data, w.data, keys.data, s_old.data, columns, columns, p0,
                                                 m, stream), "old scorer");
        });
        const float old_list = time_ms(stream, reps, [&] {
          check(mirage_deepseek_v4_prefill_index_lists(s_old.data, columns, columns, p0, m, l_old.data, width, row0,
                                                       0, stream), "old lists");
        });
        const float new_scorer = time_ms(stream, reps, [&] {
          check(mirage_v4_prefill_indexer_scorer(nullptr, q.data, w.data, keys.data, s_new.data, columns, columns, p0,
                                                 m, stream), "new scorer");
        });
        const float new_list = time_ms(stream, reps, [&] {
          check(mirage_v4_prefill_indexer_lists(s_new.data, columns, columns, p0, m, l_new.data, width, row0, 0,
                                                stream), "new lists");
        });
        const float fused = time_ms(stream, reps, [&] {
          check(mirage_v4_prefill_indexer_fused(q.data, w.data, keys.data, columns, p0, m, s_new.data, columns,
                                                l_new.data, width, row0, scratch.data, stream), "fused");
        });
        const float fused_one = time_ms(stream, reps, [&] {
          check(mirage_v4_prefill_indexer_fused(q.data, w.data, keys.data, columns, p0, m, s_new.data, columns,
                                                l_new.data, width, row0, nullptr, stream), "fused");
        });
        // The prefill layer's loop (prefill_layer.cu): row blocks of score_rows(M,
        // capacity) = 64 MiB / (2 capacity) rows, capacity as prefill_attention_bench
        // ((p0 + M + 256) / 4 + 1); scorer + lists per block (old) or fused (new).
        const int capacity = (p0 + m + 256) / 4 + 1;
        const int block = static_cast<int>(std::max<long long>(1, std::min<long long>(m, (64LL << 20) / (2LL * capacity))));
        const float loop_old = time_ms(stream, reps, [&] {
          for (int r0 = 0; r0 < m; r0 += block) {
            const int n = std::min(block, m - r0);
            check(mirage_v4_indexer_prefill_scorer(nullptr, q.as<char>() + static_cast<std::size_t>(r0) * 16384,
                                                   w.as<char>() + static_cast<std::size_t>(r0) * 128, keys.data,
                                                   s_old.data, columns, columns, p0 + r0, n, stream), "loop scorer");
            check(mirage_deepseek_v4_prefill_index_lists(s_old.data, columns, columns, p0 + r0, n,
                                                         l_old.as<int>() + static_cast<std::size_t>(r0) * width, width,
                                                         row0, 0, stream), "loop lists");
          }
        });
        const float loop_new = time_ms(stream, reps, [&] {
          for (int r0 = 0; r0 < m; r0 += block) {
            const int n = std::min(block, m - r0);
            check(mirage_v4_prefill_indexer_fused(q.as<char>() + static_cast<std::size_t>(r0) * 16384,
                                                  w.as<char>() + static_cast<std::size_t>(r0) * 128, keys.data,
                                                  columns, p0 + r0, n, s_new.data, columns,
                                                  l_new.as<int>() + static_cast<std::size_t>(r0) * width, width, row0,
                                                  scratch.data, stream), "loop fused");
          }
        });
        check(cudaDeviceSynchronize(), "bench");
        const auto a = l_old.download<int>(static_cast<std::size_t>(m) * width);
        const auto b = l_new.download<int>(static_cast<std::size_t>(m) * width);
        const unsigned long long diff = count_diff(a, b);
        std::printf("p0=%6d M=%4d %-6s PREFILL LOOP (blocks of %d rows): old %7.3f ms (%.3f us/token) -> new fused "
                    "%7.3f ms (%.3f us/token), speedup %.2fx\n",
                    p0, m, kind_name(kind), block, loop_old, loop_old * 1000.0 / m, loop_new, loop_new * 1000.0 / m,
                    loop_old / loop_new);
        double pairs = 0;
        for (int r = 0; r < m; ++r) pairs += std::min((p0 + r + 1) / 4, columns);
        const double flops = 2.0 * 64 * 128 * pairs;
        std::printf("p0=%6d M=%4d %-6s c=%d..%d | old scorer %7.3f ms (%5.1f TFLOPS) list %6.3f total %7.3f "
                    "(%.3f us/token) | new scorer %7.3f ms (%5.1f TFLOPS) list %6.3f total %7.3f | fused %7.3f ms "
                    "(%5.1f TFLOPS, %.3f us/token) speedup %.2fx (no split %7.3f) | scores %.1f MiB lists %.2f MiB | list diff %llu\n",
                    p0, m, kind_name(kind), (p0 + 1) / 4, (p0 + m) / 4, old_scorer, flops / old_scorer * 1e-9,
                    old_list, old_scorer + old_list, (old_scorer + old_list) * 1000.0 / m, new_scorer,
                    flops / new_scorer * 1e-9, new_list, new_scorer + new_list, fused, flops / fused * 1e-9,
                    fused * 1000.0 / m, (old_scorer + old_list) / fused, fused_one,
                    m * static_cast<double>(columns) * 2 / 1048576.0,
                    m * 640.0 * 4 / 1048576.0, diff);
      }
}

// --------------------------------------------------------- MMA peak
__global__ void mma_peak_bf16(float* out, int iterations, unsigned long long* clocks) {
  unsigned a[4], b[8][2];
  const unsigned seed = threadIdx.x * 2654435761U + blockIdx.x;
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = (seed >> i) & 0x3f803f80U;
#pragma unroll
  for (int n = 0; n < 8; ++n) b[n][0] = b[n][1] = (seed >> n) & 0x3f003f00U;
  float acc[8][4] = {};
  const unsigned long long t0 = clock64();
  for (int it = 0; it < iterations; ++it) {
#pragma unroll
    for (int n = 0; n < 8; ++n)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
          "{%0,%1,%2,%3};\n"
          : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
          : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[n][0]), "r"(b[n][1]));
  }
  const unsigned long long t1 = clock64();
  float s = 0;
#pragma unroll
  for (int n = 0; n < 8; ++n) s += acc[n][0] + acc[n][1] + acc[n][2] + acc[n][3];
  if (s == 1.2345F) out[0] = s;
  if (threadIdx.x == 0 && blockIdx.x == 0) *clocks = t1 - t0;
}

void peak(cudaStream_t stream) {
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, 0), "props");
  std::printf("device %s: %d SMs, smem/SM %zu, smem/block optin %zu, regs/SM %d, L2 %d B\n", prop.name,
              prop.multiProcessorCount, prop.sharedMemPerMultiprocessor, prop.sharedMemPerBlockOptin,
              prop.regsPerMultiprocessor, prop.l2CacheSize);
  Buffer out(16), clocks(8);
  const int iterations = 4096;
  for (const int warps_per_sm : {4, 8, 16}) {
    const int blocks = prop.multiProcessorCount * (warps_per_sm / 4);
    const float ms = time_ms(stream, 5, [&] {
      mma_peak_bf16<<<blocks, 128, 0, stream>>>(out.as<float>(), iterations, clocks.as<unsigned long long>());
    });
    const double flops = 2.0 * 16 * 8 * 16 * 8.0 * iterations * blocks * 4;
    const auto cyc = clocks.download<unsigned long long>(1)[0];
    std::printf("bf16 mma.sync m16n8k16 f32: %2d warps/SM: %.3f ms, %.1f TFLOPS, %.2f GHz (clock64 %llu cycles)\n",
                warps_per_sm, ms, flops / ms * 1e-9, cyc / (ms * 1e6), cyc);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool do_gate = false, do_bench = false, do_peak = false, quick = false, do_profile = false, do_loops = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--gate") do_gate = true;
    else if (arg == "--loops") do_loops = true;
    else if (arg == "--bench") do_bench = true;
    else if (arg == "--peak") do_peak = true;
    else if (arg == "--quick") quick = true;
    else if (arg == "--profile") do_profile = true;
    else {
      std::fprintf(stderr, "usage: prefill_indexer_test [--gate] [--loops] [--bench] [--peak] [--quick] [--profile]\n");
      return 2;
    }
  }
  if (!do_bench && !do_peak && !do_profile && !do_loops) do_gate = true;
  try {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    bool ok = true;
    if (do_peak) peak(stream);
    if (do_profile) profile_once(stream);
    if (do_gate) ok = gate(stream, quick) && ok;
    if (do_loops) ok = gate_loops(stream) && ok;
    if (do_bench) {
      bench(stream, 7);
      bench_1m(stream, 5);
    }
    cudaStreamDestroy(stream);
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAILED: %s\n", error.what());
    return 1;
  }
}
