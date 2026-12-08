// GLM fast prefill phase 2a, gate K2a (one GPU): mirage_glm53_mhc_pre_norm_chunk -- the mHC pre-block over a whole
// prefill chunk in two launches -- equals the 16-row path it replaces (mirage_glm53_mhc_pre_norm_rows once per
// sub-span of <= 16 rows, the last one shorter), byte for byte, with MIRAGE_GLM53_MHC_ONCE on (production) and off:
// post [C][4] and comb [C][16] FP32, normed [C][h] BF16 and the partials scratch [C][64][25] FP32 (the intermediate).
// The two paths' outputs start from different stale bytes, so a row either path leaves unwritten differs.
// Chunk sizes on and off the 4-row group and 16-row sub-span boundaries up to 4,096 (CMD_TOKENS' largest command
// that the gates run), four data kinds, h = 4096 (GLM: one k per thread) and h = 1000 (threads past the width).
// Fast prefill phase 3 K1 (MIRAGE_GLM53_MHC_TREE; docs/plans/glm-prefill-phase3.md section 13, P3.2 step 3, gate
// K-mhc): every case runs the chunk entry with the switch at 0 and at 1 (mirage_glm53_set_mhc_tree; the 16-row path is
// unchanged), both against the 16-row path. Every case whose C is not a multiple of 4 (its last 4-row group has dead
// rows) runs three more times per switch value with the streams' rows [C, 4 ceil(C / 4) + 4) filled with NaN, Inf or
// random bits and every output extended by one 4-row group pre-filled with a pattern: the outputs equal the unpoisoned
// run's byte for byte and the extension is unchanged. Section 3: rows with NaN / Inf / subnormal BF16 values among
// normal rows, both switch values against the 16-row path (the schedule's premise: NaN results are canonical). Its data
// puts that premise to the hardware: in every NaN / Inf row (every third), warps whose two NaNs of different payloads
// meet in one sum (at lanes differing in bit 4, and in bit 0, in both orders), a NaN beside +Inf and -Inf, and +Inf
// beside -Inf; each such warp is its CTA's only non-finite one in that row, so its sums reach the partials unmasked (the
// other rows stay finite). A host-side check of the data (every class at every row residue mod 4 the case's NaN / Inf
// rows hold, and at all four over section 3) runs before the GPU cases and fails the test if any class is missing.
// The first line reports what MIRAGE_GLM53_MHC_TREE reads as (unset: 0; window A runs the test unset and at 1).
//   mhc_chunk_test [--quick]      last line "mhc_chunk_test: PASS|FAIL"
//   mhc_chunk_test --data         section 3's data check alone, on the host (no CUDA call): "mhc_chunk_test --data:
//                                 PASS|FAIL"
//   mhc_chunk_test --bench        K1-bench: cudaEvent medians of the chunk entry's partial launch, mhc_pre_partial and
//                                 mhc_pre_partial_t interleaved in one run at C = 1,024 and 4,096 (h = 4096): new / old
//                                 per C and r, the larger; the two kernels' partials compared too. Last line
//                                 "mhc_chunk_test --bench: DONE|FAIL"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "mirage/backends/glm53_flash/mhc.h"

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

namespace {

constexpr int kCtas = 64, kPart = 25;  // mhc.cu's kPreCtas and the 25 partial sums per (row, CTA)
int failures = 0;

uint16_t bf16_bits(float f) {  // round to nearest even (finite inputs only)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

struct Data {
  std::vector<uint16_t> streams, fn, norm_w;
  std::vector<float> base, scale;
};

// Section 3's designated warps (kind 4, the NaN / Inf rows r % 3 == 0 only, so the other rows keep finite outputs):
// in row r, pattern p (0 .. 5) sits in CTA (6 r + p) mod (4 h / 256) -- six
// distinct CTAs of 256 k, each wholly inside the width at h = 4096 and 1000 -- in its warp (r + p) mod 8; lane = k % 32.
// No other non-finite value lies in those CTAs in that row. The patterns (NaN payloads P, Q; the lanes move with r):
//   0 / 1: P and Q at lanes a and a + 16 (they meet at the first level), P on the lower lane / Q on the lower lane;
//   2 / 3: P and Q at lanes 2 c and 2 c + 1 (they meet at the root), in both orders;
//   4: a NaN at lane b, +Inf at b ^ 1, -Inf at b ^ 16;  5: +Inf at e and e ^ 17, -Inf at e ^ 1 and e ^ 16 (no NaN).
constexpr uint16_t kNanP = 0x7fc1, kNanQ = 0xffc3, kInfP = 0x7f80, kInfN = 0xff80;
constexpr int kPatterns = 6;
int designated_cta(int r, int p, int h) { return (6 * r + p) % (4 * h / 256); }

void put_pattern(uint16_t* row, int r, int p, int h) {
  uint16_t* w = row + 256 * designated_cta(r, p, h) + 32 * ((r + p) % 8);
  const int a = (3 + 5 * r) % 16, b = (8 + 5 * r) % 32, e = (12 + 7 * r) % 32;
  switch (p) {
    case 0: w[a] = kNanP; w[a + 16] = kNanQ; break;
    case 1: w[a] = kNanQ; w[a + 16] = kNanP; break;
    case 2: w[2 * a] = kNanP; w[2 * a + 1] = kNanQ; break;
    case 3: w[2 * a] = kNanQ; w[2 * a + 1] = kNanP; break;
    case 4: w[b] = kNanP; w[b ^ 1] = kInfP; w[b ^ 16] = kInfN; break;
    default: w[e] = kInfP; w[e ^ 1] = kInfN; w[e ^ 16] = kInfN; w[e ^ 17] = kInfP; break;
  }
}

// kind 0: N(0, 1) streams; 1: magnitudes 1e2 (the normalization's range); 2: a third of the elements +0 / -0 and a
// row of zeros; 3: per-stream scales 1 / 4 / 16 / 64 (the streams' real spread); 4 (section 3 only): N(0, 1) rows
// among which every third row holds NaN / Inf bit patterns (sparse: at most one per 32-k warp, and the designated
// warps above) and every third subnormal BF16 values and signed zeros
Data make(int kind, int rows, int h, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> n01(0.0f, 1.0f);
  Data d;
  d.streams.resize(static_cast<size_t>(rows) * 4 * h);
  for (size_t i = 0; i < d.streams.size(); ++i) {
    float v = n01(g);
    if (kind == 1) v *= 100.0f;
    if (kind == 2 && i % 3 == 0) v = (i % 2) ? -0.0f : 0.0f;
    if (kind == 3) v *= static_cast<float>(1 << (2 * ((i / h) % 4)));
    d.streams[i] = bf16_bits(v);
  }
  if (kind == 2 && rows > 1)
    for (int k = 0; k < 4 * h; ++k) d.streams[static_cast<size_t>(rows / 2) * 4 * h + k] = 0;
  if (kind == 4) {
    static const uint16_t nonfinite[] = {0x7fc0, 0xffc0, 0x7fc1, 0x7f81, 0xffff, 0x7f80, 0xff80};
    static const uint16_t tiny[] = {0x0001, 0x8001, 0x007f, 0x807f, 0x0040, 0x0000, 0x8000, 0x0080};
    for (int r = 0; r < rows; ++r) {
      uint16_t* row = d.streams.data() + static_cast<size_t>(r) * 4 * h;
      for (int k = 0; k < 4 * h; ++k) {
        bool designated = false;  // the designated CTAs hold no other non-finite value
        for (int p = 0; p < kPatterns; ++p) designated = designated || k / 256 == designated_cta(r, p, h);
        if (r % 3 == 0 && (k * 7 + r) % 61 == 0 && !designated) row[k] = nonfinite[(k + r) % 7];
        if (r % 3 == 1 && (k + r) % 5 == 0) row[k] = tiny[(k / 5 + r) % 8];
      }
      if (r % 3 == 0)
        for (int p = 0; p < kPatterns; ++p) put_pattern(row, r, p, h);
    }
  }
  d.fn.resize(static_cast<size_t>(24) * 4 * h);
  for (auto& v : d.fn) v = bf16_bits(0.02f * n01(g));
  d.norm_w.resize(h);
  for (auto& v : d.norm_w) v = bf16_bits(1.0f + 0.1f * n01(g));
  d.base.resize(24);
  for (auto& v : d.base) v = 0.5f * n01(g);
  d.scale = {1.0f + 0.1f * n01(g), 1.0f + 0.1f * n01(g), 1.0f + 0.1f * n01(g)};
  return d;
}

// Section 3's data check (host only): for each (row, CTA) whose non-finite values all lie in one 32-k warp, that warp's
// class (as put_pattern makes them, or -1), counted per row residue r % 4 (the transposed schedule picks the lane that
// keeps a node by the row's index in its 4-row group, so its operand order against the butterfly's differs by row);
// true iff every class occurs at every residue that the case's NaN / Inf rows (r % 3 == 0) hold. The counts add into
// total[][] (the caller requires all four residues over section 3).
bool is_nan(uint16_t b) { return (b & 0x7f80) == 0x7f80 && (b & 0x7f) != 0; }
bool is_inf(uint16_t b) { return (b & 0x7fff) == 0x7f80; }

int warp_class(const uint16_t* w, int lanes) {
  std::vector<int> nf;
  bool nan = false, pinf = false, ninf = false;
  for (int l = 0; l < lanes; ++l) {
    if (!is_nan(w[l]) && !is_inf(w[l])) continue;
    nf.push_back(l);
    nan = nan || is_nan(w[l]);
    pinf = pinf || w[l] == kInfP;
    ninf = ninf || w[l] == kInfN;
  }
  if (nf.size() == 2 && is_nan(w[nf[0]]) && is_nan(w[nf[1]]) && w[nf[0]] != w[nf[1]]) {
    const int lo = nf[0], hi = nf[1];
    if (hi == lo + 16 && lo < 16) return w[lo] < w[hi] ? 0 : 1;
    if (hi == lo + 1 && lo % 2 == 0) return w[lo] < w[hi] ? 2 : 3;
    return -1;
  }
  if (nan && pinf && ninf) return 4;
  if (!nan && pinf && ninf) return 5;
  return -1;
}

bool data_covered(const Data& d, int rows, int h, const char* what, long long total[kPatterns][4]) {
  static const char* const names[kPatterns] = {"NaN payloads at l / l ^ 16 (lower lane's below)",
                                               "NaN payloads at l / l ^ 16 (lower lane's above)",
                                               "NaN payloads at l / l ^ 1 (lower lane's below)",
                                               "NaN payloads at l / l ^ 1 (lower lane's above)", "NaN beside +Inf and -Inf",
                                               "+Inf beside -Inf"};
  long long n[kPatterns][4] = {};
  const int width = 4 * h;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c * 256 < width; ++c) {
      int only = -1, warps = 0;
      for (int w = 0; w < 8 && c * 256 + w * 32 < width; ++w) {
        const uint16_t* x = d.streams.data() + static_cast<size_t>(r) * width + c * 256 + w * 32;
        const int lanes = std::min(32, width - (c * 256 + w * 32));
        bool any = false;
        for (int l = 0; l < lanes; ++l) any = any || is_nan(x[l]) || is_inf(x[l]);
        if (any) {
          ++warps;
          only = w;
        }
      }
      if (warps != 1) continue;
      const int off = c * 256 + only * 32;
      const int k = warp_class(d.streams.data() + static_cast<size_t>(r) * width + off, std::min(32, width - off));
      if (k >= 0) ++n[k][r % 4];
    }
  bool ok = true;
  for (int k = 0; k < kPatterns; ++k)
    for (int q = 0; q < 4; ++q) {
      total[k][q] += n[k][q];
      bool held = false;  // a NaN / Inf row of this residue exists in the case
      for (int r = 0; r < rows && !held; r += 3) held = r % 4 == q;
      if (held && n[k][q] == 0) {
        if (ok) std::printf("FAIL %s rows %d h %d: section 3's data lacks a class:", what, rows, h);
        std::printf(" [%s, rows = %d mod 4]", names[k], q);
        ok = false;
      }
    }
  if (!ok) std::printf("\n");
  return ok;
}

bool all_residues(const long long total[kPatterns][4], const char* what) {  // over section 3's cases
  bool ok = true;
  for (int k = 0; k < kPatterns; ++k)
    for (int q = 0; q < 4; ++q) ok = ok && total[k][q] > 0;
  if (!ok) std::printf("FAIL %s: section 3's data lacks a class at some row residue mod 4 over its cases\n", what);
  return ok;
}

// Section 3's cases: (rows, h)
std::vector<std::pair<int, int>> section3_cases(bool quick) {
  std::vector<std::pair<int, int>> v;
  for (int rows : quick ? std::vector<int>{17} : std::vector<int>{5, 17, 100, 1029})
    for (int h : {4096, 1000})
      if (h == 4096 || rows <= 100) v.push_back({rows, h});
  return v;
}

void* dev(size_t bytes) {
  void* p = nullptr;
  CK(cudaMalloc(&p, bytes));
  return p;
}

struct Out {
  float *post, *comb, *part;
  void* normed;
};

// [rows + ext] rows of each output; rows [rows, rows + ext) (the poisoned cases' extension) pre-filled with ext_fill
Out alloc_out(int rows, int h, int fill, int ext = 0, int ext_fill = 0) {
  Out o;
  const size_t n = static_cast<size_t>(rows) + ext;
  o.post = static_cast<float*>(dev(n * 4 * 4));
  o.comb = static_cast<float*>(dev(n * 16 * 4));
  o.part = static_cast<float*>(dev(n * kCtas * kPart * 4));
  o.normed = dev(n * h * 2);
  CK(cudaMemset(o.post, fill, n * 4 * 4));
  CK(cudaMemset(o.comb, fill, n * 16 * 4));
  CK(cudaMemset(o.part, fill, n * kCtas * kPart * 4));
  CK(cudaMemset(o.normed, fill, n * h * 2));
  if (ext > 0) {
    CK(cudaMemset(o.post + static_cast<size_t>(rows) * 4, ext_fill, static_cast<size_t>(ext) * 4 * 4));
    CK(cudaMemset(o.comb + static_cast<size_t>(rows) * 16, ext_fill, static_cast<size_t>(ext) * 16 * 4));
    CK(cudaMemset(o.part + static_cast<size_t>(rows) * kCtas * kPart, ext_fill,
                  static_cast<size_t>(ext) * kCtas * kPart * 4));
    CK(cudaMemset(static_cast<uint16_t*>(o.normed) + static_cast<size_t>(rows) * h, ext_fill,
                  static_cast<size_t>(ext) * h * 2));
  }
  return o;
}

void free_out(Out& o) {
  CK(cudaFree(o.post));
  CK(cudaFree(o.comb));
  CK(cudaFree(o.part));
  CK(cudaFree(o.normed));
}

bool same(const void* a, const void* b, size_t bytes, const char* what, int rows, int h, int kind, int once,
          int tree = -1) {
  std::vector<unsigned char> x(bytes), y(bytes);
  CK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
  if (std::memcmp(x.data(), y.data(), bytes) == 0) return true;
  size_t i = 0;
  while (i < bytes && x[i] == y[i]) ++i;
  std::printf("FAIL rows %d h %d kind %d once %d tree %d: %s differs (first byte %zu of %zu)\n", rows, h, kind, once,
              tree, what, i, bytes);
  ++failures;
  return false;
}

// every byte of a device region equals `fill` (a poisoned case's extension)
bool untouched(const void* a, size_t bytes, int fill, const char* what, int rows, int h, int kind, int tree,
               int poison) {
  std::vector<unsigned char> x(bytes);
  CK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < bytes; ++i)
    if (x[i] != static_cast<unsigned char>(fill)) {
      std::printf("FAIL rows %d h %d kind %d tree %d poison %d: the %s extension changed (byte %zu of %zu)\n", rows, h,
                  kind, tree, poison, what, i, bytes);
      ++failures;
      return false;
    }
  return true;
}

long long poisoned_runs = 0;

// one case: the 16-row path (ONCE on / off) vs the chunk entry (MHC_TREE 0 and 1) on the same inputs; C % 4 != 0:
// the chunk entry again on poisoned dead rows, each switch value, against its unpoisoned run
long long run_case(int rows, int h, int kind, unsigned seed, cudaStream_t s) {
  const Data d = make(kind, rows, h, seed);
  auto* streams = static_cast<uint16_t*>(dev(d.streams.size() * 2));
  auto* fn = dev(d.fn.size() * 2);
  auto* norm_w = dev(d.norm_w.size() * 2);
  auto* base = static_cast<float*>(dev(24 * 4));
  auto* scale = static_cast<float*>(dev(3 * 4));
  CK(cudaMemcpy(streams, d.streams.data(), d.streams.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(fn, d.fn.data(), d.fn.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(norm_w, d.norm_w.data(), d.norm_w.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(base, d.base.data(), 24 * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(scale, d.scale.data(), 3 * 4, cudaMemcpyHostToDevice));
  const float rms_eps = 1e-5f, hc_eps = 1e-6f, norm_eps = 1e-5f;
  const int iters = 20;  // the model's hc_sinkhorn_iters
  Out chs[2];
  for (int tree = 0; tree < 2; ++tree) {
    mirage_glm53_set_mhc_tree(tree);
    chs[tree] = alloc_out(rows, h, 0x77);
    CK(mirage_glm53_mhc_pre_norm_chunk(streams, rows, h, fn, base, scale, rms_eps, hc_eps, iters, norm_w, norm_eps,
                                       chs[tree].part, chs[tree].post, chs[tree].comb, chs[tree].normed, s));
  }
  mirage_glm53_set_mhc_tree(0);
  CK(cudaStreamSynchronize(s));
  long long compared = 0;
  for (int once = 1; once >= 0; --once) {
    mirage_glm53_set_mhc_once(once);
    Out rf = alloc_out(rows, h, 0x5a);
    for (int off = 0; off < rows; off += 16) {
      const int R = rows - off < 16 ? rows - off : 16;
      CK(mirage_glm53_mhc_pre_norm_rows(streams + static_cast<size_t>(off) * 4 * h, R, h, fn, base, scale, rms_eps,
                                        hc_eps, iters, norm_w, norm_eps, rf.part + static_cast<size_t>(off) * kCtas * kPart,
                                        rf.post + static_cast<size_t>(off) * 4, rf.comb + static_cast<size_t>(off) * 16,
                                        static_cast<uint16_t*>(rf.normed) + static_cast<size_t>(off) * h, nullptr, s));
    }
    CK(cudaStreamSynchronize(s));
    for (int tree = 0; tree < 2; ++tree) {
      const Out& ch = chs[tree];
      same(rf.post, ch.post, static_cast<size_t>(rows) * 4 * 4, "post", rows, h, kind, once, tree);
      same(rf.comb, ch.comb, static_cast<size_t>(rows) * 16 * 4, "comb", rows, h, kind, once, tree);
      same(rf.normed, ch.normed, static_cast<size_t>(rows) * h * 2, "normed", rows, h, kind, once, tree);
      same(rf.part, ch.part, static_cast<size_t>(rows) * kCtas * kPart * 4, "partials", rows, h, kind, once, tree);
      compared += rows;
    }
    free_out(rf);
  }
  mirage_glm53_set_mhc_once(1);
  if (rows % 4 != 0) {  // dead rows in the last 4-row group: poisoned, never read, never written
    const int ext = 4, end = 4 * ((rows + 3) / 4) + 4, fill = 0x3c;
    std::vector<uint16_t> ps(static_cast<size_t>(end) * 4 * h);
    std::copy(d.streams.begin(), d.streams.end(), ps.begin());
    std::mt19937 g(seed ^ 0x9e3779b9u);
    auto* pstreams = static_cast<uint16_t*>(dev(ps.size() * 2));
    for (int poison = 0; poison < 3; ++poison) {  // NaN, Inf, random bits
      for (size_t i = static_cast<size_t>(rows) * 4 * h; i < ps.size(); ++i)
        ps[i] = poison == 0 ? static_cast<uint16_t>(i % 2 ? 0x7fc1 : 0xffff)
              : poison == 1 ? static_cast<uint16_t>(i % 2 ? 0x7f80 : 0xff80)
                            : static_cast<uint16_t>(g());
      CK(cudaMemcpy(pstreams, ps.data(), ps.size() * 2, cudaMemcpyHostToDevice));
      for (int tree = 0; tree < 2; ++tree) {
        mirage_glm53_set_mhc_tree(tree);
        Out po = alloc_out(rows, h, 0x77, ext, fill);
        CK(mirage_glm53_mhc_pre_norm_chunk(pstreams, rows, h, fn, base, scale, rms_eps, hc_eps, iters, norm_w,
                                           norm_eps, po.part, po.post, po.comb, po.normed, s));
        CK(cudaStreamSynchronize(s));
        const Out& ch = chs[tree];
        const int before = failures;
        same(po.post, ch.post, static_cast<size_t>(rows) * 4 * 4, "poisoned post", rows, h, kind, poison, tree);
        same(po.comb, ch.comb, static_cast<size_t>(rows) * 16 * 4, "poisoned comb", rows, h, kind, poison, tree);
        same(po.normed, ch.normed, static_cast<size_t>(rows) * h * 2, "poisoned normed", rows, h, kind, poison, tree);
        same(po.part, ch.part, static_cast<size_t>(rows) * kCtas * kPart * 4, "poisoned partials", rows, h, kind,
             poison, tree);
        untouched(po.post + static_cast<size_t>(rows) * 4, static_cast<size_t>(ext) * 4 * 4, fill, "post", rows, h,
                  kind, tree, poison);
        untouched(po.comb + static_cast<size_t>(rows) * 16, static_cast<size_t>(ext) * 16 * 4, fill, "comb", rows, h,
                  kind, tree, poison);
        untouched(po.part + static_cast<size_t>(rows) * kCtas * kPart, static_cast<size_t>(ext) * kCtas * kPart * 4,
                  fill, "partials", rows, h, kind, tree, poison);
        untouched(static_cast<uint16_t*>(po.normed) + static_cast<size_t>(rows) * h, static_cast<size_t>(ext) * h * 2,
                  fill, "normed", rows, h, kind, tree, poison);
        if (failures != before)
          std::printf("  (the poisoned run above: dead rows [%d, %d) filled with %s; \"once\" is the poison index)\n",
                      rows, end, poison == 0 ? "NaN" : poison == 1 ? "Inf" : "random bits");
        ++poisoned_runs;
        free_out(po);
      }
    }
    mirage_glm53_set_mhc_tree(0);
    CK(cudaFree(pstreams));
  }
  free_out(chs[0]);
  free_out(chs[1]);
  CK(cudaFree(streams));
  CK(cudaFree(fn));
  CK(cudaFree(norm_w));
  CK(cudaFree(base));
  CK(cudaFree(scale));
  return compared;
}

// K1-bench: the chunk entry's partial launch alone, both kernels interleaved (the order alternates per pair), one
// event pair per launch, medians over kPairs pairs at C = 1,024 and 4,096 (h = 4096, kind 0's data)
int bench(cudaStream_t s) {
  constexpr int kPairs = 51, kWarm = 3, h = 4096;
  const int cmax = 4096;
  const Data d = make(0, cmax, h, 4242u);
  auto* streams = dev(d.streams.size() * 2);
  auto* fn = dev(d.fn.size() * 2);
  CK(cudaMemcpy(streams, d.streams.data(), d.streams.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(fn, d.fn.data(), d.fn.size() * 2, cudaMemcpyHostToDevice));
  const size_t pbytes = static_cast<size_t>(cmax) * kCtas * kPart * 4;
  float* part[2] = {static_cast<float*>(dev(pbytes)), static_cast<float*>(dev(pbytes))};
  cudaEvent_t ev[2][2];
  for (auto& e : ev)
    for (auto& x : e) CK(cudaEventCreate(&x));
  double r = 0.0;
  bool equal = true;
  for (int C : {1024, 4096}) {
    CK(cudaMemset(part[0], 0x77, pbytes));
    CK(cudaMemset(part[1], 0x5a, pbytes));
    for (int w = 0; w < kWarm; ++w)
      for (int tree = 0; tree < 2; ++tree)
        CK(mirage_glm53_mhc_pre_partial_chunk(streams, C, h, fn, part[tree], tree, s));
    CK(cudaStreamSynchronize(s));
    std::vector<float> ms[2];
    for (int k = 0; k < kPairs; ++k)
      for (int q = 0; q < 2; ++q) {
        const int tree = (k + q) % 2;  // mhc_pre_partial first on even pairs, mhc_pre_partial_t first on odd ones
        CK(cudaEventRecord(ev[tree][0], s));
        CK(mirage_glm53_mhc_pre_partial_chunk(streams, C, h, fn, part[tree], tree, s));
        CK(cudaEventRecord(ev[tree][1], s));
        CK(cudaEventSynchronize(ev[tree][1]));
        float t = 0.0f;
        CK(cudaEventElapsedTime(&t, ev[tree][0], ev[tree][1]));
        ms[tree].push_back(t);
      }
    const size_t bytes = static_cast<size_t>(C) * kCtas * kPart * 4;
    std::vector<unsigned char> a(bytes), b(bytes);
    CK(cudaMemcpy(a.data(), part[0], bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), part[1], bytes, cudaMemcpyDeviceToHost));
    const bool eq = std::memcmp(a.data(), b.data(), bytes) == 0;
    equal = equal && eq;
    double med[2], lo[2], hi[2];
    for (int tree = 0; tree < 2; ++tree) {
      std::vector<float> v = ms[tree];
      std::sort(v.begin(), v.end());
      med[tree] = v[v.size() / 2];
      lo[tree] = v[v.size() / 10];
      hi[tree] = v[v.size() - 1 - v.size() / 10];
    }
    const double ratio = med[1] / med[0];
    r = std::max(r, ratio);
    std::printf("K1-bench C=%d: mhc_pre_partial median %.4f ms (p10 %.4f, p90 %.4f; %.4f ms per 1,024 rows), "
                "mhc_pre_partial_t median %.4f ms (p10 %.4f, p90 %.4f; %.4f ms per 1,024 rows), new/old %.4f "
                "(%d pairs); partials equal: %s\n", C, med[0], lo[0], hi[0], med[0] * 1024.0 / C, med[1], lo[1],
                hi[1], med[1] * 1024.0 / C, ratio, kPairs, eq ? "yes" : "NO");
  }
  std::printf("K1-bench: r = %.4f (the larger new/old; window A: K1's arms stop if r > 0.70, r <= 0.51 confirms the "
              "counted premise; t = r x 2.192 ms = %.3f ms per sublayer per 1,024 rows)\n", r, r * 2.192);
  for (auto& e : ev)
    for (auto& x : e) CK(cudaEventDestroy(x));
  CK(cudaFree(part[0]));
  CK(cudaFree(part[1]));
  CK(cudaFree(streams));
  CK(cudaFree(fn));
  std::printf("mhc_chunk_test --bench: %s\n", equal ? "DONE" : "FAIL (the kernels' partials differ)");
  return equal ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  const bool bench_mode = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
  if (argc > 1 && std::strcmp(argv[1], "--data") == 0) {  // section 3's data check alone: host only, no CUDA call
    bool ok = true;
    int n = 0;
    long long total[kPatterns][4] = {};
    for (const auto& [rows, h] : section3_cases(false)) {
      ok = data_covered(make(4, rows, h, 777u * static_cast<unsigned>(rows) + h), rows, h, "--data", total) && ok;
      ++n;
    }
    ok = all_residues(total, "--data") && ok;
    std::printf("section 3's data: %d cases, every class (two NaN payloads at lanes differing in bit 4 and in bit 0, "
                "both orders; a NaN beside +Inf and -Inf; +Inf beside -Inf) at every row residue mod 4: %s\n", n,
                ok ? "yes" : "NO");
    std::printf("mhc_chunk_test --data: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  {  // the switch reader before any setter: MIRAGE_GLM53_MHC_TREE as the engine reads it
    const char* v = std::getenv("MIRAGE_GLM53_MHC_TREE");
    const int want = v && v[0] == '1' ? 1 : 0, got = mirage_glm53_mhc_tree();
    std::printf("MIRAGE_GLM53_MHC_TREE=%s reads as %d%s\n", v ? v : "(unset)", got, got == want ? "" : " (WRONG)");
    if (got != want) ++failures;
  }
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  if (bench_mode) {
    const int rc = bench(s);
    CK(cudaStreamDestroy(s));
    return failures == 0 ? rc : 1;
  }
  // 1. the chunk entry == the 16-row path
  const std::vector<int> rows_list = quick ? std::vector<int>{1, 5, 16, 17, 100}
                                           : std::vector<int>{1, 2, 3, 4, 5, 15, 16, 17, 31, 33, 64, 100, 1023, 1024, 1029,
                                                              4096};
  long long cases = 0, rows_compared = 0;
  for (int h : {4096, 1000}) {
    for (int rows : rows_list) {
      if (h != 4096 && rows > 1029) continue;
      for (int kind = 0; kind < 4; ++kind) {
        rows_compared += run_case(rows, h, kind, 1000u * static_cast<unsigned>(rows) + 17u * kind + h, s);
        ++cases;
      }
    }
  }
  std::printf("1 chunk entry (MHC_TREE 0 and 1) == the 16-row path (MHC_ONCE on and off): %lld cases, %lld rows "
              "compared; %lld poisoned runs (dead rows NaN / Inf / random bits: outputs == the unpoisoned run's, "
              "extensions unchanged); %d failures\n", cases, rows_compared, poisoned_runs, failures);
  // 2. the entry's argument checks: h past the one-k-per-thread width and rows <= 0 are refused
  {
    const int before = failures;
    if (mirage_glm53_mhc_pre_norm_chunk(nullptr, 16, 4097, nullptr, nullptr, nullptr, 1e-5f, 1e-6f, 20, nullptr, 1e-5f,
                                        nullptr, nullptr, nullptr, nullptr, s) != cudaErrorInvalidValue) {
      std::printf("FAIL: h 4097 accepted\n");
      ++failures;
    }
    if (mirage_glm53_mhc_pre_norm_chunk(nullptr, 0, 4096, nullptr, nullptr, nullptr, 1e-5f, 1e-6f, 20, nullptr, 1e-5f,
                                        nullptr, nullptr, nullptr, nullptr, s) != cudaErrorInvalidValue) {
      std::printf("FAIL: rows 0 accepted\n");
      ++failures;
    }
    if (mirage_glm53_mhc_pre_partial_chunk(nullptr, 16, 4097, nullptr, nullptr, 1, s) != cudaErrorInvalidValue) {
      std::printf("FAIL: the partial entry accepted h 4097\n");
      ++failures;
    }
    (void)cudaGetLastError();
    std::printf("2 argument checks: %d failures\n", failures - before);
  }
  {  // 3. NaN / Inf / subnormal rows (kind 4) among normal rows: both switch values == the 16-row path
    const int before = failures;
    long long n3 = 0;
    long long total[kPatterns][4] = {};
    for (const auto& [rows, h] : section3_cases(quick)) {
      const unsigned seed = 777u * static_cast<unsigned>(rows) + h;
      if (!data_covered(make(4, rows, h, seed), rows, h, "section 3", total)) ++failures;  // the data tests the premise
      n3 += run_case(rows, h, 4, seed, s);
    }
    if (!all_residues(total, "section 3")) ++failures;
    std::printf("3 NaN / Inf / subnormal rows: chunk entry (MHC_TREE 0 and 1) == the 16-row path: %lld rows "
                "compared, %d failures\n", n3, failures - before);
  }
  CK(cudaStreamDestroy(s));
  std::printf("mhc_chunk_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
