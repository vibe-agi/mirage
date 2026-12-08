// Fast prefill phase 1, gate K: the exact-order indexer (cuda/indexer_exact.cu) == indexer.cu's
// indexer_select_rows (pool_scores + select_topk), bit for bit, one GPU, no model:
//   1. scores of every live row's live pools and the full top-k rows (index_topk + 3 entries), byte for byte, over
//      rows 1 .. 16, verify cutoffs (active), positions from 0 (no complete pool) through the k boundary (512 pools)
//      to 262,144 pools (a 1M context), max_pools (the grids' sizing) small and large, and data built to stress the
//      selection: random keys, duplicated keys (ties across the k-th boundary), many exactly-zero scores (+0 and -0,
//      relu'ed dots, mixed and all-negative head weights);
//   2. back-to-back calls on new data (the workspace's histograms restart at zero every call);
//   3. an independent host selection (sort by key desc, pool asc) on the reference scores: both kernels implement the
//      documented rule, not just each other;
//   4. a host contraction canary: this binary's host arithmetic must not fuse a * b + c (built with
//      -ffp-contract=off; aarch64 g++ fuses by default);
//   5. the selection alone on injected score rows the scorer cannot produce (+0 and -0 in one row, ties, one-ulp
//      neighbours, wide exponents, negatives only) == the host rule;
//   6. past-cutoff poisoning (fast prefill phase 3, P3.1's gate K-idx; docs/plans/glm-prefill-phase3.md section 13,
//      step 8): in 16-row calls at several positions, max_pools up to a 1M context's, every pool key at or past the
//      call's last cutoff (row 15's pools, min(max_pools, (pos + 16) / 4)) is filled with zeros, random bits or NaN /
//      Inf bits; the scores and top-k buffers equal the unpoisoned run's byte for byte, the calls running back to back
//      on one workspace after calls with other stale keys, in two orders. The row-owner indexer writes every
//      sub-span's pool keys before any selection, so a selection sees later sub-spans' keys past its cutoff where today
//      it sees stale ones: this is the kernel-level proof that no selection reads them.
// Every case also compares both kernels' whole score and top-k buffers (all 16 rows, both pre-filled alike), so a
// write outside the reference's footprint fails too.
// Prints one line per check and "idx_exact_test: PASS" / "idx_exact_test: FAIL"; exit code 0 only on PASS.
//   idx_exact_test [--quick]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "mirage/backends/glm53_flash/indexer.h"
#include "mirage/backends/glm53_flash/step.h"

#define CK(x)                                                                                           \
  do {                                                                                                  \
    const cudaError_t e_ = (x);                                                                         \
    if (e_ != cudaSuccess) {                                                                            \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));           \
      std::exit(2);                                                                                     \
    }                                                                                                   \
  } while (0)

namespace {

constexpr int kDim = 128, kHeads = 32, kTopk = 2048, kWidth = kTopk + 3;
int failures = 0;
std::mt19937_64 rng(0x5eedULL);

std::uint16_t bf16_bits(float f) {  // round to nearest even (finite inputs)
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffU + ((u >> 16) & 1U);
  return static_cast<std::uint16_t>(u >> 16);
}
float bf16_float(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
std::uint16_t rand_bf16(double scale) {
  std::normal_distribution<double> n(0.0, scale);
  return bf16_bits(static_cast<float>(n(rng)));
}
unsigned orderable(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}

// data kinds: 0 random, 1 duplicated keys (ties), 2 half the pools' keys point against every query (zero scores),
// 3 as 2 with every head weight negative (-0 scores), 4 tiny pools of identical keys only (all ties)
struct Data {
  std::vector<std::uint16_t> q, w, keys;
};
Data make(int kind, int rows, int pools_alloc) {
  Data d;
  d.q.resize(static_cast<size_t>(rows) * kHeads * kDim);
  d.w.resize(static_cast<size_t>(rows) * kHeads);
  d.keys.resize(static_cast<size_t>(pools_alloc) * kDim);
  for (auto& v : d.q) v = rand_bf16(0.5);
  for (auto& v : d.w) v = rand_bf16(1.0);
  for (auto& v : d.keys) v = rand_bf16(0.5);
  if (kind == 1) {  // every pool copies one of 37 random keys: equal scores in long runs
    for (int p = 37; p < pools_alloc; ++p)
      std::memcpy(&d.keys[static_cast<size_t>(p) * kDim], &d.keys[static_cast<size_t>(p % 37) * kDim], kDim * 2);
  }
  if (kind >= 2 && kind <= 3) {  // a positive direction for the queries; odd pools point against it
    std::vector<float> dir(kDim);
    for (auto& v : dir) v = std::fabs(bf16_float(rand_bf16(1.0))) + 0.01f;
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < kHeads; ++h)
        for (int i = 0; i < kDim; ++i)
          d.q[(static_cast<size_t>(r) * kHeads + h) * kDim + i] = bf16_bits(dir[i] * (0.5f + 0.01f * static_cast<float>((h + i) % 7)));
    for (int p = 0; p < pools_alloc; ++p)
      for (int i = 0; i < kDim; ++i)
        d.keys[static_cast<size_t>(p) * kDim + i] = bf16_bits((p % 2 ? -1.0f : 1.0f) * dir[i] * (0.25f + 0.001f * static_cast<float>(p % 101)));
    if (kind == 3)
      for (auto& v : d.w) v = bf16_bits(-std::fabs(bf16_float(v)) - 0.01f);
  }
  if (kind == 4)
    for (int p = 1; p < pools_alloc; ++p) std::memcpy(&d.keys[static_cast<size_t>(p) * kDim], &d.keys[0], kDim * 2);
  return d;
}

struct Dev {
  void *q = nullptr, *w = nullptr, *keys = nullptr, *ws = nullptr;
  int *state = nullptr, *active = nullptr;
  float *sc_ref = nullptr, *sc_new = nullptr;
  int *tk_ref = nullptr, *tk_new = nullptr;
  size_t ws_row = 0;
  int max_pools = 0;
};
Dev alloc(int max_pools) {
  Dev d;
  d.max_pools = max_pools;
  CK(cudaMalloc(&d.q, 16 * kHeads * kDim * 2));
  CK(cudaMalloc(&d.w, 16 * kHeads * 2));
  CK(cudaMalloc(&d.keys, (static_cast<size_t>(max_pools) + 1) * kDim * 2));
  d.ws_row = mirage_glm53_indexer_exact_ws_bytes(max_pools);
  CK(cudaMalloc(&d.ws, 16 * d.ws_row));
  CK(cudaMemset(d.ws, 0, 16 * d.ws_row));
  CK(cudaMalloc(&d.state, 32 * 4));
  CK(cudaMalloc(&d.active, 4));
  const size_t sb = 16 * static_cast<size_t>(max_pools) * 4, tb = 16 * static_cast<size_t>(kWidth) * 4;
  CK(cudaMalloc(&d.sc_ref, sb));
  CK(cudaMalloc(&d.sc_new, sb));
  CK(cudaMalloc(&d.tk_ref, tb));
  CK(cudaMalloc(&d.tk_new, tb));
  return d;
}
void release(Dev& d) {
  for (void* p : {d.q, d.w, d.keys, d.ws, static_cast<void*>(d.state), static_cast<void*>(d.active),
                  static_cast<void*>(d.sc_ref), static_cast<void*>(d.sc_new), static_cast<void*>(d.tk_ref),
                  static_cast<void*>(d.tk_new)})
    CK(cudaFree(p));
}

void check(bool ok, const char* what, long long detail) {
  if (ok) return;
  if (failures < 20) std::printf("  FAIL %s (%lld)\n", what, detail);
  ++failures;
}

void upload(Dev& d, int kind) {  // 16 rows of q / w and every pool's key for this data kind
  const Data x = make(kind, 16, d.max_pools + 1);
  CK(cudaMemcpy(d.q, x.q.data(), x.q.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.w, x.w.data(), x.w.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.keys, x.keys.data(), x.keys.size() * 2, cudaMemcpyHostToDevice));
}

// one case on the uploaded data: the reference and the exact path; returns the number of live rows compared
// act: -1 = no cutoff (nullptr); otherwise the cutoff word's value (0 or less: one live row, as max(1, *active))
long long run_case(Dev& d, int rows, int pos, int act, bool host_ref, long long& compared_scores) {
  int st[32] = {};
  st[1] = pos;
  CK(cudaMemcpy(d.state, st, sizeof st, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.active, &act, 4, cudaMemcpyHostToDevice));
  const int* active = act >= 0 ? d.active : nullptr;
  // stale bytes everywhere first: the comparison must not depend on pre-cleared outputs
  const size_t sb = 16 * static_cast<size_t>(d.max_pools) * 4, tb = 16 * static_cast<size_t>(kWidth) * 4;
  CK(cudaMemset(d.sc_ref, 0x5a, sb));
  CK(cudaMemset(d.sc_new, 0x5a, sb));
  CK(cudaMemset(d.tk_ref, 0x77, tb));
  CK(cudaMemset(d.tk_new, 0x77, tb));
  CK(mirage_glm53_indexer_select_rows(d.q, d.w, d.keys, d.state, rows, d.max_pools, kTopk, d.sc_ref, d.tk_ref, active,
                                      nullptr));
  CK(mirage_glm53_indexer_select_rows_exact(d.q, d.w, d.keys, d.state, rows, d.max_pools, kTopk, d.sc_new, d.tk_new,
                                            active, d.ws, nullptr));
  CK(cudaDeviceSynchronize());
  std::vector<float> sr(16 * static_cast<size_t>(d.max_pools)), sn(sr.size());
  std::vector<int> tr(16 * static_cast<size_t>(kWidth)), tn(tr.size());
  CK(cudaMemcpy(sr.data(), d.sc_ref, sb, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(sn.data(), d.sc_new, sb, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(tr.data(), d.tk_ref, tb, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(tn.data(), d.tk_new, tb, cudaMemcpyDeviceToHost));
  const int live = act >= 0 ? std::min(rows, std::max(1, act)) : rows;
  // every byte of both buffers (all 16 rows, every pool, both pre-filled alike): the exact path writes exactly where,
  // and what, the reference writes -- no stray write into a skipped row, a dead pool or a neighbouring bank's rows
  check(std::memcmp(sr.data(), sn.data(), sb) == 0, "the score buffers differ", pos);
  check(std::memcmp(tr.data(), tn.data(), tb) == 0, "the top-k buffers differ", pos);
  for (int r = 0; r < live; ++r) {
    const int tokens = pos + 1 + r, pools = std::min(d.max_pools, tokens / 4);
    const float* a = sr.data() + static_cast<size_t>(r) * d.max_pools;
    const float* b = sn.data() + static_cast<size_t>(r) * d.max_pools;
    check(std::memcmp(a, b, static_cast<size_t>(pools) * 4) == 0, "scores differ", static_cast<long long>(r) * 1000000 + pos);
    compared_scores += pools;
    check(std::memcmp(tr.data() + static_cast<size_t>(r) * kWidth, tn.data() + static_cast<size_t>(r) * kWidth,
                      kWidth * 4) == 0,
          "top-k differs", static_cast<long long>(r) * 1000000 + pos);
    if (host_ref) {  // the documented rule on the reference's scores
      const int k = kTopk / 4;
      std::vector<int> idx(static_cast<size_t>(pools));
      for (int p = 0; p < pools; ++p) idx[static_cast<size_t>(p)] = p;
      std::stable_sort(idx.begin(), idx.end(), [&](int u, int v) { return orderable(a[u]) > orderable(a[v]); });
      const int take = std::min(k, pools);
      std::vector<int> sel(idx.begin(), idx.begin() + take);
      std::sort(sel.begin(), sel.end());
      std::vector<int> want;
      for (int p : sel)
        for (int j = 0; j < 4; ++j) want.push_back(4 * p + j);
      const int tail = tokens % 4;
      for (int i = 0; static_cast<int>(want.size()) < kWidth; ++i) want.push_back(i < tail ? tokens - tail + i : -1);
      check(std::memcmp(want.data(), tr.data() + static_cast<size_t>(r) * kWidth, kWidth * 4) == 0,
            "reference top-k != the documented rule", static_cast<long long>(r) * 1000000 + pos);
    }
  }
  // rows past the cutoff: neither kernel writes them (their stale bytes stay)
  for (int r = live; r < rows; ++r)
    check(std::memcmp(tr.data() + static_cast<size_t>(r) * kWidth, tn.data() + static_cast<size_t>(r) * kWidth,
                      kWidth * 4) == 0,
          "a skipped row differs", r);
  return live;
}

// the documented rule (key desc, pool asc) on one row of scores -> the index_topk + 3 entries
std::vector<int> host_rule(const float* a, int pools, int tokens) {
  const int k = kTopk / 4;
  std::vector<int> idx(static_cast<size_t>(pools));
  for (int p = 0; p < pools; ++p) idx[static_cast<size_t>(p)] = p;
  std::stable_sort(idx.begin(), idx.end(), [&](int u, int v) { return orderable(a[u]) > orderable(a[v]); });
  std::vector<int> sel(idx.begin(), idx.begin() + std::min(k, pools));
  std::sort(sel.begin(), sel.end());
  std::vector<int> want;
  for (int p : sel)
    for (int j = 0; j < 4; ++j) want.push_back(4 * p + j);
  const int tail = tokens % 4;
  for (int i = 0; static_cast<int>(want.size()) < kWidth; ++i) want.push_back(i < tail ? tokens - tail + i : -1);
  return want;
}

// 5: idx_sel_* alone on scores written here, every row of every pattern vs the host rule: +0 and -0 mixed at the
// boundary, two or three distinct values, all equal, negatives only, values one ulp apart, wide exponents
int test_injected(int max_pools) {
  const int before = failures;
  Dev d = alloc(max_pools);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  int cases = 0;
  for (int pattern = 0; pattern < 7; ++pattern)
    for (int pos : {2047, 2051, 4099, 9000, 4 * max_pools - 20}) {
      if ((pos + 16) / 4 > max_pools) continue;
      std::vector<float> sc(16 * static_cast<size_t>(max_pools), 0.0f);
      for (int r = 0; r < 16; ++r)
        for (int p = 0; p < max_pools; ++p) {
          float& v = sc[static_cast<size_t>(r) * max_pools + p];
          switch (pattern) {
            case 0: v = (p % 3 == 0) ? -0.0f : (p % 3 == 1 ? 0.0f : u(rng)); break;  // +0 / -0 around everything
            case 1: v = (p % 2) ? 0.0f : -0.0f; break;                               // only +0 and -0
            case 2: v = static_cast<float>(p % 3) - 1.0f; break;                     // -1, 0, 1
            case 3: v = 0.25f; break;                                                // all equal
            case 4: v = -std::fabs(u(rng)) - 1e-3f; break;                           // negatives only
            case 5: v = std::nextafter(1.0f, 2.0f * static_cast<float>(p % 2)); break;  // 1.0's two neighbours
            default: v = std::ldexp(u(rng), static_cast<int>(p % 61) - 30); break;   // wide exponents
          }
        }
      int st[32] = {};
      st[1] = pos;
      CK(cudaMemcpy(d.state, st, sizeof st, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d.sc_new, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
      CK(cudaMemset(d.tk_new, 0x77, 16 * static_cast<size_t>(kWidth) * 4));
      CK(mirage_glm53_indexer_select_scores_exact(d.sc_new, d.state, 16, max_pools, kTopk, d.tk_new, nullptr, d.ws, nullptr));
      CK(cudaDeviceSynchronize());
      std::vector<int> tn(16 * static_cast<size_t>(kWidth));
      CK(cudaMemcpy(tn.data(), d.tk_new, tn.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < 16; ++r) {
        const int tokens = pos + 1 + r, pools = std::min(max_pools, tokens / 4);
        const std::vector<int> want = host_rule(sc.data() + static_cast<size_t>(r) * max_pools, pools, tokens);
        check(std::memcmp(want.data(), tn.data() + static_cast<size_t>(r) * kWidth, kWidth * 4) == 0,
              "injected scores: selection != the host rule", pattern * 100000000LL + pos);
      }
      ++cases;
    }
  release(d);
  std::printf("5 the selection alone on injected scores (+0 / -0 mixed, ties, 1.0's neighbours, exponents) == the host rule: %d "
              "cases x 16 rows, %d failures\n", cases, failures - before);
  return failures - before;
}

// 6: past-cutoff poisoning. Variants: 0 the uploaded keys (unpoisoned), 1 zeros, 2 random bits, 3 NaN / Inf bits in
// every pool >= the call's last cutoff; each order of variants runs back to back on one workspace
int test_past_cutoff(bool quick) {
  const int before = failures;
  struct Sweep { int max_pools; std::vector<int> pos; };
  std::vector<Sweep> sweeps = {{1100, {0, 3, 496, 2030, 2047, 3000, 4364}}, {40000, {32767, 65530, 100000, 159980}}};
  if (!quick) sweeps.push_back({262145, {131071, 524287, 1000000, 1048555}});
  static const std::uint16_t nonfinite[] = {0x7fc0, 0xffc0, 0x7f80, 0xff80, 0x7fff, 0x7f81};
  long long calls = 0;
  for (const Sweep& sw : sweeps) {
    Dev d = alloc(sw.max_pools);
    const size_t sb = 16 * static_cast<size_t>(d.max_pools) * 4, tb = 16 * static_cast<size_t>(kWidth) * 4;
    const size_t pools_alloc = static_cast<size_t>(d.max_pools) + 1;
    for (int kind : {0, 1, 2}) {
      const Data x = make(kind, 16, static_cast<int>(pools_alloc));
      CK(cudaMemcpy(d.q, x.q.data(), x.q.size() * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d.w, x.w.data(), x.w.size() * 2, cudaMemcpyHostToDevice));
      for (int pos : sw.pos) {
        if ((pos + 16) / 4 > sw.max_pools) continue;
        const size_t last = static_cast<size_t>(std::min(sw.max_pools, (pos + 16) / 4));  // row 15's pools
        int st[32] = {};
        st[1] = pos;
        CK(cudaMemcpy(d.state, st, sizeof st, cudaMemcpyHostToDevice));
        std::vector<float> s0;
        std::vector<int> t0;
        for (const std::vector<int>& order : {std::vector<int>{0, 1, 2, 3}, std::vector<int>{3, 2, 1, 0}}) {
          for (int v : order) {
            std::vector<std::uint16_t> keys(x.keys.begin(), x.keys.end());
            for (size_t i = last * kDim; i < keys.size(); ++i)
              keys[i] = v == 1 ? 0 : v == 2 ? static_cast<std::uint16_t>(rng()) : v == 3 ? nonfinite[i % 6] : keys[i];
            CK(cudaMemcpy(d.keys, keys.data(), keys.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemset(d.sc_new, 0x5a, sb));
            CK(cudaMemset(d.tk_new, 0x77, tb));
            CK(mirage_glm53_indexer_select_rows_exact(d.q, d.w, d.keys, d.state, 16, d.max_pools, kTopk, d.sc_new,
                                                      d.tk_new, nullptr, d.ws, nullptr));
            CK(cudaDeviceSynchronize());
            std::vector<float> sn(16 * static_cast<size_t>(d.max_pools));
            std::vector<int> tn(16 * static_cast<size_t>(kWidth));
            CK(cudaMemcpy(sn.data(), d.sc_new, sb, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tn.data(), d.tk_new, tb, cudaMemcpyDeviceToHost));
            ++calls;
            if (s0.empty()) {  // the first call of the first order is the unpoisoned run
              s0 = sn;
              t0 = tn;
              continue;
            }
            check(std::memcmp(s0.data(), sn.data(), sb) == 0, "past-cutoff poisoning changed the scores",
                  static_cast<long long>(v) * 100000000LL + pos);
            check(std::memcmp(t0.data(), tn.data(), tb) == 0, "past-cutoff poisoning changed the top-k rows",
                  static_cast<long long>(v) * 100000000LL + pos);
          }
        }
      }
    }
    release(d);
  }
  std::printf("6 past-cutoff poisoning (zeros / random bits / NaN-Inf at and past each call's last cutoff, back to "
              "back) == the unpoisoned run, scores and top-k byte for byte: %lld calls, %d failures\n", calls,
              failures - before);
  return failures - before;
}

bool host_contraction_canary() {
  volatile float a = 1.0f + 1.0f / 4096.0f, b = 1.0f + 1.0f / 4096.0f, c = -(1.0f + 1.0f / 2048.0f);
  const float unfused = a * b + c;  // the product rounds to 1 + 2^-11 (exact half-ulp tie to even): 0 unless fused
  return unfused == 0.0f;
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  std::printf("4 host contraction canary: %s\n", host_contraction_canary() ? "not fused (ok)" : "FUSED (build with -ffp-contract=off)");
  if (!host_contraction_canary()) ++failures;
  mirage_glm53_set_pool_live(1);  // the engine's default
  long long cases = 0, rows_compared = 0, scores_compared = 0;
  // (max_pools, positions): the k boundary at 2,048 tokens, pool boundaries (tokens % 4), long contexts
  struct Sweep { int max_pools; std::vector<int> pos; };
  std::vector<Sweep> sweeps = {
      {64, {0, 1, 2, 3, 4, 5, 6, 7, 30, 40, 200, 240}},
      {1100, {0, 2, 2030, 2032, 2033, 2034, 2035, 2040, 2044, 2047, 2048, 2060, 3000, 4100, 4380}},
      {9000, {8100, 16380, 20000, 32000, 35980}},
      {40000, {32767, 65530, 100000, 159980}},
  };
  if (!quick) sweeps.push_back({262145, {131071, 524287, 1000000, 1048555}});
  for (const Sweep& s : sweeps) {
    Dev d = alloc(s.max_pools);
    for (int kind = 0; kind < 5; ++kind) {
      upload(d, kind);
      for (int pos : s.pos) {
        if ((pos + 16) / 4 > s.max_pools) continue;
        for (int rows : {1, 2, 3, 4, 5, 8, 13, 16}) {
          if (quick && rows != 1 && rows != 5 && rows != 16) continue;
          for (int act : {-1, 0, 1, 3, 16}) {
            if (act > rows) continue;
            const bool host_ref = s.max_pools <= 40000 && (kind != 0 || rows <= 4);
            rows_compared += run_case(d, rows, pos, act, host_ref, scores_compared);
            ++cases;
          }
        }
      }
    }
    release(d);
  }
  std::printf("1/3 exact == reference (scores, top-k) and the reference == the host rule: %lld cases, %lld rows, %lld "
              "scores compared, %d failures\n", cases, rows_compared, scores_compared, failures);
  // 2. back-to-back calls with fresh data on the same workspace (no reset in between)
  {
    const int before = failures;
    Dev d = alloc(5000);
    long long sc = 0;
    for (int t = 0; t < 12; ++t) {
      upload(d, t % 5);
      run_case(d, 16, 3000 + 997 * t, -1, false, sc);
    }
    release(d);
    std::printf("2 back-to-back calls on one workspace: 12 calls, %d failures\n", failures - before);
  }
  test_injected(quick ? 9000 : 40000);
  test_past_cutoff(quick);
  std::printf("idx_exact_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
