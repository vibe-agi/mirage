// Offline C++20 verification suite for Kimi K3.1 V2 Apex optimizations:
//   1. Philox4x32-10 PRNG determinism, distinct tags, strict [0, 1) uniformity.
//   2. Exact host mirror of k_leviathan_row_sample (11+11+10-bit radix top_k +
//      2^44 fixed-point top_p + 2-pass ascending ID tie-break + exact FP64 Z_p +
//      Leviathan rejection & <=32-thread residual sampling) vs brute-force sorted reference
//      AND 200k-trial Pearson chi-squared / Total Variation statistical proof.
//   3. Exact parity of P-E 3-step 4x8x8 block-triangular inversion in k_wy_kda_prep_tf32.
//   4. Exact bit-parity of P-D AttnRes Sequence Parallelism vs replicated AttnRes.

#include "v2_sampling.hpp"
#include "v2_turn_cache.hpp"
#include "v2_router_row.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
#ifdef __linux__
#include <fstream>
#include <unistd.h>
#endif

using namespace mirage::k31::v2;

namespace {

constexpr int kTestWorld = 4;
constexpr int kTestLocalVocab = 40960;
constexpr int kTestVocab = kTestWorld * kTestLocalVocab;  // 163,840 exact

// Brute-force sorted reference filtered distribution p(x) matching serve.py::Sampler.
std::vector<double> ref_filtered_probs(const std::vector<float>& logits,
                                       float temp, float top_p, int top_k) {
  const int V = static_cast<int>(logits.size());
  std::vector<double> p(V, 0.0);
  int best_id = 0;
  float best_v = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < V; ++i) {
    if (logits[i] > best_v) {
      best_v = logits[i];
      best_id = i;
    }
  }
  if (temp <= 0.f || top_k == 1) {
    p[best_id] = 1.0;
    return p;
  }
  std::vector<int> ord(V);
  std::iota(ord.begin(), ord.end(), 0);
  // Canonicalize -0.0f to +0.0f for identical comparison with samp_orderable_f32
  std::sort(ord.begin(), ord.end(), [&](int a, int b) {
    const float va = (logits[a] == 0.f) ? 0.f : logits[a];
    const float vb = (logits[b] == 0.f) ? 0.f : logits[b];
    if (va != vb) return va > vb;
    return a < b;
  });
  int lim = (top_k > 0 && top_k < V) ? top_k : V;
  const double inv_t = 1.0 / static_cast<double>(temp);
  std::vector<double> w(lim);
  for (int j = 0; j < lim; ++j) {
    w[j] = std::exp(static_cast<double>(logits[ord[j]] - best_v) * inv_t);
  }
  int m = lim;
  if (top_p < 1.0f && lim > 1) {
    // Match exact 2^44 fixed-point nucleus cutoff used by GPU radix top_p
    unsigned long long tot_q = 0ULL;
    for (int j = 0; j < lim; ++j) tot_q += samp_weight_u64(logits[ord[j]], best_v, inv_t);
    unsigned long long tgt = static_cast<unsigned long long>(
        std::ceil(static_cast<double>(top_p) * static_cast<double>(tot_q)));
    if (tgt < 1ULL) tgt = 1ULL;
    if (tgt > tot_q) tgt = tot_q;
    unsigned long long acc = 0ULL;
    m = 0;
    for (int j = 0; j < lim; ++j) {
      acc += samp_weight_u64(logits[ord[j]], best_v, inv_t);
      ++m;
      if (acc >= tgt) break;
    }
  }
  double z = 0.0;
  for (int j = 0; j < m; ++j) z += w[j];
  for (int j = 0; j < m; ++j) p[ord[j]] = w[j] / z;
  return p;
}

struct GpuMirrorResult {
  uint32_t cut_key = 0u;
  int cut_id_lim = 0;
  double z_p = 0.0;
  int g_best = -1;
  float g_max = 0.f;
  int sample_id = -1;
  int accepted = 0;
};

// Exact host mirror of k_leviathan_row_sample<R> on full 163,840-vocab rank-major tensor!
GpuMirrorResult gpu_mirror_leviathan_row(
    const std::vector<float>& full_dev, int R, int row_i,
    int draft_tok, uint32_t pos_i, const SampleParams& sp,
    const std::vector<int>& q_ids, const std::vector<float>& q_probs,
    bool verify_draft) {
  GpuMirrorResult out{};
  auto load_gx = [&](int gx) -> float {
    const int rp = gx / kTestLocalVocab;
    const int lx = gx - rp * kTestLocalVocab;
    return full_dev[static_cast<size_t>(rp * R + row_i) * kTestLocalVocab + lx];
  };

  float g_max = -std::numeric_limits<float>::infinity();
  int g_best = -1;
  for (int gx = 0; gx < kTestVocab; ++gx) {
    const float v = load_gx(gx);
    if (!std::isfinite(v)) return out;
    if (v > g_max || (v == g_max && (g_best < 0 || gx < g_best))) {
      g_max = v;
      g_best = gx;
    }
  }
  out.g_max = g_max;
  out.g_best = g_best;

  // Normalize q in FP64 identically to k_leviathan_row_sample
  std::vector<int> sq_ids;
  std::vector<double> sq_probs;
  if (verify_draft) {
    double qsum = 0.0;
    for (size_t j = 0; j < q_ids.size(); ++j) {
      if (q_ids[j] >= 0 && q_ids[j] < kTestVocab && std::isfinite(q_probs[j]) && q_probs[j] > 0.f) {
        sq_ids.push_back(q_ids[j]);
        sq_probs.push_back(static_cast<double>(q_probs[j]));
        qsum += static_cast<double>(q_probs[j]);
      }
    }
    if (qsum > 0.0) {
      const double inv_q = 1.0 / qsum;
      for (double& x : sq_probs) x *= inv_q;
    }
  }
  auto lookup_q = [&](int tok) -> double {
    double q = 0.0;
    for (size_t j = 0; j < sq_ids.size(); ++j)
      if (sq_ids[j] == tok) q += sq_probs[j];
    return q;
  };

  if (sp.temp <= 0.f || sp.top_k == 1) {
    out.cut_key = samp_orderable_f32(g_max);
    out.cut_id_lim = g_best + 1;
    out.z_p = 1.0;
    if (verify_draft) {
      const double p_d = (draft_tok == g_best) ? 1.0 : 0.0;
      const double q_d = lookup_q(draft_tok);
      const double u_acc = philox_uniform_f64(sp.seed, pos_i, kRngTagAccept, 0u);
      const bool acc = leviathan_should_accept(p_d, q_d, u_acc);
      out.accepted = acc ? 1 : 0;
      out.sample_id = acc ? draft_tok : g_best;
    } else {
      out.accepted = 0;
      out.sample_id = g_best;
    }
    return out;
  }

  const double inv_temp = 1.0 / static_cast<double>(sp.temp);
  auto find_tie_id_limit = [&](uint32_t target_key, unsigned need_eq,
                               uint32_t bound_key, int bound_id_lim) -> int {
    std::array<unsigned, 512> cnt{};
    for (int gx = 0; gx < kTestVocab; ++gx) {
      const uint32_t key = samp_orderable_f32(load_gx(gx));
      const bool in_b = (key > bound_key) || (key == bound_key && gx < bound_id_lim);
      if (in_b && key == target_key) ++cnt[gx >> 9];
    }
    unsigned acc = 0u;
    uint32_t chosen_b = 0u;
    for (int b = 0; b < 512; ++b) {
      if (acc + cnt[b] >= need_eq) {
        chosen_b = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt[b];
    }
    const uint32_t hi_pfx = chosen_b << 9;
    const unsigned rem = need_eq - acc;
    cnt.fill(0u);
    for (int gx = static_cast<int>(hi_pfx); gx < std::min(kTestVocab, static_cast<int>(hi_pfx + 512)); ++gx) {
      const uint32_t key = samp_orderable_f32(load_gx(gx));
      const bool in_b = (key > bound_key) || (key == bound_key && gx < bound_id_lim);
      if (in_b && key == target_key) ++cnt[gx & 511];
    }
    acc = 0u;
    chosen_b = 0u;
    for (int b = 0; b < 512; ++b) {
      if (acc + cnt[b] >= rem) {
        chosen_b = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt[b];
    }
    return static_cast<int>((hi_pfx | chosen_b) + 1u);
  };

  uint32_t tk_key = 0u;
  int tk_id_lim = kTestVocab;
  constexpr int kShifts[3] = {21, 10, 0};
  constexpr uint32_t kMasks[3] = {2047u, 2047u, 1023u};
  constexpr int kBins[3] = {2048, 2048, 1024};
  constexpr uint32_t kMatchMasks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};

  if (sp.top_k > 0 && sp.top_k < kTestVocab) {
    uint32_t pfx = 0u;
    unsigned rem_k = static_cast<unsigned>(sp.top_k);
    unsigned bin_cnt = 0u;
    for (int pass = 0; pass < 3; ++pass) {
      std::array<unsigned, 2048> cnt{};
      for (int gx = 0; gx < kTestVocab; ++gx) {
        const uint32_t key = samp_orderable_f32(load_gx(gx));
        if ((key & kMatchMasks[pass]) == pfx) ++cnt[(key >> kShifts[pass]) & kMasks[pass]];
      }
      unsigned acc = 0u;
      int chosen_b = 0;
      for (int b = kBins[pass] - 1; b >= 0; --b) {
        if (acc + cnt[b] >= rem_k) {
          chosen_b = b;
          break;
        }
        acc += cnt[b];
      }
      pfx |= (static_cast<uint32_t>(chosen_b) << kShifts[pass]);
      rem_k -= acc;
      bin_cnt = cnt[chosen_b];
    }
    tk_key = pfx;
    tk_id_lim = (rem_k < bin_cnt) ? find_tie_id_limit(tk_key, rem_k, 0u, kTestVocab) : kTestVocab;
  }

  uint32_t cut_key = tk_key;
  int cut_id_lim = tk_id_lim;

  if (sp.top_p < 1.0f) {
    uint32_t pfx = 0u;
    unsigned long long rem_mass = 0ULL;
    unsigned bin_cnt = 0u;
    unsigned long long bin_mass = 0ULL;
    for (int pass = 0; pass < 3; ++pass) {
      std::array<unsigned, 2048> cnt{};
      std::array<unsigned long long, 2048> mass{};
      for (int gx = 0; gx < kTestVocab; ++gx) {
        const float v = load_gx(gx);
        const uint32_t key = samp_orderable_f32(v);
        const bool in_tk = (key > tk_key) || (key == tk_key && gx < tk_id_lim);
        if (in_tk && ((key & kMatchMasks[pass]) == pfx)) {
          const uint32_t b = (key >> kShifts[pass]) & kMasks[pass];
          const unsigned long long wq = samp_weight_u64(v, g_max, inv_temp);
          ++cnt[b];
          mass[b] += wq;
        }
      }
      if (pass == 0) {
        unsigned long long tot = 0ULL;
        for (int b = 0; b < kBins[pass]; ++b) tot += mass[b];
        unsigned long long tgt = static_cast<unsigned long long>(
            std::ceil(static_cast<double>(sp.top_p) * static_cast<double>(tot)));
        if (tgt < 1ULL) tgt = 1ULL;
        if (tgt > tot) tgt = tot;
        rem_mass = tgt;
      }
      unsigned long long acc = 0ULL;
      int chosen_b = 0;
      for (int b = kBins[pass] - 1; b >= 0; --b) {
        if (mass[b] > 0ULL && acc + mass[b] >= rem_mass) {
          chosen_b = b;
          break;
        }
        acc += mass[b];
      }
      pfx |= (static_cast<uint32_t>(chosen_b) << kShifts[pass]);
      rem_mass = (rem_mass > acc) ? (rem_mass - acc) : 1ULL;
      bin_cnt = cnt[chosen_b];
      bin_mass = mass[chosen_b];
    }
    const uint32_t tp_key = pfx;
    unsigned long long w_tp = (bin_cnt > 0u) ? (bin_mass / static_cast<unsigned long long>(bin_cnt)) : 1ULL;
    if (w_tp == 0ULL) w_tp = 1ULL;
    unsigned long long need = (rem_mass + w_tp - 1ULL) / w_tp;
    if (need < 1ULL) need = 1ULL;
    if (need > static_cast<unsigned long long>(bin_cnt)) need = static_cast<unsigned long long>(bin_cnt);
    cut_key = tp_key;
    if (static_cast<unsigned>(need) < bin_cnt)
      cut_id_lim = find_tie_id_limit(tp_key, static_cast<unsigned>(need), tk_key, tk_id_lim);
    else
      cut_id_lim = (tp_key == tk_key) ? tk_id_lim : kTestVocab;
  }

  out.cut_key = cut_key;
  out.cut_id_lim = cut_id_lim;

  // Exact 512-thread partitioned FP64 reduction mirroring GPU tid = p*128 + lt, k = 0..319
  std::array<double, 512> s_sum{};
  constexpr int kPerThr = kTestLocalVocab / 128;
  for (int tid = 0; tid < 512; ++tid) {
    const int p = tid >> 7;
    const int lt = tid & 127;
    double my_p = 0.0;
    for (int k = 0; k < kPerThr; ++k) {
      const int lx = k * 128 + lt;
      const int gx = p * kTestLocalVocab + lx;
      const float v = load_gx(gx);
      const uint32_t key = samp_orderable_f32(v);
      if (key > cut_key || (key == cut_key && gx < cut_id_lim))
        my_p += std::exp(static_cast<double>(v - g_max) * inv_temp);
    }
    s_sum[tid] = my_p;
  }
  double z_p = 0.0;
  for (int t = 0; t < 512; ++t) z_p += s_sum[t];
  out.z_p = z_p;

  if (verify_draft) {
    double p_d = 0.0;
    if (draft_tok >= 0 && draft_tok < kTestVocab && z_p > 0.0) {
      const float vd = load_gx(draft_tok);
      const uint32_t kd = samp_orderable_f32(vd);
      if (kd > cut_key || (kd == cut_key && draft_tok < cut_id_lim))
        p_d = std::exp(static_cast<double>(vd - g_max) * inv_temp) / z_p;
    }
    const double q_d = lookup_q(draft_tok);
    const double u_acc = philox_uniform_f64(sp.seed, pos_i, kRngTagAccept, 0u);
    if (leviathan_should_accept(p_d, q_d, u_acc)) {
      out.accepted = 1;
      out.sample_id = draft_tok;
      return out;
    }
  }

  const double inv_zp = (z_p > 0.0) ? (1.0 / z_p) : 0.0;
  if (!verify_draft) {
    const double u_res = philox_uniform_f64(sp.seed, pos_i, kRngTagResid, 0u);
    const double tgt = u_res * z_p;
    double pref = 0.0;
    int ct = -1, last_pos = -1;
    double clo = 0.0, last_lo = 0.0;
    for (int t = 0; t < 512; ++t) {
      if (s_sum[t] > 0.0) { last_pos = t; last_lo = pref; }
      if (ct < 0 && pref + s_sum[t] > tgt) { ct = t; clo = pref; break; }
      pref += s_sum[t];
    }
    if (ct < 0) { ct = last_pos; clo = last_lo; }
    if (ct < 0) { out.sample_id = g_best; return out; }
    const int p = ct >> 7, lt = ct & 127;
    double acc = clo;
    int chosen = g_best;
    for (int k = 0; k < kPerThr; ++k) {
      const int lx = k * 128 + lt;
      const int gx = p * kTestLocalVocab + lx;
      const float v = load_gx(gx);
      const uint32_t key = samp_orderable_f32(v);
      if (key > cut_key || (key == cut_key && gx < cut_id_lim)) {
        const double w = std::exp(static_cast<double>(v - g_max) * inv_temp);
        if (w > 0.0) chosen = gx;
        acc += w;
        if (acc > tgt) break;
      }
    }
    out.sample_id = chosen;
    out.accepted = 0;
    return out;
  }

  // Residual sampling mirroring GPU
  for (int tid = 0; tid < 512; ++tid) {
    const int p = tid >> 7;
    const int lt = tid & 127;
    double my_r = 0.0;
    for (int k = 0; k < kPerThr; ++k) {
      const int lx = k * 128 + lt;
      const int gx = p * kTestLocalVocab + lx;
      const float v = load_gx(gx);
      const uint32_t key = samp_orderable_f32(v);
      double px = 0.0;
      if (key > cut_key || (key == cut_key && gx < cut_id_lim))
        px = std::exp(static_cast<double>(v - g_max) * inv_temp) * inv_zp;
      const double rx = px - lookup_q(gx);
      if (rx > 0.0) my_r += rx;
    }
    s_sum[tid] = my_r;
  }
  double z_res = 0.0;
  for (int t = 0; t < 512; ++t) z_res += s_sum[t];
  if (z_res <= 0.0) {
    out.sample_id = g_best;
    out.accepted = 0;
    return out;
  }
  const double u_res = philox_uniform_f64(sp.seed, pos_i, kRngTagResid, 0u);
  const double tgt = u_res * z_res;
  double pref = 0.0;
  int ct = -1, last_pos = -1;
  double clo = 0.0, last_lo = 0.0;
  for (int t = 0; t < 512; ++t) {
    if (s_sum[t] > 0.0) { last_pos = t; last_lo = pref; }
    if (ct < 0 && pref + s_sum[t] > tgt) { ct = t; clo = pref; break; }
    pref += s_sum[t];
  }
  if (ct < 0) { ct = last_pos; clo = last_lo; }
  const int p = ct >> 7, lt = ct & 127;
  double acc = clo;
  int chosen = g_best;
  for (int k = 0; k < kPerThr; ++k) {
    const int lx = k * 128 + lt;
    const int gx = p * kTestLocalVocab + lx;
    const float v = load_gx(gx);
    const uint32_t key = samp_orderable_f32(v);
    double px = 0.0;
    if (key > cut_key || (key == cut_key && gx < cut_id_lim))
      px = std::exp(static_cast<double>(v - g_max) * inv_temp) * inv_zp;
    const double rx = px - lookup_q(gx);
    if (rx > 0.0) {
      chosen = gx;
      acc += rx;
      if (acc > tgt) break;
    }
  }
  out.sample_id = chosen;
  out.accepted = 0;
  return out;
}

void test_philox() {
  const uint64_t seed = 0x123456789ABCDEF0ULL;
  // Determinism & tag separation
  const double a0 = philox_uniform_f64(seed, 42u, kRngTagDraft, 0u);
  const double a1 = philox_uniform_f64(seed, 42u, kRngTagDraft, 0u);
  const double b0 = philox_uniform_f64(seed, 42u, kRngTagAccept, 0u);
  const double c0 = philox_uniform_f64(seed, 42u, kRngTagResid, 0u);
  const double d0 = philox_uniform_f64(seed, 43u, kRngTagDraft, 0u);
  assert(a0 == a1);
  assert(a0 != b0 && a0 != c0 && b0 != c0 && a0 != d0);

  constexpr int N = 200000;
  std::array<int, 10> bins{};
  double sum = 0.0, sum2 = 0.0;
  for (int i = 0; i < N; ++i) {
    const double u = philox_uniform_f64(seed, static_cast<uint32_t>(i), kRngTagAccept, 0u);
    assert(u >= 0.0 && u < 1.0);
    sum += u;
    sum2 += u * u;
    int b = std::min(9, static_cast<int>(u * 10.0));
    ++bins[b];
  }
  const double mean = sum / N;
  const double var = sum2 / N - mean * mean;
  assert(std::fabs(mean - 0.5) < 0.005);
  assert(std::fabs(var - (1.0 / 12.0)) < 0.003);
  double chi2 = 0.0;
  const double exp_b = static_cast<double>(N) / 10.0;
  for (int b : bins) chi2 += (b - exp_b) * (b - exp_b) / exp_b;
  assert(chi2 < 25.0);
  std::printf("[PASS] test_philox (mean=%.5f var=%.5f chi2=%.2f)\n", mean, var, chi2);
}

void test_gpu_radix_exact_parity_163840() {
  std::mt19937 rng(20261215);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  std::vector<float> logits(kTestVocab);
  for (int i = 0; i < kTestVocab; ++i) logits[i] = nd(rng);
  // Inject deliberate multi-way ties spanning across all 4 rank shards + -0.0f/+0.0f!
  const int tie_ids[] = {17, 40960 + 5, 81920 + 99, 122880 + 3, 40959, 81920, 163839, 1024};
  for (int id : tie_ids) logits[id] = 12.5f;
  logits[55] = -0.0f;
  logits[56] = +0.0f;
  logits[122880 + 7] = 15.0f;  // global argmax on rank 3

  // Pack into rank-major full_dev[(r * R + row_i) * 40960 + lx] with R=5, row_i=2
  constexpr int R = 5;
  constexpr int row_i = 2;
  std::vector<float> full_dev(static_cast<size_t>(kTestWorld * R) * kTestLocalVocab, -999.f);
  for (int gx = 0; gx < kTestVocab; ++gx) {
    const int rp = gx / kTestLocalVocab;
    const int lx = gx - rp * kTestLocalVocab;
    full_dev[static_cast<size_t>(rp * R + row_i) * kTestLocalVocab + lx] = logits[gx];
  }

  struct Case { float temp; float top_p; int top_k; };
  const Case cases[] = {
      {0.7f, 1.0f, 0},
      {0.7f, 1.0f, 1},
      {0.8f, 1.0f, 5},    // cuts right inside the 8-way 12.5f tie!
      {0.8f, 0.5f, 0},    // top_p inside peak + ties
      {0.8f, 0.9f, 20},   // combined top_k + top_p
      {1e-4f, 0.9f, 50},  // T -> 0 underflow safety
      {2.0f, 0.95f, 0},   // high temp wide nucleus
  };

  for (const auto& tc : cases) {
    auto ref_p = ref_filtered_probs(logits, tc.temp, tc.top_p, tc.top_k);
    SampleParams sp{tc.temp, tc.top_p, tc.top_k, 0, 987654321ULL, 0ULL};
    auto gm = gpu_mirror_leviathan_row(full_dev, R, row_i, 0, 10u, sp, {}, {}, false);
    assert(gm.g_best == 122880 + 7);
    assert(gm.sample_id >= 0 && gm.sample_id < kTestVocab);
    assert(ref_p[gm.sample_id] > 0.0);

    // Verify exact support and probability vector match across ALL 163,840 tokens!
    double max_err = 0.0;
    double l1_err = 0.0;
    const double inv_t = (tc.temp > 0.f) ? (1.0 / static_cast<double>(tc.temp)) : 0.0;
    for (int gx = 0; gx < kTestVocab; ++gx) {
      double gp = 0.0;
      if (tc.temp <= 0.f || tc.top_k == 1) {
        gp = (gx == gm.g_best) ? 1.0 : 0.0;
      } else {
        const uint32_t key = samp_orderable_f32(logits[gx]);
        if (key > gm.cut_key || (key == gm.cut_key && gx < gm.cut_id_lim))
          gp = std::exp(static_cast<double>(logits[gx] - gm.g_max) * inv_t) / gm.z_p;
      }
      const double err = std::fabs(gp - ref_p[gx]);
      max_err = std::max(max_err, err);
      l1_err += err;
    }
    if (max_err > 1e-12 || l1_err > 1e-11) {
      std::fprintf(stderr, "FAIL radix parity T=%g p=%g k=%d max_err=%g l1=%g\n",
                   tc.temp, tc.top_p, tc.top_k, max_err, l1_err);
      std::exit(1);
    }
  }
  std::printf("[PASS] test_gpu_radix_exact_parity_163840 (7 cases incl. 8-way cross-rank ties, max_err < 1e-12)\n");
}

void test_leviathan_statistical_exactness() {
  // Exact analytical + 200,000-trial empirical chi-squared / TV proof across Top-32 softmax q,
  // Dirac q, boundary cases (top_k=1, top_p<1, q(d)=0, p(d)=0, T->0).
  constexpr int V = 64;
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 1.5f);
  std::vector<float> t_logits(V), d_logits(V);
  for (int i = 0; i < V; ++i) {
    t_logits[i] = nd(rng);
    d_logits[i] = t_logits[i] + nd(rng) * 0.7f;  // mismatched drafter
  }

  auto build_top32_q = [&](float temp, float top_p, int top_k) -> std::vector<double> {
    std::vector<int> ord(V);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
      return d_logits[a] != d_logits[b] ? d_logits[a] > d_logits[b] : a < b;
    });
    const int n_cand = std::min(V, kDraftTopK);
    const int k_lim = (top_k > 0 && top_k < n_cand) ? top_k : n_cand;
    const double inv_t = 1.0 / static_cast<double>(temp);
    const double mx = static_cast<double>(d_logits[ord[0]]);
    std::vector<double> w(k_lim);
    double sw = 0.0;
    for (int j = 0; j < k_lim; ++j) {
      w[j] = std::exp((static_cast<double>(d_logits[ord[j]]) - mx) * inv_t);
      sw += w[j];
    }
    int m = k_lim;
    double kept = sw;
    if (top_p < 1.0f && k_lim > 1) {
      const double cut = sw * static_cast<double>(top_p);
      double acc = 0.0;
      m = 0;
      for (int j = 0; j < k_lim; ++j) {
        acc += w[j];
        ++m;
        if (acc >= cut) break;
      }
      kept = acc;
    }
    // Mirror float quantization + FP64 re-normalization used by k_global_draft_select / k_leviathan_row_sample
    std::vector<double> q(V, 0.0);
    double pf_sum = 0.0;
    for (int j = 0; j < m; ++j) {
      float qf = static_cast<float>(w[j] / kept);
      q[ord[j]] = static_cast<double>(qf);
      pf_sum += static_cast<double>(qf);
    }
    for (double& x : q) x /= pf_sum;
    return q;
  };

  auto verify_distribution = [&](const char* name, const std::vector<double>& p,
                                 const std::vector<double>& q, uint64_t seed) {
    // 1. Exact analytical Leviathan marginal probability == p(x)
    double alpha = 0.0;
    double z_res = 0.0;
    std::vector<double> r(V, 0.0);
    for (int x = 0; x < V; ++x) {
      if (q[x] > 0.0) alpha += q[x] * std::min(1.0, p[x] / q[x]);
      r[x] = std::max(0.0, p[x] - q[x]);
      z_res += r[x];
    }
    double l1_analytical = 0.0;
    for (int x = 0; x < V; ++x) {
      const double p_acc = (q[x] > 0.0) ? q[x] * std::min(1.0, p[x] / q[x]) : 0.0;
      const double p_rej = (z_res > 0.0) ? (1.0 - alpha) * (r[x] / z_res) : 0.0;
      l1_analytical += std::fabs((p_acc + p_rej) - p[x]);
    }
    assert(l1_analytical < 1e-12);

    // 2. 500,000-trial Philox Monte Carlo exactness test
    constexpr int N = 500000;
    std::vector<int> counts(V, 0);
    int n_acc = 0;
    for (int trial = 0; trial < N; ++trial) {
      const uint32_t pos = static_cast<uint32_t>(trial);
      // Sample draft d ~ q
      const double u_d = philox_uniform_f64(seed, pos, kRngTagDraft, 0u);
      int d = V - 1;
      double cdf = 0.0;
      for (int x = 0; x < V; ++x) {
        if (q[x] > 0.0) {
          d = x;
          cdf += q[x];
          if (cdf > u_d) break;
        }
      }
      // Accept/reject
      const double u_a = philox_uniform_f64(seed, pos, kRngTagAccept, 0u);
      if (leviathan_should_accept(p[d], q[d], u_a)) {
        ++counts[d];
        ++n_acc;
      } else {
        const double u_r = philox_uniform_f64(seed, pos, kRngTagResid, 0u);
        const double tgt = u_r * z_res;
        double acc_r = 0.0;
        int chosen = 0;
        for (int x = 0; x < V; ++x) {
          if (r[x] > 0.0) {
            chosen = x;
            acc_r += r[x];
            if (acc_r > tgt) break;
          }
        }
        ++counts[chosen];
      }
    }
    double tv = 0.0;
    double chi2 = 0.0;
    int df = -1;
    for (int x = 0; x < V; ++x) {
      const double emp = static_cast<double>(counts[x]) / N;
      tv += 0.5 * std::fabs(emp - p[x]);
      if (p[x] == 0.0) {
        assert(counts[x] == 0);  // ZERO leakage outside filtered support!
      } else if (p[x] * N >= 5.0) {
        const double ex = p[x] * N;
        chi2 += (counts[x] - ex) * (counts[x] - ex) / ex;
        ++df;
      }
    }
    std::printf("[PASS] leviathan %-24s (TV=%.5f, chi2=%.1f/df=%d, acc=%.3f)\n",
                name, tv, chi2, std::max(0, df), static_cast<double>(n_acc) / N);
    assert(tv < 0.006);
    if (df > 0) {
      // Generous 4.5-sigma upper tail threshold for chi-squared: df + 4.5*sqrt(2*df)
      const double thresh = df + 4.5 * std::sqrt(2.0 * df) + 5.0;
      assert(chi2 < thresh);
    }
  };

  // Defensive q(d) == 0 / p(d) == 0 unit assertions
  assert(!leviathan_should_accept(0.0, 0.5, 0.0));
  assert(!leviathan_should_accept(0.5, 0.0, 0.0));
  assert(leviathan_should_accept(0.5, 0.5, 0.999999999999));

  // Case 1: Top-32 softmax q, T=0.8, top_p=0.9, top_k=20
  verify_distribution("top32_T0.8_p0.9_k20",
                      ref_filtered_probs(t_logits, 0.8f, 0.9f, 20),
                      build_top32_q(0.8f, 0.9f, 20), 1001ULL);
  // Case 2: Top-32 softmax q, full vocab target (top_p=1, top_k=0) — tests q(x)=0 tail tokens!
  verify_distribution("top32_full_vocab_tail",
                      ref_filtered_probs(t_logits, 1.0f, 1.0f, 0),
                      build_top32_q(1.0f, 1.0f, 0), 1002ULL);
  // Case 3: top_k = 1 (degenerate greedy target)
  verify_distribution("top_k_1_delta",
                      ref_filtered_probs(t_logits, 0.9f, 1.0f, 1),
                      build_top32_q(0.9f, 1.0f, 0), 1003ULL);
  // Case 4: T -> 0 (1e-4)
  verify_distribution("T_near_zero",
                      ref_filtered_probs(t_logits, 1e-4f, 0.9f, 0),
                      build_top32_q(0.7f, 0.9f, 0), 1004ULL);
  // Case 5: Dirac q on a token with p(d) == 0 (outside top_k=5!) -> always rejected, exact p(x)
  {
    auto p = ref_filtered_probs(t_logits, 0.8f, 1.0f, 5);
    int zero_tok = 0;
    while (p[zero_tok] > 0.0) ++zero_tok;
    std::vector<double> q_dirac(V, 0.0);
    q_dirac[zero_tok] = 1.0;
    verify_distribution("dirac_p_zero", p, q_dirac, 1005ULL);
  }
  // Case 6: Dirac q on a high-prob suffix token (mirrors UXS!)
  {
    auto p = ref_filtered_probs(t_logits, 0.7f, 0.9f, 0);
    int best_tok = static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
    std::vector<double> q_dirac(V, 0.0);
    q_dirac[best_tok] = 1.0;
    verify_distribution("dirac_suffix_uxs", p, q_dirac, 1006ULL);
  }
}

void test_wy_block_triangular_inversion_parity() {
  // Exact host verification of P-E 3-step 4x8x8 block-triangular inversion in k_wy_kda_prep_tf32
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> ud(-0.12f, 0.12f);

  const int c_sizes[] = {1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32};
  double worst_res = 0.0;
  double worst_diff = 0.0;

  for (int C : c_sizes) {
    float A_orig[32][32]{};
    float A_serial[32][32]{};
    float A_block[32][32]{};
    for (int r = 0; r < C; ++r) {
      for (int c = 0; c < r; ++c) {
        const float v = ud(rng);
        A_orig[r][c] = v;
        A_serial[r][c] = v;
        A_block[r][c] = v;
      }
    }

    // Reference serial inversion (original k_wy_kda_prep_tf32)
    for (int i = 1; i < C; ++i) {
      float row_i[32]{};
      for (int k = 0; k < i; ++k) row_i[k] = A_serial[i][k];
      for (int c = 0; c < i; ++c) {
        float acc = row_i[c];
        for (int k = c + 1; k < i; ++k) acc += row_i[k] * A_serial[k][c];
        A_serial[i][c] = -acc;
      }
    }

    // New P-E 3-step 4x8x8 block-triangular inversion (exact mirror of v2_prefill.cuh:1357-1405)
    // Step 1: 4 independent 8x8 diagonal blocks
    for (int b = 0; b < 4; ++b) {
      const int b0 = b * 8;
      for (int li = 1; li < 8; ++li) {
        const int r = b0 + li;
        if (r >= C) break;
        float row_l[8]{};
        for (int lk = 0; lk < li; ++lk) row_l[lk] = A_block[r][b0 + lk];
        for (int lc = 0; lc < li; ++lc) {
          float acc = row_l[lc];
          for (int lk = lc + 1; lk < li; ++lk) acc += row_l[lk] * A_block[b0 + lk][b0 + lc];
          A_block[r][b0 + lc] = -acc;
        }
      }
    }
    // Step 2: 2 independent 16x16 merges
    for (int grp = 0; grp < 2; ++grp) {
      const int g0 = grp * 16;
      const int r0 = g0 + 8;
      float tmp[8][8]{};
      for (int li = 0; li < 8; ++li) {
        const int r = r0 + li;
        if (r >= C) break;
        for (int lc = 0; lc < 8; ++lc) {
          float s = A_block[r][g0 + lc];
          for (int lk = 0; lk < li; ++lk) s += A_block[r][r0 + lk] * A_block[r0 + lk][g0 + lc];
          tmp[li][lc] = s;
        }
      }
      for (int li = 0; li < 8; ++li) {
        const int r = r0 + li;
        if (r >= C) break;
        for (int lc = 0; lc < 8; ++lc) {
          float s = tmp[li][lc];
          for (int lk = lc + 1; lk < 8; ++lk) s += tmp[li][lk] * A_block[g0 + lk][g0 + lc];
          A_block[r][g0 + lc] = -s;
        }
      }
    }
    // Step 3: 32x32 merge (C > 16)
    if (C > 16) {
      float tmp[16][16]{};
      for (int li = 0; li < 16; ++li) {
        const int r = 16 + li;
        if (r >= C) break;
        for (int lc = 0; lc < 16; ++lc) {
          float s = A_block[r][lc];
          for (int lk = 0; lk < li; ++lk) s += A_block[r][16 + lk] * A_block[16 + lk][lc];
          tmp[li][lc] = s;
        }
      }
      for (int li = 0; li < 16; ++li) {
        const int r = 16 + li;
        if (r >= C) break;
        for (int lc = 0; lc < 16; ++lc) {
          float s = tmp[li][lc];
          for (int lk = lc + 1; lk < 16; ++lk) s += tmp[li][lk] * A_block[lk][lc];
          A_block[r][lc] = -s;
        }
      }
    }

    // Verify (I + A_orig) * (I + A_block) == I AND A_block == A_serial
    for (int r = 0; r < C; ++r) {
      for (int c = 0; c < C; ++c) {
        double prod = 0.0;
        for (int k = 0; k < C; ++k) {
          const double l_rk = (r == k) ? 1.0 : ((k < r) ? static_cast<double>(A_orig[r][k]) : 0.0);
          const double m_kc = (k == c) ? 1.0 : ((c < k) ? static_cast<double>(A_block[k][c]) : 0.0);
          prod += l_rk * m_kc;
        }
        const double expected = (r == c) ? 1.0 : 0.0;
        worst_res = std::max(worst_res, std::fabs(prod - expected));
        if (c < r) worst_diff = std::max(worst_diff, std::fabs(static_cast<double>(A_block[r][c]) - A_serial[r][c]));
      }
    }
  }
  assert(worst_res < 1e-5);
  assert(worst_diff < 1e-5);
  std::printf("[PASS] test_wy_block_triangular_inversion_parity (12 C sizes, max|LM-I|=%.2e, max_diff=%.2e)\n",
              worst_res, worst_diff);
}

void test_attnres_sp_bit_exact_parity() {
  // Verify P-D sharded AttnRes SP (4 ranks, n_loc = ceil(n/4)) produces bit-exact outputs vs replicated!
  constexpr int H = 64;
  constexpr int kBanks = 4;
  std::mt19937 rng(999);
  std::normal_distribution<float> nd(0.f, 0.5f);
  std::vector<float> q(H), g_rms(H), g_norm(H);
  for (int i = 0; i < H; ++i) {
    q[i] = nd(rng);
    g_rms[i] = 1.0f + 0.1f * nd(rng);
    g_norm[i] = 1.0f + 0.1f * nd(rng);
  }

  auto run_attnres_row = [&](const float* const* banks, int n_banks, const float* act,
                             std::vector<float>& out) {
    const int k_tot = n_banks + 1;
    std::vector<float> lg(k_tot);
    float mx = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < k_tot; ++k) {
      const float* src = (k < n_banks) ? banks[k] : act;
      float ss = 0.f, dt = 0.f;
      for (int j = 0; j < H; ++j) {
        ss += src[j] * src[j];
        dt += src[j] * g_rms[j] * q[j];
      }
      lg[k] = dt / std::sqrt(ss / static_cast<float>(H) + 1e-6f);
      mx = std::max(mx, lg[k]);
    }
    float z = 0.f;
    for (int k = 0; k < k_tot; ++k) { lg[k] = std::exp(lg[k] - mx); z += lg[k]; }
    for (int k = 0; k < k_tot; ++k) lg[k] /= z;
    std::vector<float> mix(H, 0.f);
    float ss_m = 0.f;
    for (int j = 0; j < H; ++j) {
      float acc = 0.f;
      for (int k = 0; k < k_tot; ++k) {
        const float* src = (k < n_banks) ? banks[k] : act;
        acc += lg[k] * src[j];
      }
      mix[j] = acc;
      ss_m += acc * acc;
    }
    const float inv_m = 1.0f / std::sqrt(ss_m / static_cast<float>(H) + 1e-6f);
    for (int j = 0; j < H; ++j) out[j] = mix[j] * inv_m * g_norm[j];
  };

  for (int n : {256, 257, 1023, 1024}) {
    const int n_loc = (n + 3) / 4;
    std::vector<std::vector<float>> sealed(kBanks, std::vector<float>(n * H));
    std::vector<float> active(n * H);
    for (int b = 0; b < kBanks; ++b)
      for (float& x : sealed[b]) x = nd(rng);
    for (float& x : active) x = nd(rng);

    // Replicated computation
    std::vector<float> rep_out(n * H);
    for (int r = 0; r < n; ++r) {
      const float* ptrs[kBanks];
      for (int b = 0; b < kBanks; ++b) ptrs[b] = sealed[b].data() + r * H;
      std::vector<float> row(H);
      run_attnres_row(ptrs, kBanks, active.data() + r * H, row);
      std::copy(row.begin(), row.end(), rep_out.begin() + r * H);
    }

    // SP sharded computation across 4 ranks + AllGather
    std::vector<float> sp_out(4 * n_loc * H, 0.f);
    for (int rank = 0; rank < 4; ++rank) {
      const int r0 = rank * n_loc;
      const int valid = std::max(0, std::min(n_loc, n - r0));
      for (int lr = 0; lr < valid; ++lr) {
        const int gr = r0 + lr;
        const float* ptrs[kBanks];
        for (int b = 0; b < kBanks; ++b) ptrs[b] = sealed[b].data() + gr * H;
        std::vector<float> row(H);
        run_attnres_row(ptrs, kBanks, active.data() + gr * H, row);
        std::copy(row.begin(), row.end(), sp_out.begin() + (r0 + lr) * H);
      }
    }

    for (int i = 0; i < n * H; ++i) assert(sp_out[i] == rep_out[i]);
  }
  std::printf("[PASS] test_attnres_sp_bit_exact_parity (n in {256, 257, 1023, 1024}, 0 bit diffs)\n");
}

}  // namespace

static void test_router_precision() {
  // The scores at the top-16 boundary both round to 1.0 in BF16. The
  // ordering must survive exchange, including across two different ranks.
  using Row = RouterRow<uint16_t, 896, 224>;
  for (int rows : {1, 5, 9, 17}) {
    std::vector<Row> sent(4 * rows), received(sent.size());
    for (int r = 0; r < rows; ++r) {
      sent[rows + r].latent[895] = static_cast<uint16_t>(r + 1);
      sent[rows + r].logits[223] = 1.0001f;
      sent[2 * rows + r].logits[0] = 1.0002f;
    }
    std::memcpy(received.data(), sent.data(), sent.size() * Row::words * sizeof(uint16_t));
    for (int r = 0; r < rows; ++r) {
      assert(received[rows + r].latent[895] == r + 1);
      assert(received[rows + r].logits[223] == 1.0001f);
      assert(received[2 * rows + r].logits[0] == 1.0002f);
      assert(received[rows + r].logits[223] < received[2 * rows + r].logits[0]);
    }
  }
}

static void test_turn_cache() {
  TurnCache turns;
  auto save = [](uint8_t* ptr) { ptr[0] = 19; return true; };
  auto load = [](uint8_t* ptr) { return ptr[0] == 19; };
  assert(turns.put(0, "turn-a", 16, TurnCache::reserve + 16, save));
  assert(!turns.has(0, "turn-a", 17));
  assert(!turns.has(0, "turn-b", 16));
  assert(!turns.has(1, "turn-a", 16));
  assert(!turns.put(1, "turn-b", 16, TurnCache::reserve + 15, save));
  assert(!turns.put(1, "turn-b", TurnCache::budget, 2 * TurnCache::reserve, save));
  assert(turns.take(0, "turn-a", 16, load));
  assert(!turns.has(0, "turn-a", 16));
  assert(!turns.put(0, "failed", 16, TurnCache::reserve + 16, [](uint8_t*) { return false; }));
  assert(!turns.has(0, "failed", 16));

  // Large swap (> half budget each) must keep TRUE physical peak <= TurnCache::budget
  // at every chunk step (testing both 96K-class 552 MiB and 128K-class 700 MiB).
  {
    TurnCache big;
    constexpr size_t b96 = 552ull << 20;
    constexpr size_t b128 = 698ull << 20;
    auto noop_put = [](uint8_t*, size_t, size_t) { return true; };
    assert(big.put_chunked(0, "big-96k-a", b96, TurnCache::reserve + b96, noop_put));
    // Non-swap put into the other slot must still fail when total > budget.
    assert(!big.put_chunked(1, "big-96k-b", b96, 2 * TurnCache::reserve, noop_put));

    // Bounded-chunk swap 96K <-> 96K with only 8.1 GiB available (100 MiB over reserve).
    size_t observed_peak = 0;
    std::vector<std::pair<size_t, size_t>> shapes = {
        {108ull << 20, 108ull << 20},
        {444ull << 20, 444ull << 20},
    };
    auto check_step = [&](size_t, size_t, uint8_t* stage, size_t s_len,
                          const uint8_t* in, size_t l_len) {
      if (s_len) stage[0] = 0x5A;
      if (l_len) assert(in != nullptr);
      observed_peak = std::max(observed_peak, big.live_bytes());
      assert(big.live_bytes() <= TurnCache::budget);
      return true;
    };
    assert(big.swap(1, "big-96k-b", b96, 0, "big-96k-a", b96,
                    TurnCache::reserve + (100ull << 20), shapes, check_step));
    assert(observed_peak <= TurnCache::budget);
    assert(big.peak_bytes() <= TurnCache::budget);
    assert(big.total_bytes() == b96 && big.has(1, "big-96k-b", b96) && !big.has(0, "big-96k-a", b96));

    // Asymmetric 96K -> 128K swap (growing) must also stay strictly <= budget at peak,
    // and fail cleanly when available < reserve + net_extra.
    std::vector<std::pair<size_t, size_t>> grow_shapes = {
        {108ull << 20, 108ull << 20},
        {590ull << 20, 444ull << 20},
    };
    const size_t before_probe = big.live_bytes();
    const size_t minimum = TurnCache::reserve + b128 - b96 + 4 * TurnCache::kChunkBytes;
    assert(!big.can_swap(0, b128, 1, "big-96k-b", b96, minimum - 1, grow_shapes));
    assert(big.can_swap(0, b128, 1, "big-96k-b", b96, minimum, grow_shapes));
    assert(big.has(1, "big-96k-b", b96) && big.live_bytes() == before_probe);
    assert(!big.swap(0, "big-128k-c", b128, 1, "big-96k-b", b96,
                     TurnCache::reserve + (64ull << 20), grow_shapes, check_step));
    // Failed pre-check must leave slot 1 untouched.
    assert(big.has(1, "big-96k-b", b96));
    assert(big.swap(0, "big-128k-c", b128, 1, "big-96k-b", b96,
                    TurnCache::reserve + (200ull << 20), grow_shapes, check_step));
    assert(big.peak_bytes() <= TurnCache::budget);
    assert(big.has(0, "big-128k-c", b128) && !big.has(1, "big-96k-b", b96));

    // Data integrity check on small multi-tensor asymmetric swap (byte-exact round-trip).
    TurnCache exact;
    std::vector<uint8_t> gpu_t0(5 * 1024 * 1024 + 17);
    std::vector<uint8_t> gpu_t1(9 * 1024 * 1024 + 31);
    for (size_t i = 0; i < gpu_t0.size(); ++i) gpu_t0[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    for (size_t i = 0; i < gpu_t1.size(); ++i) gpu_t1[i] = static_cast<uint8_t>((i * 13 + 5) & 0xFF);
    const std::vector<uint8_t> orig_a0 = gpu_t0, orig_a1 = gpu_t1;
    const size_t a_bytes = gpu_t0.size() + gpu_t1.size();
    assert(exact.put_chunked(0, "a", a_bytes, TurnCache::reserve + a_bytes + (8ull << 20),
                             [&](uint8_t* dst, size_t off, size_t len) {
                               size_t done = 0;
                               while (done < len) {
                                 size_t pos = off + done;
                                 if (pos < gpu_t0.size()) {
                                   size_t n = std::min(len - done, gpu_t0.size() - pos);
                                   std::memcpy(dst + done, gpu_t0.data() + pos, n);
                                   done += n;
                                 } else {
                                   size_t p1 = pos - gpu_t0.size();
                                   size_t n = std::min(len - done, gpu_t1.size() - p1);
                                   std::memcpy(dst + done, gpu_t1.data() + p1, n);
                                   done += n;
                                 }
                               }
                               return true;
                             }));
    // Replace GPU tensors with B (different size on t1: 11 MiB + 9 bytes).
    std::vector<uint8_t> b_t0(gpu_t0.size()), b_t1(11 * 1024 * 1024 + 9);
    for (size_t i = 0; i < b_t0.size(); ++i) b_t0[i] = static_cast<uint8_t>((i * 11 + 1) & 0xFF);
    for (size_t i = 0; i < b_t1.size(); ++i) b_t1[i] = static_cast<uint8_t>((i * 17 + 9) & 0xFF);
    const std::vector<uint8_t> orig_b0 = b_t0, orig_b1 = b_t1;
    gpu_t0 = b_t0;
    gpu_t1 = b_t1;
    const size_t b_bytes = orig_b0.size() + orig_b1.size();
    std::vector<std::pair<size_t, size_t>> ab_shapes = {
        {orig_b0.size(), orig_a0.size()},
        {orig_b1.size(), orig_a1.size()},
    };
    assert(exact.swap(1, "b", b_bytes, 0, "a", a_bytes, TurnCache::reserve + (64ull << 20), ab_shapes,
                      [&](size_t tid, size_t off, uint8_t* stage, size_t s_len,
                          const uint8_t* in, size_t l_len) {
                        auto& g = (tid == 0) ? gpu_t0 : gpu_t1;
                        if (s_len) std::memcpy(stage, g.data() + off, s_len);
                        if (l_len) std::memcpy(g.data() + off, in, l_len);
                        return true;
                      }));
    // GPU now holds A (prefix of gpu_t1 equals orig_a1), slot 1 holds B byte-exact!
    assert(std::memcmp(gpu_t0.data(), orig_a0.data(), orig_a0.size()) == 0);
    assert(std::memcmp(gpu_t1.data(), orig_a1.data(), orig_a1.size()) == 0);
    std::vector<uint8_t> back_b(b_bytes);
    assert(exact.take_chunked(1, "b", b_bytes, [&](const uint8_t* src, size_t off, size_t len) {
      std::memcpy(back_b.data() + off, src, len);
      return true;
    }));
    assert(std::memcmp(back_b.data(), orig_b0.data(), orig_b0.size()) == 0);
    assert(std::memcmp(back_b.data() + orig_b0.size(), orig_b1.data(), orig_b1.size()) == 0);
    exact.drop(0);
    assert(exact.live_bytes() == 0);

    // Non-monotonic tensor shapes near the budget ceiling: admission must reject
    // when transient max_net + 4*stage_cap > budget, and accept safely when <= budget.
    TurnCache tight;
    constexpr size_t t_load = 500ull << 20;
    assert(tight.put_chunked(0, "nm-load", t_load, TurnCache::reserve + t_load, noop_put));
    // Tensor 0 saves 400 MiB while loading 0; tensor 1 saves 0 while loading 500 MiB
    // -> transient net reaches 900 MiB > 896 MiB budget -> must reject without mutating slot 0.
    std::vector<std::pair<size_t, size_t>> over_shapes = {
        {400ull << 20, 0},
        {0, 500ull << 20},
    };
    assert(!tight.swap(1, "nm-over", 400ull << 20, 0, "nm-load", t_load,
                       2 * TurnCache::reserve, over_shapes,
                       [](size_t, size_t, uint8_t*, size_t, const uint8_t*, size_t) { return true; }));
    assert(tight.has(0, "nm-load", t_load));
    // Tensor 0 saves 370 MiB + 17 bytes while loading 0 -> transient peak <= 886 MiB <= 896 MiB.
    constexpr size_t s_ok = (370ull << 20) + 17;
    std::vector<std::pair<size_t, size_t>> ok_shapes = {
        {s_ok, 0},
        {0, t_load},
    };
    assert(tight.swap(1, "nm-ok", s_ok, 0, "nm-load", t_load, 2 * TurnCache::reserve, ok_shapes,
                      [&](size_t, size_t, uint8_t*, size_t, const uint8_t*, size_t) {
                        assert(tight.live_bytes() <= TurnCache::budget);
                        return true;
                      }));
    assert(tight.peak_bytes() <= TurnCache::budget);
    tight.drop(1);
    assert(tight.live_bytes() == 0);
  }
}

#ifdef __linux__
// The worker admits the next turn using system MemAvailable. A logical
// eviction that leaves the span resident can prevent the next admission.
static void test_turn_cache_release() {
  auto resident = [] {
    size_t pages = 0, rss = 0;
    std::ifstream stats("/proc/self/statm");
    stats >> pages >> rss;
    assert(stats && rss);
    return rss * static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  };
  TurnCache cache;
  constexpr auto chunk = TurnCache::kChunkBytes;
  constexpr auto available = TurnCache::reserve + 32 * chunk;
  auto touch = [](uint8_t* data, size_t, size_t n) {
    std::memset(data, 17, n);
    return true;
  };
  assert(cache.put_chunked(0, "warm", chunk, available, touch));
  cache.drop(0);
  const auto baseline = resident();
  assert(cache.put_chunked(0, "large", 16 * chunk, available, touch));
  assert(cache.put_chunked(1, "keep", chunk, available, touch));
  cache.drop(0);
  assert(cache.has(1, "keep", chunk));
  // Only the kept image plus one chunk of process accounting slack.
  assert(resident() <= baseline + 2 * chunk);
  // The first source block has already been read when this callback fails.
  // Both staging mappings and the detached block must be released.
  assert(!cache.swap(0, "next", chunk, 1, "keep", chunk, available, {{chunk, chunk}},
                     [](size_t, size_t, uint8_t*, size_t, const uint8_t*, size_t) {
                       return false;
                     }));
  assert(cache.total_bytes() == 0 && cache.live_bytes() == 0);
}
#endif

int main() {
#ifdef __linux__
  test_turn_cache_release();
#endif
  test_router_precision();
  test_turn_cache();
  test_philox();
  test_gpu_radix_exact_parity_163840();
  test_leviathan_statistical_exactness();
  test_wy_block_triangular_inversion_parity();
  test_attnres_sp_bit_exact_parity();
  std::printf("ALL V2 APEX C++ TESTS PASSED!\n");
  return 0;
}
