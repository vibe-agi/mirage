// The M7 token-sampler definition on the host (runtime/backends/deepseek_v4_ffn/include/.../sampler.hpp), for the GLM
// sampling gates: `reference` is a copy of the DeepSeek CPU reference (deepseek_v4_ffn/tests/sampler_test.cu, "the
// definition, literally": a full sort per draw), kept here so the DeepSeek tests stay untouched; `Nucleus` evaluates
// the same definition for many draws from one row (the nucleus depends only on the row, temperature, top_p and top_k;
// a draw adds (seed, position) -> u -> the inverse CDF in id order), checked against `reference` in
// sample_host_test.cpp. Arithmetic: sampler_math.cuh (host path), so compile with -ffp-contract=off.
// Also: the chi-square goodness-of-fit used by gate 4 (regularized upper incomplete gamma).
#pragma once

#include "mirage/backends/deepseek_v4_ffn/sampler.hpp"
#include "sampler_math.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace glm53_m7 {

namespace v4 = mirage::backends::deepseek_v4_ffn;
namespace math = v4::sampler_math;
using u64 = std::uint64_t;
inline constexpr float kInf = std::numeric_limits<float>::infinity();

struct Reference {
  std::int64_t token{}, greedy{};
  float max_logit{};
  std::uint32_t positive{};
  u64 total_mass{}, kept_mass{}, threshold{}, nucleus_mass{}, draw{};
  std::uint32_t boundary_key{}, boundary_id{}, nucleus_count{};
  bool sampled{}, degenerate{};
};

// The definition, literally (DeepSeek sampler_test.cu `reference`, unchanged).
inline Reference reference(const std::vector<float>& x, const v4::SamplerParams& p) {
  Reference r;
  const int vocab = static_cast<int>(x.size());
  float best = -kInf;
  int best_index = vocab;
  for (int i = 0; i < vocab; ++i)
    if (x[i] > best || (x[i] == best && i < best_index)) {
      best = x[i];
      best_index = i;
    }
  r.greedy = best_index < vocab ? best_index : 0;
  r.max_logit = best;
  r.token = r.greedy;
  if (!(p.mode == 1 && p.temperature > 0.0F)) return r;
  if (!(best > -kInf)) {
    r.degenerate = true;
    return r;
  }
  r.sampled = true;
  const float inv = math::inverse_temperature(p.temperature);
  std::vector<std::uint32_t> key(x.size());
  std::vector<int> order;
  for (int i = 0; i < vocab; ++i) {
    key[i] = math::weight_key(x[i], best, inv);
    if (key[i] != 0) order.push_back(i);
  }
  std::sort(order.begin(), order.end(), [&](int a, int b) { return key[a] != key[b] ? key[a] > key[b] : a < b; });
  std::vector<u64> prefix(order.size() + 1, 0);
  for (std::size_t j = 0; j < order.size(); ++j) prefix[j + 1] = prefix[j] + math::key_mass(key[order[j]]);
  const auto positive = order.size();
  r.positive = static_cast<std::uint32_t>(positive);
  r.total_mass = prefix[positive];
  const std::size_t kept = p.top_k != 0 && p.top_k < positive ? p.top_k : positive;
  r.kept_mass = prefix[kept];
  r.threshold = math::nucleus_threshold(math::top_p_24(p.top_p), r.kept_mass);
  std::size_t n = 1;
  while (prefix[n] < r.threshold) ++n;
  r.nucleus_count = static_cast<std::uint32_t>(n);
  r.nucleus_mass = prefix[n];
  r.boundary_id = static_cast<std::uint32_t>(order[n - 1]);
  r.boundary_key = key[order[n - 1]];
  r.draw = math::draw(p.seed, p.position, r.nucleus_mass);
  std::vector<char> member(x.size(), 0);
  for (std::size_t j = 0; j < n; ++j) member[order[j]] = 1;
  u64 acc = 0;
  for (int i = 0; i < vocab; ++i) {
    if (!member[i]) continue;
    acc += math::key_mass(key[i]);
    if (acc > r.draw) {
      r.token = i;
      break;
    }
  }
  return r;
}

// One row and one (mode, T, top_p, top_k): the nucleus in id order with cumulative masses, for many draws.
struct Nucleus {
  bool sampled{};
  std::int64_t greedy{};
  std::vector<int> ids;  // nucleus members, ascending id
  std::vector<u64> cum;  // cum[j] = mass of ids[0 .. j]
  std::vector<u64> mass; // q of ids[j]
  u64 nucleus_mass{}, total_mass{}, kept_mass{}, threshold{};
  std::uint32_t positive{}, count{};

  // The token for (seed, position): definition steps 7-8.
  [[nodiscard]] std::int64_t draw(u64 seed, u64 position) const {
    if (!sampled) return greedy;
    const u64 u = math::draw(seed, position, nucleus_mass);
    const auto it = std::upper_bound(cum.begin(), cum.end(), u);  // first cumulative mass > u
    return ids[static_cast<std::size_t>(it - cum.begin())];
  }
  [[nodiscard]] double probability(std::size_t j) const {
    return static_cast<double>(mass[j]) / static_cast<double>(nucleus_mass);
  }
};

inline Nucleus nucleus(const std::vector<float>& x, const v4::SamplerParams& p) {
  // The draw-independent part of `reference` (it ignores seed and position).
  v4::SamplerParams q = p;
  q.seed = 0;
  q.position = 0;
  const Reference r = reference(x, q);
  Nucleus nu;
  nu.greedy = r.greedy;
  nu.sampled = r.sampled;
  if (!r.sampled) return nu;
  nu.nucleus_mass = r.nucleus_mass;
  nu.total_mass = r.total_mass;
  nu.kept_mass = r.kept_mass;
  nu.threshold = r.threshold;
  nu.positive = r.positive;
  nu.count = r.nucleus_count;
  const float inv = math::inverse_temperature(p.temperature);
  const float best = r.max_logit;
  // members: key > boundary key, or key == boundary key and id <= boundary id (the sorted order's first n)
  u64 acc = 0;
  for (int i = 0; i < static_cast<int>(x.size()); ++i) {
    const std::uint32_t key = math::weight_key(x[i], best, inv);
    if (key == 0) continue;
    if (key > r.boundary_key || (key == r.boundary_key && static_cast<std::uint32_t>(i) <= r.boundary_id)) {
      const u64 m = math::key_mass(key);
      acc += m;
      nu.ids.push_back(i);
      nu.mass.push_back(m);
      nu.cum.push_back(acc);
    }
  }
  return nu;
}

// ---- chi-square goodness of fit ----
// Regularized upper incomplete gamma Q(a, x) (series below a + 1, Lentz continued fraction above).
inline double gamma_q(double a, double x) {
  if (x <= 0.0) return 1.0;
  const double gln = std::lgamma(a);
  if (x < a + 1.0) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 100000; ++n) {
      ap += 1.0;
      del *= x / ap;
      sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
    }
    return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
  }
  const double tiny = 1e-300;
  double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
  for (int i = 1; i < 100000; ++i) {
    const double an = -i * (i - a);
    b += 2.0;
    d = an * d + b;
    if (std::fabs(d) < tiny) d = tiny;
    c = b + an / c;
    if (std::fabs(c) < tiny) c = tiny;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) < 1e-15) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

struct ChiSquare {
  double chi2{}, p_value{}, worst_sigma{};  // worst |count - e| / sqrt(n p (1 - p)) over bins expecting >= 50
  int dof{}, bins{}, pooled{};               // pooled: categories that share a bin (alone they expect < 5)
  long long outside{};                       // draws outside the support (probability 0): always a failure
};

// counts[c] observed for categories with probabilities prob[c] (summing to 1); `outside` draws fell on probability-0
// categories. Categories are taken in descending probability and consecutive ones pooled into bins of expected count
// >= 5 (a category that alone expects >= 5 is its own bin; a short last bin joins the one before): a flat distribution
// over 10^5 tokens still gets thousands of bins, and bins group tokens of similar probability, which keeps the power
// against a wrong temperature or cut (pooling in id order would average those errors away). The per-bin deviation
// bound covers bins expecting >= 50, where the normal approximation holds (thousands of bins expecting 5 exceed
// 5 sigma by chance in the Poisson upper tail; the chi-square covers them).
inline ChiSquare chi_square(const std::vector<double>& prob, const std::vector<long long>& counts, long long outside) {
  ChiSquare cs;
  cs.outside = outside;
  long long n = outside;
  for (long long c : counts) n += c;
  std::vector<std::size_t> order(prob.size());
  for (std::size_t c = 0; c < order.size(); ++c) order[c] = c;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return prob[a] > prob[b]; });
  std::vector<std::pair<double, double>> bins;  // (expected, observed)
  double be = 0.0, bo = 0.0;
  int members = 0;
  for (const std::size_t c : order) {
    be += prob[c] * static_cast<double>(n);
    bo += static_cast<double>(counts[c]);
    ++members;
    if (be >= 5.0) {
      bins.emplace_back(be, bo);
      if (members > 1) cs.pooled += members;
      be = bo = 0.0;
      members = 0;
    }
  }
  if (members > 0) {
    cs.pooled += members;
    if (!bins.empty()) {
      bins.back().first += be;
      bins.back().second += bo;
    } else {
      bins.emplace_back(be, bo);
    }
  }
  for (const auto& [e, o] : bins)
    if (e > 0.0) {
      cs.chi2 += (o - e) * (o - e) / e;
      const double q = e / static_cast<double>(n), sd = std::sqrt(static_cast<double>(n) * q * (1.0 - q));
      if (e >= 50.0 && sd > 0.0) cs.worst_sigma = std::max(cs.worst_sigma, std::fabs(o - e) / sd);
    }
  cs.bins = static_cast<int>(bins.size());
  cs.dof = std::max(1, cs.bins - 1);
  cs.p_value = cs.bins > 1 ? gamma_q(0.5 * cs.dof, 0.5 * cs.chi2) : 1.0;
  return cs;
}

}  // namespace glm53_m7
