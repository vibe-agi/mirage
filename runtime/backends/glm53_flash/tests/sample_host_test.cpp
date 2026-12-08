// CPU tests of the GLM sampled decoding (no GPU): the code the kernels run (sample_core.h) and the host M7 reference
// (m7_reference.hpp), docs/plans/glm-sampling-design.md §9 U2 / U3 plus:
//   1. Philox4x32-10 known-answer vectors (Random123, as deepseek_v4_ffn/tests/sampler_test.cu);
//   2. the many-draws path (Nucleus::draw) equals the literal definition (reference) on random and adversarial rows,
//      parameters, seeds and positions, at the GLM vocabulary (154,880) and small ones;
//   3. chi-square tooling: 20,000 reference draws per setting fit q_i / N (p > 0.001, < 5 sigma), and a negative
//      control (draws at one temperature tested against another's distribution) is rejected;
//   4. the full-row exchange's chunking and gather_rows counts (every verifying row moves, <= 1 MiB per call) and the
//      assembly's index mapping, with stale rows past the cutoff;
//   5. the per-row parameters (mode past the cutoff, position p0 + r + 1);
//   6. the acceptance walk against an independent statement of the stop rule, exhaustively for small widths;
//   7. Theorem 2 on a toy model whose logits are a hash of the prefix: speculative decoding with arbitrary drafts,
//      widths and cutoffs emits exactly the sequential position-keyed draws; both first-token paths draw the same
//      token at the same position; a continued session draws what a fresh run draws.
// Build (local or build.sh): g++ -O2 -std=c++20 -ffp-contract=off -Ibackend/include -Isampler/include -Isampler/src
#include "m7_reference.hpp"
#include "mirage/backends/glm53_flash/sample_core.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

namespace m7 = glm53_m7;
namespace sc = glm53_sample;
using u64 = std::uint64_t;
constexpr int kGlmVocab = 154880, kWorld = 4, kSlice = kGlmVocab / kWorld;
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) {
    if (++failures <= 20) std::printf("FAIL %s\n", what.c_str());
  }
}

std::vector<float> llm_logits(std::mt19937_64& rng, int vocab, float sigma, int spikes) {
  std::normal_distribution<float> normal(0.0F, sigma);
  std::vector<float> x(vocab);
  for (auto& v : x) v = normal(rng);
  std::uniform_int_distribution<int> pick(0, vocab - 1);
  std::uniform_real_distribution<float> lift(3.0F, 16.0F);
  for (int i = 0; i < spikes; ++i) x[pick(rng)] += lift(rng);
  return x;
}

m7::v4::SamplerParams params(float t, float p, std::uint32_t k, u64 seed = 0, u64 position = 0) {
  m7::v4::SamplerParams q{};
  q.mode = 1;
  q.temperature = t;
  q.top_p = p;
  q.top_k = k;
  q.seed = seed;
  q.position = position;
  return q;
}

// ---- 1 ----
void test_philox() {
  struct Kat {
    std::array<std::uint32_t, 6> in;
    std::array<std::uint32_t, 4> out;
  };
  const Kat kats[]{
      {{0, 0, 0, 0, 0, 0}, {0x6627e8d5U, 0xe169c58dU, 0xbc57ac4cU, 0x9b00dbd8U}},
      {{0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU},
       {0x408f276dU, 0x41c83b0eU, 0xa20bc7c6U, 0x6d5451fdU}},
      {{0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U, 0xa4093822U, 0x299f31d0U},
       {0xd16cfe09U, 0x94fdccebU, 0x5001e420U, 0x24126ea1U}}};
  int bad = 0;
  for (const auto& k : kats) {
    std::uint32_t out[4];
    m7::math::philox4x32_10(k.in.data(), k.in.data() + 4, out);
    for (int j = 0; j < 4; ++j) bad += out[j] != k.out[j];
  }
  expect(bad == 0, "philox known-answer vectors");
  // u = floor(R * N / 2^128) stays in [0, N)
  std::mt19937_64 rng(3);
  int range = 0;
  for (int i = 0; i < 100000; ++i) {
    const u64 n = 1 + (rng() >> (rng() % 64));
    range += m7::math::draw(rng(), rng(), n) >= n;
  }
  expect(range == 0, "draw in [0, N)");
  std::printf("1. philox: %d known-answer word mismatches, %d out-of-range draws\n", bad, range);
}

// ---- 2 ----
void test_reference_paths() {
  std::mt19937_64 rng(0x6c6d);
  struct Case {
    std::string name;
    std::vector<float> x;
    m7::v4::SamplerParams p;
  };
  std::vector<Case> cases;
  const float temps[]{1e-9F, 1e-5F, 0.01F, 0.3F, 0.6F, 0.7F, 1.0F, 1.5F, 3.0F, 100.0F};
  const float tops[]{1.0F, 0.999F, 0.99F, 0.95F, 0.9F, 0.5F, 0.1F, 1e-9F};
  const std::uint32_t ks[]{0, 0, 1, 2, 20, 40, 512, 1024, 1025, 5000, 154879, 154880, 0xffffffffU};
  auto pick = [&](const auto& a) { return a[std::uniform_int_distribution<std::size_t>(0, std::size(a) - 1)(rng)]; };
  {  // adversarial rows at the GLM vocabulary
    std::vector<float> flat(kGlmVocab, 0.25F);
    cases.push_back({"flat-topp0.5", flat, params(1.0F, 0.5F, 0)});
    cases.push_back({"flat-topk100", flat, params(1.0F, 1.0F, 100)});
    auto ties = llm_logits(rng, kGlmVocab, 2.0F, 0);
    for (int i = 0; i < 50; ++i) ties[rng() % kGlmVocab] = 12.0F;
    for (int w = 1; w < kWorld; ++w) ties[w * kSlice - 1] = ties[w * kSlice] = 12.0F;  // ties across shard boundaries
    cases.push_back({"top-ties", ties, params(1.0F, 0.95F, 0)});
    cases.push_back({"top-ties-topk10", ties, params(1.0F, 1.0F, 10)});
    auto specials = llm_logits(rng, kGlmVocab, 2.5F, 12);
    for (int i = 0; i < 400; ++i) specials[rng() % kGlmVocab] = -m7::kInf;
    for (int i = 0; i < 400; ++i) specials[rng() % kGlmVocab] = kNan;
    cases.push_back({"neg-inf-nan", specials, params(1.0F, 0.95F, 0)});
    auto plus = specials;
    plus[77] = m7::kInf;
    plus[kGlmVocab - 1] = m7::kInf;
    cases.push_back({"two-pos-inf", plus, params(1.0F, 1.0F, 0)});
    cases.push_back({"all-neg-inf", std::vector<float>(kGlmVocab, -m7::kInf), params(1.0F, 0.95F, 0)});
    cases.push_back({"all-nan", std::vector<float>(kGlmVocab, kNan), params(1.0F, 0.95F, 0)});
    auto quant = llm_logits(rng, kGlmVocab, 3.0F, 20);
    for (auto& v : quant) v = std::round(v * 4.0F) / 4.0F;
    cases.push_back({"quantized", quant, params(0.7F, 0.95F, 0)});
  }
  for (int c = 0; c < 60; ++c) {
    const bool small = c % 3 == 2;
    const int vocab = small ? 1 + static_cast<int>(rng() % 5000) : kGlmVocab;
    auto x = llm_logits(rng, vocab, pick(std::array<float, 4>{0.5F, 1.5F, 2.5F, 4.0F}), static_cast<int>(rng() % 40));
    cases.push_back({"random-" + std::to_string(c), std::move(x), params(pick(temps), pick(tops), pick(ks))});
  }
  long long draws = 0, bad = 0;
  for (const Case& cs : cases) {
    const m7::Nucleus nu = m7::nucleus(cs.x, cs.p);
    for (int d = 0; d < 24; ++d) {
      m7::v4::SamplerParams q = cs.p;
      q.seed = rng();
      q.position = rng() >> (rng() % 64);
      const auto lit = m7::reference(cs.x, q).token;
      const auto fast = nu.draw(q.seed, q.position);
      ++draws;
      if (lit != fast) {
        ++bad;
        expect(false, "nucleus draw != literal reference (" + cs.name + ")");
      }
    }
  }
  std::printf("2. reference paths: %zu rows, %lld draws, %lld fast/literal mismatches\n", cases.size(), draws, bad);
}

// ---- 3 ----
// 20,000 draws of `drawn` (seeds seed0 ..) judged against `judged`'s exact distribution
m7::ChiSquare fit(const m7::Nucleus& drawn, const m7::Nucleus& judged, u64 seed0) {
  std::map<int, std::size_t> slot;
  for (std::size_t j = 0; j < judged.ids.size(); ++j) slot[judged.ids[j]] = j;
  std::vector<long long> counts(judged.ids.size(), 0);
  long long outside = 0;
  for (int j = 0; j < 20000; ++j) {
    const auto it = slot.find(static_cast<int>(drawn.draw(seed0 + j, 4242)));
    if (it == slot.end()) ++outside;
    else ++counts[it->second];
  }
  std::vector<double> prob(judged.ids.size());
  for (std::size_t j = 0; j < prob.size(); ++j) prob[j] = judged.probability(j);
  return m7::chi_square(prob, counts, outside);
}

void test_chi_square() {
  std::mt19937_64 rng(0x6368);
  struct S {
    float t, p;
    std::uint32_t k;
  };
  struct Row {
    const char* name;
    std::vector<float> x;
  };
  const Row rows[]{{"peaked", llm_logits(rng, kGlmVocab, 2.5F, 20)}, {"broad", llm_logits(rng, kGlmVocab, 1.0F, 0)}};
  for (const Row& row : rows)
    for (const S s : {S{0.6F, 0.95F, 0}, S{0.7F, 0.95F, 0}, S{1.0F, 1.0F, 0}, S{1.0F, 0.95F, 20}, S{1.5F, 0.9F, 0}}) {
      const m7::Nucleus nu = m7::nucleus(row.x, params(s.t, s.p, s.k));
      const auto cs = fit(nu, nu, 1000);
      const bool ok = cs.outside == 0 && cs.p_value > 0.001 && cs.worst_sigma < 5.0;
      std::printf("3. chi-square %s T=%.1f top_p=%.2f top_k=%u: nucleus %u, %d bins (%d pooled), chi2 %.1f dof %d "
                  "p %.3f worst %.2f sigma %s\n", row.name, s.t, s.p, s.k, nu.count, cs.bins, cs.pooled, cs.chi2,
                  cs.dof, cs.p_value, cs.worst_sigma, ok ? "ok" : "FAIL");
      expect(ok, "chi-square on reference draws");
    }
  // negative controls: the test must reject draws from a neighbouring distribution
  const auto control = [&](const char* name, const std::vector<float>& x, const m7::v4::SamplerParams& a,
                           const m7::v4::SamplerParams& b) {
    const auto cs = fit(m7::nucleus(x, a), m7::nucleus(x, b), 77);
    const bool rejected = cs.outside > 0 || cs.p_value < 1e-6 || cs.worst_sigma > 5.0;
    std::printf("3. negative control %s: chi2 %.1f p %.3g worst %.1f sigma outside %lld -> %s\n", name, cs.chi2,
                cs.p_value, cs.worst_sigma, cs.outside, rejected ? "rejected (ok)" : "NOT REJECTED");
    expect(rejected, std::string("chi-square negative control ") + name);
  };
  control("T=1.0 vs T=0.7 (top_p 0.95)", rows[0].x, params(1.0F, 0.95F, 0), params(0.7F, 0.95F, 0));
  control("same support: T=1.0 vs T=0.7 (broad, top_k 20)", rows[1].x, params(1.0F, 1.0F, 20), params(0.7F, 1.0F, 20));
  control("flat tail: T=1.5 vs T=1.0 (broad, top_p 0.9 vs 1.0)", rows[1].x, params(1.5F, 0.9F, 0),
          params(1.0F, 1.0F, 0));
  expect(std::fabs(m7::gamma_q(1.0, 2.0) - std::exp(-2.0)) < 1e-12, "gamma_q(1, x) = exp(-x)");
  expect(std::fabs(m7::gamma_q(5.0, 100.0)) < 1e-30, "gamma_q tail");
}

// ---- 4 / 5 / 6 ----
void test_core() {
  // chunking: every verifying row moves; one call stays within the ring's 1 MiB slot
  int bad = 0;
  for (int R = 1; R <= 16; ++R) {
    int covered = 0;
    for (int c = 0; c < sc::chunks(R); ++c) {
      bad += sc::chunk_rows(R, c) < 1 || sc::chunk_rows(R, c) > sc::kChunkRows;
      bad += static_cast<long long>(sc::chunk_rows(R, c)) * kSlice * 4 > (1LL << 20);
      covered += sc::chunk_rows(R, c);
    }
    bad += covered != R || sc::chunks(R) > sc::kMaxChunks;
    for (int lim = 1; lim <= R; ++lim)
      for (int c = 0; c < sc::chunks(R); ++c) {
        const int first = sc::chunk_first(c), cnt = sc::chunk_count(lim, R, c);
        bad += cnt < 1 || cnt > sc::chunk_rows(R, c);
        for (int r = first; r < first + sc::chunk_rows(R, c); ++r)
          bad += r < lim && r >= first + cnt;  // a verifying row left behind
      }
    int act = 5;
    bad += sc::active_rows(nullptr, R) != R || sc::active_rows(&act, R) != std::min(5, R);
    act = 0;
    bad += sc::active_rows(&act, R) != 1;
  }
  expect(bad == 0, "chunking / counts");
  // assembly mapping with gather_rows' stale rows
  int abad = 0;
  std::mt19937_64 rng(5);
  for (int R : {2, 5, 6, 7, 8, 9, 12, 16})
    for (int lim = 1; lim <= R; ++lim) {
      const int vr = 7, V = kWorld * vr;
      std::vector<float> logits(static_cast<std::size_t>(kWorld) * R * vr);  // [rank][row][vr] (each rank's buffer)
      for (auto& v : logits) v = static_cast<float>(rng() % 1000);
      std::vector<float> full(static_cast<std::size_t>(R) * V, -1.0F);
      for (int c = 0; c < sc::chunks(R); ++c) {
        const int first = sc::chunk_first(c), rc = sc::chunk_rows(R, c), cnt = sc::chunk_count(lim, R, c);
        std::vector<float> g(static_cast<std::size_t>(kWorld) * rc * vr, -7.0F);  // stale bytes past cnt
        for (int w = 0; w < kWorld; ++w)  // the all-gather: rank w's rows [first, first + cnt) at w * rc * vr
          for (int r = 0; r < cnt; ++r)
            for (int i = 0; i < vr; ++i)
              g[sc::gathered_index(w, rc, vr, r, i)] = logits[(static_cast<std::size_t>(w) * R + first + r) * vr + i];
        for (int w = 0; w < kWorld; ++w)  // the assemble kernel's mapping, r < *cnt
          for (int r = 0; r < cnt; ++r)
            for (int i = 0; i < vr; ++i)
              full[sc::full_index(V, first + r, w, vr, i)] = g[sc::gathered_index(w, rc, vr, r, i)];
      }
      for (int r = 0; r < lim; ++r)  // every verifying row is the ranks' slices in rank order
        for (int w = 0; w < kWorld; ++w)
          for (int i = 0; i < vr; ++i)
            abad += full[static_cast<std::size_t>(r) * V + w * vr + i] !=
                    logits[(static_cast<std::size_t>(w) * R + r) * vr + i];
    }
  expect(abad == 0, "assembly mapping");
  // per-row parameters
  int pbad = 0;
  for (int lim = 1; lim <= 16; ++lim)
    for (int r = 0; r < 16; ++r) {
      pbad += sc::row_mode(1, r, lim) != (r < lim ? 1U : 0U);
      pbad += sc::row_mode(0, r, lim) != 0U;
      pbad += sc::row_position(1000, r) != 1001ULL + r;
    }
  pbad += sc::row_position(0x7fffffff, 15) != 0x7fffffffULL + 16;
  expect(pbad == 0, "per-row parameters");
  // the acceptance walk vs an independent statement: e = the first r with r + 1 >= lim or tok[r + 1] != t_r
  long long cases = 0, wbad = 0;
  for (int lim = 1; lim <= 9; ++lim)
    for (int trial = 0; trial < 4000; ++trial) {
      int tok[16], t[16];
      for (int r = 0; r < 16; ++r) {
        t[r] = static_cast<int>(rng() % 3);
        tok[r] = static_cast<int>(rng() % 3);
      }
      if (trial % 4 == 0)  // all drafts right
        for (int r = 1; r < 16; ++r) tok[r] = t[r - 1];
      if (trial % 4 == 1) {  // right up to a mismatch at a chosen row
        const int m = 1 + static_cast<int>(rng() % 15);
        for (int r = 1; r < 16; ++r) tok[r] = r == m ? t[r - 1] + 1 : t[r - 1];
      }
      int want = 0;
      for (int r = 0;; ++r) {
        if (r + 1 >= lim || tok[r + 1] != t[r]) {
          want = r;
          break;
        }
      }
      const int got = sc::accept(tok, lim, [&](int r) { return t[r]; });
      ++cases;
      wbad += got != want;
    }
  expect(wbad == 0, "acceptance walk");
  std::printf("4-6. core: chunking/count violations %d, assembly mismatches %d, parameter mismatches %d, "
              "acceptance walk %lld cases / %lld mismatches\n", bad, abad, pbad, cases, wbad);
}

// ---- 7 ----
// The toy model: logits at the position after `prefix` are a pure function of the prefix (row identity by
// construction), LLM-like over a small vocabulary.
struct Toy {
  int vocab = 48;
  std::vector<float> logits(const std::vector<int>& prefix) const {
    u64 h = sc::kFnvSeed;
    for (int t : prefix) h = sc::fnv_word(h, static_cast<std::uint32_t>(t));
    std::mt19937_64 rng(h);
    std::normal_distribution<float> normal(0.0F, 1.6F);
    std::vector<float> x(vocab);
    for (auto& v : x) v = normal(rng);
    x[rng() % vocab] += 3.0F;  // a likely continuation
    if (rng() % 4 == 0) x[rng() % vocab] += 2.0F;
    return x;
  }
};

std::int64_t draw_at(const Toy& toy, const std::vector<int>& prefix, const m7::v4::SamplerParams& p, u64 position) {
  m7::v4::SamplerParams q = p;
  q.position = position;
  return m7::reference(toy.logits(prefix), q).token;
}

// sequential (non-speculative) decoding: the token at position t is the draw from the logits after y[0 .. t)
std::vector<int> sequential(const Toy& toy, std::vector<int> y, int n, const m7::v4::SamplerParams& p) {
  std::vector<int> out;
  for (int i = 0; i < n; ++i) {
    const int t = static_cast<int>(draw_at(toy, y, p, y.size()));
    out.push_back(t);
    y.push_back(t);
  }
  return out;
}

// speculative decoding as the engine does it: the verify anchored at p0 = |history| - 1 holds tok[0] = the last
// committed token and drafts tok[1 ..]; row r (position p0 + r) sees history[0 .. p0) + tok[0 .. r] and draws at
// position p0 + r + 1 (sc::row_position); sc::accept decides; rows past the cutoff never matter.
std::vector<int> speculative(const Toy& toy, std::vector<int> hist, int n, const m7::v4::SamplerParams& p, int R,
                             std::mt19937_64& rng, int draft_mode, int* steps) {
  std::vector<int> out;
  *steps = 0;
  const auto truth = [&](const std::vector<int>& h, int k) { return sequential(toy, h, k, p); };
  while (static_cast<int>(out.size()) < n) {
    const int p0 = static_cast<int>(hist.size()) - 1;
    int tok[16];
    tok[0] = hist.back();
    // drafts: 0 garbage; 1 the true continuation with 1 in 3 replaced; 2 the true continuation with 1 in 5 replaced
    const auto ahead = draft_mode == 0 ? std::vector<int>{} : truth(hist, R - 1);
    for (int r = 1; r < R; ++r) {
      const bool flip = draft_mode == 0 || rng() % (draft_mode == 1 ? 3 : 5) == 0;
      tok[r] = flip ? static_cast<int>(rng() % toy.vocab) : ahead[r - 1];
    }
    const int active = 1 + static_cast<int>(rng() % R);  // the drafter's cutoff: independent of the draws
    const int lim = sc::active_rows(&active, R);
    std::int64_t t[16];
    for (int r = 0; r < lim; ++r) {
      std::vector<int> prefix(hist.begin(), hist.end() - 1);
      for (int j = 0; j <= r; ++j) prefix.push_back(tok[j]);
      t[r] = draw_at(toy, prefix, p, sc::row_position(p0, r));
    }
    const int e = sc::accept(tok, lim, [&](int r) { return static_cast<int>(t[r]); });
    for (int r = 0; r <= e; ++r) {
      out.push_back(static_cast<int>(t[r]));
      hist.push_back(static_cast<int>(t[r]));
    }
    ++*steps;
  }
  out.resize(n);
  return out;
}

void test_theorem2() {
  const Toy toy;
  std::mt19937_64 rng(0x7432);
  struct S {
    float t, p;
    std::uint32_t k;
  };
  long long runs = 0, bad = 0, nonvacuous = 0, steps_total = 0, tokens_total = 0;
  int path_bad = 0, cont_bad = 0;
  for (const S s : {S{0.6F, 0.95F, 0}, S{0.7F, 0.95F, 0}, S{1.0F, 1.0F, 0}, S{1.0F, 0.95F, 5}, S{1.5F, 0.9F, 0}})
    for (u64 seed : {1ULL, 2ULL, 3ULL, 0xffffffffffffffffULL})
      for (int R : {2, 5, 8, 9}) {
        const auto p = params(s.t, s.p, s.k, seed);
        std::vector<int> prompt;
        for (int i = 0; i < 6; ++i) prompt.push_back(static_cast<int>(rng() % toy.vocab));
        const auto ref = sequential(toy, prompt, 40, p);
        m7::v4::SamplerParams g = p;
        g.mode = 0;
        nonvacuous += ref != sequential(toy, prompt, 40, g);
        for (int mode = 0; mode < 3; ++mode) {
          int steps = 0;
          const auto spec = speculative(toy, prompt, 40, p, R, rng, mode, &steps);
          ++runs;
          steps_total += steps;
          tokens_total += 40;
          if (spec != ref) {
            ++bad;
            expect(false, "speculative != sequential");
          }
        }
        // first-token paths: path 1 (prefill, then the draw at state[1] = |prompt|) and path 2 (a verify anchored at
        // the last prompt token, p0 = |prompt| - 1, row 0) draw at the same position from the same logits
        const auto path1 = draw_at(toy, prompt, p, prompt.size());
        const int p0 = static_cast<int>(prompt.size()) - 1;
        const auto path2 = draw_at(toy, prompt, p, sc::row_position(p0, 0));
        path_bad += path1 != path2 || path1 != ref[0] || sc::row_position(p0, 0) != prompt.size();
        // a continued session: prompt + ref[0 .. 10) as a fresh prompt draws ref[10 ..]
        std::vector<int> longer = prompt;
        longer.insert(longer.end(), ref.begin(), ref.begin() + 10);
        cont_bad += sequential(toy, longer, 30, p) != std::vector<int>(ref.begin() + 10, ref.end());
      }
  expect(path_bad == 0, "first-token paths");
  expect(cont_bad == 0, "continued session");
  expect(nonvacuous > 0, "sampling differs from greedy somewhere");
  std::printf("7. theorem 2: %lld speculative runs (%.2f tokens/step), %lld differ from sequential; first-token path "
              "mismatches %d; continued-session mismatches %d; %lld of 80 settings differ from greedy\n",
              runs, static_cast<double>(tokens_total) / static_cast<double>(steps_total), bad, path_bad, cont_bad,
              nonvacuous);
}

}  // namespace

int main() {
  test_philox();
  test_reference_paths();
  test_chi_square();
  test_core();
  test_theorem2();
  std::printf("%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
