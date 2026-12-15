// GPU unit tests of the GLM sampled decoding on one GB10 (docs/plans/glm-sampling-design.md §9):
//   U0  mirage_deepseek_v4_sample (the M7 device sampler) at the GLM vocabulary (154,880) equals the host reference
//       (m7_reference.hpp) in the token and every trace field, over random LLM-like and adversarial rows (ties across
//       shard boundaries, quantized logits, NaN, +-inf, all -inf) and the parameter grid;
//   U1  the variant-A tail on an emulated TP4 verify: per-row parameters (sample_prep_rows), the chunked exchange
//       (each rank's first *cnt rows of a chunk at w * crows * vr, stale bytes elsewhere: RdmaGather::gather_rows),
//       sample_assemble, one draw per row: every verifying row's token equals the reference on the concatenated row
//       at position p0 + r + 1, for widths 2 .. 16 and every cutoff;
//   U2  advance_verify_sampled equals sample_core.h's walk (state, tok, n_pend, out_tok, stats, dlog);
//   U3  sample_prep_rows' parameters and chunk counts equal sample_core.h's;
//   T1  the one-row tail (sample_stage_row, a gathered row, the draw, sample_finish with and without set_next).
// Build (build.sh): nvcc $FLAGS -Xcompiler -ffp-contract=off backend/cuda/sample.cu sampler/src/sampler.cu
//   backend/tests/sample_test.cu -o bin/sample_test.   Run: sample_test [random cases, default 300]
#include "m7_reference.hpp"
#include "mirage/backends/glm53_flash/sample.h"
#include "mirage/backends/glm53_flash/sample_core.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace m7 = glm53_m7;
namespace sc = glm53_sample;
using Params = m7::v4::SamplerParams;
using Trace = m7::v4::SamplerTrace;
constexpr int kVocab = 154880, kWorld = 4, kSlice = kVocab / kWorld;
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}
void check(int e, const char* what) { check(static_cast<cudaError_t>(e), what); }

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok && ++failures <= 20) std::printf("FAIL %s\n", what.c_str());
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

Params params(float t, float p, std::uint32_t k, std::uint64_t seed, std::uint64_t position) {
  Params q{};
  q.mode = 1;
  q.temperature = t;
  q.top_p = p;
  q.top_k = k;
  q.seed = seed;
  q.position = position;
  return q;
}

struct Dev {
  float* logits{};
  Params* params{};
  void* ws{};
  long long* token{};
  Trace* trace{};
  Dev() {
    check(cudaMalloc(&logits, sizeof(float) * kVocab), "malloc");
    check(cudaMalloc(&params, sizeof(Params) * 16), "malloc");
    check(cudaMalloc(&ws, mirage_deepseek_v4_sampler_workspace_bytes(kVocab)), "malloc");
    check(cudaMalloc(&token, sizeof(long long) * 16), "malloc");
    check(cudaMalloc(&trace, sizeof(Trace)), "malloc");
  }
};

bool same_trace(const m7::Reference& r, const Trace& t) {
  if (t.token != r.token || t.greedy != r.greedy) return false;
  if (!r.sampled) return (t.flags & 1U) == 0 && ((t.flags & 2U) != 0) == r.degenerate;
  return (t.flags & 1U) != 0 && t.positive == r.positive && t.total_mass == r.total_mass &&
         t.kept_mass == r.kept_mass && t.threshold == r.threshold && t.nucleus_mass == r.nucleus_mass &&
         t.draw == r.draw && t.boundary_key == r.boundary_key && t.boundary_id == r.boundary_id &&
         t.nucleus_count == r.nucleus_count;
}

// ---- U0 ----
void u0(Dev& d, int random_cases) {
  std::mt19937_64 rng(0x5530);
  struct Case {
    std::string name;
    std::vector<float> x;
    Params p;
  };
  std::vector<Case> cases;
  const float temps[]{1e-4F, 0.3F, 0.6F, 0.7F, 1.0F, 1.5F, 3.0F};
  const float tops[]{0.3F, 0.9F, 0.95F, 0.99F, 0.999F, 1.0F};
  const std::uint32_t ks[]{0, 1, 20, 40, 512, 1024, 1025, 5000};
  auto pick = [&](const auto& a) { return a[std::uniform_int_distribution<std::size_t>(0, std::size(a) - 1)(rng)]; };
  auto rp = [&](float t, float p, std::uint32_t k) { return params(t, p, k, rng(), rng() >> (rng() % 64)); };
  {
    auto ties = llm_logits(rng, kVocab, 2.0F, 0);
    for (int w = 1; w < kWorld; ++w) ties[w * kSlice - 1] = ties[w * kSlice] = 14.0F;
    cases.push_back({"shard-boundary-ties", ties, rp(1.0F, 0.95F, 0)});
    cases.push_back({"shard-boundary-ties-k2", ties, rp(0.7F, 1.0F, 2)});
    auto q = llm_logits(rng, kVocab, 3.0F, 20);
    for (auto& v : q) v = std::round(v * 4.0F) / 4.0F;
    cases.push_back({"quantized", q, rp(0.7F, 0.95F, 0)});
    auto sp = llm_logits(rng, kVocab, 2.5F, 12);
    for (int i = 0; i < 400; ++i) sp[rng() % kVocab] = -m7::kInf;
    for (int i = 0; i < 400; ++i) sp[rng() % kVocab] = kNan;
    cases.push_back({"nan-neg-inf", sp, rp(1.0F, 0.95F, 0)});
    sp[kSlice + 5] = m7::kInf;
    cases.push_back({"pos-inf", sp, rp(1.0F, 1.0F, 0)});
    cases.push_back({"all-neg-inf", std::vector<float>(kVocab, -m7::kInf), rp(1.0F, 0.95F, 0)});
    cases.push_back({"all-nan", std::vector<float>(kVocab, kNan), rp(1.0F, 0.95F, 0)});
    cases.push_back({"flat", std::vector<float>(kVocab, 0.25F), rp(1.0F, 0.99F, 0)});
  }
  for (int c = 0; c < random_cases; ++c) {
    auto x = llm_logits(rng, kVocab, pick(std::array<float, 4>{0.8F, 1.5F, 2.5F, 4.0F}), static_cast<int>(rng() % 40));
    cases.push_back({"random-" + std::to_string(c), std::move(x), rp(pick(temps), pick(tops), pick(ks))});
  }
  int bad = 0, sampled = 0;
  for (const Case& cs : cases) {
    check(cudaMemcpy(d.logits, cs.x.data(), sizeof(float) * kVocab, cudaMemcpyHostToDevice), "up");
    check(cudaMemcpy(d.params, &cs.p, sizeof(Params), cudaMemcpyHostToDevice), "params");
    check(mirage_deepseek_v4_sample(d.logits, kVocab, d.params, d.ws, d.token, d.trace, nullptr), "sample");
    check(cudaDeviceSynchronize(), "sync");
    Trace t{};
    check(cudaMemcpy(&t, d.trace, sizeof t, cudaMemcpyDeviceToHost), "trace");
    const auto r = m7::reference(cs.x, cs.p);
    sampled += r.sampled;
    if (!same_trace(r, t)) {
      ++bad;
      expect(false, "U0 " + cs.name + ": device token " + std::to_string(t.token) + " reference " +
                        std::to_string(r.token));
    }
  }
  std::printf("U0 device M7 vs host reference: %zu cases (%d sampled), %d mismatches\n", cases.size(), sampled, bad);
}

// ---- U1 / U3 ----
void u1(Dev& d) {
  std::mt19937_64 rng(0x5531);
  int *state{}, *active{}, *cnt{};
  float *g{}, *full{};
  check(cudaMalloc(&state, 32 * 4), "malloc");
  check(cudaMalloc(&active, 4), "malloc");
  check(cudaMalloc(&cnt, sc::kMaxChunks * 4), "malloc");
  check(cudaMalloc(&g, sizeof(float) * kWorld * sc::kChunkRows * kSlice), "malloc");
  check(cudaMalloc(&full, sizeof(float) * 16 * kVocab), "malloc");
  long long rows_checked = 0;
  int bad = 0, pbad = 0;
  const float temps[]{0.6F, 0.7F, 1.0F, 1.5F};
  for (int R : {2, 5, 6, 7, 8, 9, 12, 16})
    for (int lim = 1; lim <= R; lim += (R > 9 ? 3 : 1)) {
      // the R rows' full logits and each rank's [R][vr] slice
      std::vector<std::vector<float>> rows(R);
      for (auto& r : rows) r = llm_logits(rng, kVocab, 2.0F, static_cast<int>(rng() % 20));
      const int p0 = static_cast<int>(rng() % 100000);
      Params tmpl = params(temps[rng() % 4], 0.95F, rng() % 3 == 0 ? 40U : 0U, rng(), 0);
      int hstate[32] = {};
      hstate[1] = p0;
      check(cudaMemcpy(state, hstate, sizeof hstate, cudaMemcpyHostToDevice), "state");
      check(cudaMemcpy(active, &lim, 4, cudaMemcpyHostToDevice), "active");
      Params* tp{};
      check(cudaMalloc(&tp, sizeof(Params)), "malloc");
      check(cudaMemcpy(tp, &tmpl, sizeof tmpl, cudaMemcpyHostToDevice), "tmpl");
      check(mirage_glm53_sample_prep_rows(state, active, R, tp, d.params, cnt, nullptr), "prep");
      check(cudaDeviceSynchronize(), "prep sync");
      // U3: the parameters and counts
      std::vector<Params> hp(R);
      int hc[sc::kMaxChunks] = {};
      check(cudaMemcpy(hp.data(), d.params, sizeof(Params) * R, cudaMemcpyDeviceToHost), "params down");
      check(cudaMemcpy(hc, cnt, sizeof hc, cudaMemcpyDeviceToHost), "cnt down");
      for (int r = 0; r < R; ++r)
        pbad += hp[r].mode != sc::row_mode(1, r, lim) || hp[r].position != sc::row_position(p0, r) ||
                hp[r].temperature != tmpl.temperature || hp[r].top_k != tmpl.top_k || hp[r].seed != tmpl.seed;
      for (int c = 0; c < sc::chunks(R); ++c) pbad += hc[c] != sc::chunk_count(lim, R, c);
      // the chunked exchange (gather_rows: the first cnt rows of each rank's part, stale bytes behind) + assembly
      for (int c = 0; c < sc::chunks(R); ++c) {
        const int first = sc::chunk_first(c), rc = sc::chunk_rows(R, c);
        std::vector<float> hg(static_cast<size_t>(kWorld) * rc * kSlice, 1e30F);  // stale
        for (int w = 0; w < kWorld; ++w)
          for (int r = 0; r < hc[c]; ++r)
            std::copy(rows[first + r].begin() + w * kSlice, rows[first + r].begin() + (w + 1) * kSlice,
                      hg.begin() + sc::gathered_index(w, rc, kSlice, r, 0));
        check(cudaMemcpy(g, hg.data(), sizeof(float) * hg.size(), cudaMemcpyHostToDevice), "g");
        check(mirage_glm53_sample_assemble(g, kWorld, rc, kSlice, first, cnt + c, full, nullptr), "assemble");
      }
      for (int r = 0; r < R; ++r)
        check(mirage_deepseek_v4_sample(full + static_cast<size_t>(r) * kVocab, kVocab, d.params + r, d.ws,
                                        d.token + r, nullptr, nullptr), "draw");
      check(cudaDeviceSynchronize(), "draws");
      long long tok[16];
      check(cudaMemcpy(tok, d.token, sizeof(long long) * R, cudaMemcpyDeviceToHost), "tokens");
      for (int r = 0; r < lim; ++r) {
        Params q = tmpl;
        q.position = sc::row_position(p0, r);
        const auto want = m7::reference(rows[r], q).token;
        ++rows_checked;
        if (tok[r] != want) {
          ++bad;
          expect(false, "U1 R=" + std::to_string(R) + " lim=" + std::to_string(lim) + " row " + std::to_string(r));
        }
      }
      cudaFree(tp);
    }
  expect(pbad == 0, "U3 parameters / counts");
  std::printf("U1 emulated TP4 verify rows: %lld verifying rows drawn, %d mismatches; U3 parameter/count "
              "mismatches %d\n", rows_checked, bad, pbad);
  cudaFree(state);
  cudaFree(active);
  cudaFree(cnt);
  cudaFree(g);
  cudaFree(full);
}

// ---- U2 ----
struct RowTokens {  // the draws as the walk's row -> token (a host / device functor: accept() is host / device)
  const long long* t;
  __host__ __device__ int operator()(int r) const { return static_cast<int>(t[r]); }
};

void u2() {
  std::mt19937_64 rng(0x5532);
  int *state{}, *out{}, *n_pend{}, *stats{}, *active{};
  float *out_lp{}, *cands{}, *dlog{};
  long long* row_tok{};
  check(cudaMalloc(&state, 32 * 4), "malloc");
  check(cudaMalloc(&out, 4096 * 4), "malloc");
  check(cudaMalloc(&out_lp, 4096 * 4), "malloc");
  check(cudaMalloc(&n_pend, 4), "malloc");
  check(cudaMalloc(&stats, 16), "malloc");
  check(cudaMalloc(&active, 4), "malloc");
  check(cudaMalloc(&cands, 4 * 16 * kWorld * 4), "malloc");
  check(cudaMalloc(&dlog, 4096 * 16 * 4), "malloc");
  check(cudaMalloc(&row_tok, 16 * 8), "malloc");
  std::vector<float> hc(4 * 16 * kWorld);
  for (int i = 0; i < 16 * kWorld; ++i) {  // valid summaries: (max, id bits, lse, probe)
    hc[4 * i] = static_cast<float>(rng() % 100) / 10.0F;
    const int id = static_cast<int>(rng() % kVocab);
    std::memcpy(&hc[4 * i + 1], &id, 4);
    hc[4 * i + 2] = hc[4 * i] + 1.0F;
    hc[4 * i + 3] = -m7::kInf;
  }
  check(cudaMemcpy(cands, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice), "cands");
  int bad = 0, cases = 0;
  for (int R : {2, 5, 8, 9, 16})
    for (int trial = 0; trial < 200; ++trial) {
      const int lim = 1 + static_cast<int>(rng() % R);
      const bool null_active = trial % 7 == 0;
      const int L = null_active ? R : lim;
      int hs[32] = {};
      const int p0 = 100 + static_cast<int>(rng() % 3000);
      hs[1] = p0;
      long long rt[16];
      for (int r = 0; r < 16; ++r) rt[r] = static_cast<long long>(rng() % 4);
      for (int r = 1; r < 16; ++r) hs[8 + r] = trial % 3 == 0 ? static_cast<int>(rt[r - 1]) : static_cast<int>(rng() % 4);
      hs[8] = 77;
      const int stats0[4] = {5, 9, 0, 0};
      check(cudaMemcpy(state, hs, sizeof hs, cudaMemcpyHostToDevice), "state");
      check(cudaMemcpy(row_tok, rt, sizeof rt, cudaMemcpyHostToDevice), "rt");
      check(cudaMemcpy(active, &lim, 4, cudaMemcpyHostToDevice), "active");
      check(cudaMemcpy(stats, stats0, sizeof stats0, cudaMemcpyHostToDevice), "stats");
      check(mirage_glm53_advance_verify_sampled(row_tok, cands, kWorld, R, state, out, out_lp, state + 8, n_pend,
                                                stats, null_active ? nullptr : active, dlog, nullptr), "advance");
      check(cudaDeviceSynchronize(), "advance sync");
      int gs[32], gn = 0, gst[4];
      std::vector<int> go(4096);
      check(cudaMemcpy(gs, state, sizeof gs, cudaMemcpyDeviceToHost), "down");
      check(cudaMemcpy(&gn, n_pend, 4, cudaMemcpyDeviceToHost), "down");
      check(cudaMemcpy(gst, stats, sizeof gst, cudaMemcpyDeviceToHost), "down");
      check(cudaMemcpy(go.data(), out, 4096 * 4, cudaMemcpyDeviceToHost), "down");
      const int e = sc::accept(hs + 8, L, RowTokens{rt});
      bool ok = gs[0] == rt[e] && gs[1] == p0 + e + 1 && gs[8] == rt[e] && gn == e + 1 && gst[0] == 6 &&
                gst[1] == 9 + e;
      for (int r = 0; r <= e; ++r) ok = ok && go[p0 + r] == rt[r];
      for (int r = 1; r < 16; ++r) ok = ok && gs[8 + r] == hs[8 + r];  // drafts untouched
      ++cases;
      if (!ok) {
        ++bad;
        expect(false, "U2 R=" + std::to_string(R) + " lim=" + std::to_string(L));
      }
    }
  std::printf("U2 advance_verify_sampled vs the host walk: %d cases, %d mismatches\n", cases, bad);
}

// ---- T1 ----
void t1(Dev& d) {
  std::mt19937_64 rng(0x5431);
  int *state{}, *row{}, *out{};
  float *logits{}, *stage{}, *gathered{};
  Params *tmpl{}, *p1{};
  check(cudaMalloc(&state, 32 * 4), "malloc");
  check(cudaMalloc(&row, 4), "malloc");
  check(cudaMalloc(&out, 8192 * 4), "malloc");
  check(cudaMalloc(&logits, sizeof(float) * 16 * kSlice * kWorld), "malloc");  // [rank][16][vr]
  check(cudaMalloc(&stage, sizeof(float) * kSlice * kWorld), "malloc");
  check(cudaMalloc(&gathered, sizeof(float) * kVocab), "malloc");
  check(cudaMalloc(&tmpl, sizeof(Params)), "malloc");
  check(cudaMalloc(&p1, sizeof(Params)), "malloc");
  int bad = 0, n = 0;
  for (int trial = 0; trial < 40; ++trial) {
    const auto x = llm_logits(rng, kVocab, 2.0F, 10);
    const int which = trial % 2 ? 15 : 0, pos = 1 + static_cast<int>(rng() % 8000);
    // each rank's 16-row logits buffer holds the row at `which`
    std::vector<float> h(static_cast<size_t>(kWorld) * 16 * kSlice, 0.0F);
    for (int w = 0; w < kWorld; ++w)
      std::copy(x.begin() + w * kSlice, x.begin() + (w + 1) * kSlice,
                h.begin() + (static_cast<size_t>(w) * 16 + which) * kSlice);
    check(cudaMemcpy(logits, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "logits");
    const Params tp = params(trial % 3 ? 1.0F : 0.7F, 0.95F, 0, rng(), 0);
    check(cudaMemcpy(tmpl, &tp, sizeof tp, cudaMemcpyHostToDevice), "tmpl");
    int hs[32] = {};
    hs[0] = 5;
    hs[1] = pos;
    check(cudaMemcpy(state, hs, sizeof hs, cudaMemcpyHostToDevice), "state");
    check(cudaMemcpy(row, &which, 4, cudaMemcpyHostToDevice), "row");
    for (int w = 0; w < kWorld; ++w) {  // each rank stages its slice; the all-gather concatenates them in rank order
      check(mirage_glm53_sample_stage_row(logits + static_cast<size_t>(w) * 16 * kSlice, kSlice, row, state, tmpl,
                                          stage + static_cast<size_t>(w) * kSlice, p1, nullptr), "stage");
    }
    check(cudaMemcpy(gathered, stage, sizeof(float) * kVocab, cudaMemcpyDeviceToDevice), "gather");
    check(mirage_deepseek_v4_sample(gathered, kVocab, p1, d.ws, d.token, nullptr, nullptr), "draw");
    check(mirage_glm53_sample_finish(d.token, state, out, trial % 2, nullptr), "finish");
    check(cudaDeviceSynchronize(), "t1");
    int gs[2], got = 0;
    check(cudaMemcpy(gs, state, 8, cudaMemcpyDeviceToHost), "down");
    check(cudaMemcpy(&got, out + pos - 1, 4, cudaMemcpyDeviceToHost), "down");
    Params q = tp;
    q.position = static_cast<std::uint64_t>(pos);
    const auto want = static_cast<int>(m7::reference(x, q).token);
    ++n;
    const bool ok = got == want && gs[1] == pos && gs[0] == (trial % 2 ? want : 5);
    if (!ok) {
      ++bad;
      expect(false, "T1 trial " + std::to_string(trial));
    }
  }
  std::printf("T1 one-row tail (rows 0 / 15, set_next on / off): %d draws, %d mismatches\n", n, bad);
}

// ---- U4: M7b candidate-exchange TP4 verify (Decode #2) ----
void u4(Dev& d) {
  using Decision = m7::v4::SamplerDecision;
  std::mt19937_64 rng(0x5534);
  const std::size_t blk_bytes = mirage_deepseek_v4_sampler_tp_block_bytes(kWorld);
  const int blk_u64 = static_cast<int>(blk_bytes / sizeof(std::uint64_t));
  const std::size_t ws_stride = (mirage_deepseek_v4_sampler_tp_workspace_bytes(kSlice) + 255U) & ~std::size_t(255);
  constexpr int R = 8;
  float *rank_logits{}, *cands{}, *m7b_logits{};
  int *state{}, *active{}, *cnt{}, *dev_status{};
  Params *tmpl{};
  std::uint8_t *tp_ws{}, *recv_wr{}, *recv_rw{};
  Decision *dec{};
  long long *slots{}, *rslots{};
  check(cudaMalloc(&rank_logits, sizeof(float) * kWorld * R * kSlice), "malloc");
  check(cudaMalloc(&cands, sizeof(float) * kWorld * R * 4), "malloc");
  check(cudaMalloc(&m7b_logits, sizeof(float) * (64 + kSlice)), "malloc");
  check(cudaMalloc(&state, 32 * 4), "malloc");
  check(cudaMalloc(&active, 4), "malloc");
  check(cudaMalloc(&cnt, sc::kMaxChunks * 4), "malloc");
  check(cudaMalloc(&dev_status, (1 + R) * 4), "malloc");
  check(cudaMalloc(&tmpl, sizeof(Params)), "malloc");
  check(cudaMalloc(&tp_ws, static_cast<std::size_t>(kWorld) * R * ws_stride), "malloc");
  check(cudaMalloc(&recv_wr, static_cast<std::size_t>(kWorld) * R * blk_bytes), "malloc");
  check(cudaMalloc(&recv_rw, static_cast<std::size_t>(R) * kWorld * blk_bytes), "malloc");
  check(cudaMalloc(&dec, sizeof(Decision) * R), "malloc");
  check(cudaMalloc(&slots, sizeof(long long) * kWorld), "malloc");
  check(cudaMalloc(&rslots, sizeof(long long) * kWorld), "malloc");

  struct Case { float temp; float top_p; std::uint32_t top_k; bool flat; int lim; };
  const Case cases[] = {
      {0.7F, 0.95F, 0U, false, 8},
      {1.0F, 0.90F, 40U, false, 5},
      {0.6F, 1.0F, 0U, false, 8},   // exercises owner_scan when tail exceeds 4096 candidates
      {1.0F, 0.95F, 0U, true, 4},   // exercises full fallback on flat logits
      {1.2F, 0.98F, 0U, false, 1},  // active cutoff = 1
  };
  int bad = 0, total_rows = 0, n_resolved = 0, n_scan = 0, n_full = 0;
  for (const Case& cs : cases) {
    std::vector<std::vector<float>> rows(R);
    for (int r = 0; r < R; ++r)
      rows[r] = cs.flat ? std::vector<float>(kVocab, 0.25F)
                        : llm_logits(rng, kVocab, 2.0F, static_cast<int>(rng() % 20));
    std::vector<float> hrl(static_cast<std::size_t>(kWorld) * R * kSlice);
    std::vector<float> hc(static_cast<std::size_t>(kWorld) * R * 4, 0.0F);
    for (int w = 0; w < kWorld; ++w) {
      for (int r = 0; r < R; ++r) {
        float mx = -m7::kInf;
        int mid = w * kSlice;
        for (int i = 0; i < kSlice; ++i) {
          const float v = rows[r][w * kSlice + i];
          hrl[(static_cast<std::size_t>(w) * R + r) * kSlice + i] = v;
          if (v > mx) { mx = v; mid = w * kSlice + i; }
        }
        float* cp = &hc[4 * (static_cast<std::size_t>(w) * R + r)];
        cp[0] = mx;
        std::memcpy(&cp[1], &mid, 4);
      }
    }
    const int p0 = static_cast<int>(rng() % 50000);
    int hs[32] = {};
    hs[1] = p0;
    const Params tp = params(cs.temp, cs.top_p, cs.top_k, rng(), 0);
    check(cudaMemcpy(rank_logits, hrl.data(), hrl.size() * 4, cudaMemcpyHostToDevice), "rl");
    check(cudaMemcpy(cands, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice), "cands");
    check(cudaMemcpy(state, hs, sizeof hs, cudaMemcpyHostToDevice), "state");
    check(cudaMemcpy(active, &cs.lim, 4, cudaMemcpyHostToDevice), "active");
    check(cudaMemcpy(tmpl, &tp, sizeof tp, cudaMemcpyHostToDevice), "tmpl");
    check(mirage_glm53_sample_prep_rows(state, active, R, tmpl, d.params, cnt, nullptr), "prep");
    for (int w = 0; w < kWorld; ++w) {
      const float* wl = rank_logits + static_cast<std::size_t>(w) * R * kSlice;
      for (int r = 0; r < R; ++r) {
        check(mirage_glm53_m7b_prep_row(wl, cands, kWorld, R, r, kSlice, active, m7b_logits, nullptr), "m7b_prep");
        check(mirage_deepseek_v4_sample_tp_local(
                  m7b_logits, 64, kSlice, w, kWorld, d.params + r,
                  tp_ws + (static_cast<std::size_t>(w) * R + r) * ws_stride,
                  recv_wr + (static_cast<std::size_t>(w) * R + r) * blk_bytes, nullptr),
              "tp_local");
      }
    }
    check(mirage_glm53_m7b_transpose_blocks(recv_wr, kWorld, R, blk_u64, recv_rw, nullptr), "transpose");
    for (int r = 0; r < R; ++r)
      check(mirage_deepseek_v4_sample_tp_merge(recv_rw + static_cast<std::size_t>(r) * kWorld * blk_bytes, kWorld,
                                               d.params + r, dec + r, nullptr),
            "tp_merge");
    check(mirage_glm53_m7b_extract(dec, R, active, d.token, dev_status, nullptr), "extract");
    int hstat[1 + R] = {};
    check(cudaMemcpy(hstat, dev_status, sizeof hstat, cudaMemcpyDeviceToHost), "stat");
    for (int r = 0; r < hstat[0]; ++r) {
      if (hstat[1 + r] == 0) {
        ++n_resolved;
      } else if (hstat[1 + r] == 1) {
        ++n_scan;
        for (int w = 0; w < kWorld; ++w)
          check(mirage_deepseek_v4_sample_tp_scan(dec + r, 64, kSlice, w,
                                                  tp_ws + (static_cast<std::size_t>(w) * R + r) * ws_stride, slots + w,
                                                  nullptr),
                "tp_scan");
        check(cudaMemcpy(rslots, slots, sizeof(long long) * kWorld, cudaMemcpyDeviceToDevice), "slots");
        check(mirage_deepseek_v4_sample_tp_finish(rslots, dec + r, nullptr), "tp_finish");
        check(mirage_glm53_m7b_copy_token(dec + r, d.token + r, nullptr), "copy_tok");
      } else {
        ++n_full;
        check(cudaMemcpy(d.logits, rows[r].data(), sizeof(float) * kVocab, cudaMemcpyHostToDevice), "full_up");
        check(mirage_deepseek_v4_sample(d.logits, kVocab, d.params + r, d.ws, d.token + r, nullptr, nullptr), "full");
      }
    }
    long long got[R];
    check(cudaMemcpy(got, d.token, sizeof got, cudaMemcpyDeviceToHost), "got");
    for (int r = 0; r < cs.lim; ++r) {
      Params q = tp;
      q.position = sc::row_position(p0, r);
      const auto want = m7::reference(rows[r], q).token;
      ++total_rows;
      if (got[r] != want) {
        ++bad;
        expect(false, "U4 row " + std::to_string(r) + " path " + std::to_string(hstat[1 + r]));
      }
    }
  }
  std::printf("U4 M7b candidate-exchange verify: %d rows (resolved %d, scan %d, full %d), %d mismatches\n", total_rows,
              n_resolved, n_scan, n_full, bad);
  cudaFree(rank_logits); cudaFree(cands); cudaFree(m7b_logits);
  cudaFree(state); cudaFree(active); cudaFree(cnt); cudaFree(dev_status);
  cudaFree(tmpl); cudaFree(tp_ws); cudaFree(recv_wr); cudaFree(recv_rw);
  cudaFree(dec); cudaFree(slots); cudaFree(rslots);
}

}  // namespace

int main(int argc, char** argv) {
  const int random_cases = argc > 1 ? std::atoi(argv[1]) : 300;
  Dev d;
  u0(d, random_cases);
  u1(d);
  u2();
  t1(d);
  u4(d);
  std::printf("%s (%d failures)\n", failures == 0 ? "sample_test: ALL PASS" : "sample_test: FAILED", failures);
  return failures == 0 ? 0 : 1;
}
