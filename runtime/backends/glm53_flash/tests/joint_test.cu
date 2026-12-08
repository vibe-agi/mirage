// G1 of roadmap #3 phase 1 (the 2-way joint verify's kernels and copies), one GPU, no model:
//   1. router_union_mask with a prefix mask == router_union with that cutoff, bit for bit (index / weight of the live
//      rows, the union table, every slot weight), rows 1 .. 16, every cutoff
//   2. random masks == router_union on the live rows compacted to a prefix (the trusted kernel as the reference): the
//      same union, each live row's weights in its row, zero routed weights for a dead row (the shared slot: 1 for all)
//   3. an all-dead mask: the union is the shared slot alone
//   4. joint_plan2 == its CPU definition (tokens, mask, jrows; cutoffs out of range and nullptr)
//   5. the joint graphs' copy layouts (joint_core.h cands_bank / kda_bank1) as cudaMemcpy2DAsync on marked buffers
//   6. the merged small launches (MIRAGE_GLM53_JOINT_MERGE): gconv_banked over two 8-row banks == one gconv per bank,
//      write_at_pos2 == one write_at_pos_rows per bank, bitwise
//   7. mhc_pre_norm_rows with one fn pass per CTA (MIRAGE_GLM53_MHC_ONCE) == one CTA per row group: the partials, post,
//      comb and the normed rows, bitwise, rows 1 .. 16, with and without a cutoff
//   8. the verify rows' pool scores over the live context only (MIRAGE_GLM53_POOL_LIVE) == every CTA staging the query:
//      the scores and the top-k, bitwise, rows 1 .. 8 at short and long positions
// Prints one line per check and "joint_test: PASS" / "joint_test: FAIL"; exit code 0 only on PASS.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "mirage/backends/glm53_flash/dflash.h"
#include "mirage/backends/glm53_flash/glue.h"
#include "mirage/backends/glm53_flash/indexer.h"
#include "mirage/backends/glm53_flash/mhc.h"
#include "mirage/backends/glm53_flash/step.h"
#include "mirage/backends/glm53_flash/joint.h"
#include "mirage/backends/glm53_flash/joint_core.h"

namespace {

int failures = 0;
#define CK(x)                                                                                     \
  do {                                                                                            \
    const cudaError_t e_ = (x);                                                                   \
    if (e_ != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);     \
      std::exit(2);                                                                               \
    }                                                                                             \
  } while (0)

void check(bool ok, const char* what, long long detail = -1) {
  if (!ok) {
    ++failures;
    if (failures <= 20) std::printf("FAIL %s (%lld)\n", what, detail);
  }
}

struct Lcg {
  std::uint64_t s;
  explicit Lcg(std::uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
  std::uint32_t next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(s >> 33);
  }
  float uniform() { return (next() & 0xFFFFFF) / 16777216.0f; }    // [0, 1)
  float logit() { return (uniform() - 0.5f) * 12.0f; }             // router logits ~ U(-6, 6)
  int range(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<std::uint32_t>(hi - lo + 1)); }
};

constexpr int kE = 288, kTop = 8, kSlots = 129;
constexpr float kScale = 2.5f;

struct Dev {  // one router_union output set
  int *index, *slot_expert, *nslots;
  float *weight, *slot_w;
  Dev() {
    CK(cudaMalloc(&index, 16 * kTop * 4));
    CK(cudaMalloc(&weight, 16 * kTop * 4));
    CK(cudaMalloc(&slot_expert, kSlots * 4));
    CK(cudaMalloc(&slot_w, kSlots * 16 * 4));
    CK(cudaMalloc(&nslots, 4));
  }
  void clear(unsigned char v) {  // stale bytes a kernel must not depend on
    CK(cudaMemset(index, v, 16 * kTop * 4));
    CK(cudaMemset(weight, v, 16 * kTop * 4));
    CK(cudaMemset(slot_expert, v, kSlots * 4));
    CK(cudaMemset(slot_w, v, kSlots * 16 * 4));
    CK(cudaMemset(nslots, v, 4));
  }
};
struct Host {
  std::vector<int> index = std::vector<int>(16 * kTop), slot_expert = std::vector<int>(kSlots);
  std::vector<float> weight = std::vector<float>(16 * kTop), slot_w = std::vector<float>(kSlots * 16);
  int nslots = 0;
  void get(const Dev& d) {
    CK(cudaMemcpy(index.data(), d.index, 16 * kTop * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(weight.data(), d.weight, 16 * kTop * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(slot_expert.data(), d.slot_expert, kSlots * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(slot_w.data(), d.slot_w, kSlots * 16 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&nslots, d.nslots, 4, cudaMemcpyDeviceToHost));
  }
};
bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

void test_prefix(float* d_logits, float* d_bias, int* d_act, int* d_mask, Dev& a, Dev& m) {
  Lcg g(11);
  std::vector<float> logits(16 * kE), bias(kE);
  int cases = 0;
  for (int trial = 0; trial < 64; ++trial) {
    for (auto& x : logits) x = g.logit();
    for (auto& x : bias) x = (g.uniform() - 0.5f) * 0.5f;
    CK(cudaMemcpy(d_logits, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
    for (int rows = 1; rows <= 16; ++rows)
      for (int act = 1; act <= rows; ++act) {
        int mask[16];
        for (int r = 0; r < 16; ++r) mask[r] = r < act ? 1 : 0;
        CK(cudaMemcpy(d_act, &act, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mask, mask, sizeof mask, cudaMemcpyHostToDevice));
        a.clear(0xA5);
        m.clear(0x5A);
        CK(mirage_glm53_router_union(d_logits, d_bias, rows, kE, kTop, kScale, a.index, a.weight, a.slot_expert,
                                     a.slot_w, a.nslots, d_act, nullptr));
        CK(mirage_glm53_router_union_mask(d_logits, d_bias, rows, kE, kTop, kScale, m.index, m.weight, m.slot_expert,
                                          m.slot_w, m.nslots, d_mask, nullptr));
        CK(cudaDeviceSynchronize());
        Host ha, hm;
        ha.get(a);
        hm.get(m);
        check(ha.nslots == hm.nslots, "prefix: nslots", rows * 100 + act);
        check(std::memcmp(ha.slot_expert.data(), hm.slot_expert.data(), static_cast<size_t>(ha.nslots) * 4) == 0,
              "prefix: union experts", rows * 100 + act);
        check(same_bits(ha.slot_w.data(), hm.slot_w.data(), ha.slot_w.size()), "prefix: slot weights", rows * 100 + act);
        check(std::memcmp(ha.index.data(), hm.index.data(), static_cast<size_t>(act) * kTop * 4) == 0,
              "prefix: live rows' experts", rows * 100 + act);
        check(same_bits(ha.weight.data(), hm.weight.data(), static_cast<size_t>(act) * kTop),
              "prefix: live rows' weights", rows * 100 + act);
        ++cases;
      }
  }
  std::printf("1 prefix masks == router_union: %d cases (64 draws x rows 1..16 x every cutoff), %d failures so far\n",
              cases, failures);
}

void test_random(float* d_logits, float* d_compact, float* d_bias, int* d_mask, Dev& ref, Dev& m) {
  Lcg g(23);
  std::vector<float> logits(16 * kE), bias(kE), compact(16 * kE);
  int cases = 0;
  for (int trial = 0; trial < 4000; ++trial) {
    for (auto& x : logits) x = g.logit();
    for (auto& x : bias) x = (g.uniform() - 0.5f) * 0.5f;
    const int rows = g.range(1, 16);
    int mask[16] = {};
    int live = 0, map[16];
    while (live == 0) {
      live = 0;
      for (int r = 0; r < 16; ++r) {
        mask[r] = r < rows && (g.next() & 1) ? 1 : 0;
        if (mask[r]) map[live++] = r;
      }
    }
    for (int i = 0; i < live; ++i) std::memcpy(&compact[i * kE], &logits[map[i] * kE], kE * 4);
    CK(cudaMemcpy(d_logits, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_compact, compact.data(), compact.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mask, mask, sizeof mask, cudaMemcpyHostToDevice));
    ref.clear(0x11);
    m.clear(0x77);
    CK(mirage_glm53_router_union(d_compact, d_bias, live, kE, kTop, kScale, ref.index, ref.weight, ref.slot_expert,
                                 ref.slot_w, ref.nslots, nullptr, nullptr));
    CK(mirage_glm53_router_union_mask(d_logits, d_bias, rows, kE, kTop, kScale, m.index, m.weight, m.slot_expert,
                                      m.slot_w, m.nslots, d_mask, nullptr));
    CK(cudaDeviceSynchronize());
    Host hr, hm;
    hr.get(ref);
    hm.get(m);
    check(hr.nslots == hm.nslots, "random: nslots", trial);
    check(std::memcmp(hr.slot_expert.data(), hm.slot_expert.data(), static_cast<size_t>(hr.nslots) * 4) == 0,
          "random: union experts", trial);
    for (int j = 0; j < hr.nslots; ++j) {
      const bool shared = j == hr.nslots - 1;
      for (int r = 0; r < 16; ++r) {
        const float got = hm.slot_w[j * 16 + r];
        float want = 0.0f;
        if (r < rows && shared) want = 1.0f;
        if (!shared && mask[r]) {
          int i = 0;
          while (map[i] != r) ++i;
          want = hr.slot_w[j * 16 + i];
        }
        check(std::memcmp(&got, &want, 4) == 0, "random: slot weight", trial * 10000 + j * 16 + r);
      }
    }
    for (int i = 0; i < live; ++i) {
      check(std::memcmp(&hr.index[i * kTop], &hm.index[map[i] * kTop], kTop * 4) == 0, "random: row experts", trial);
      check(same_bits(&hr.weight[i * kTop], &hm.weight[map[i] * kTop], kTop), "random: row weights", trial);
    }
    ++cases;
  }
  std::printf("2 random masks == router_union on the compacted live rows: %d cases, %d failures so far\n", cases,
              failures);
}

void test_dead(float* d_logits, float* d_bias, int* d_mask, Dev& m) {
  const int mask[16] = {};
  CK(cudaMemcpy(d_mask, mask, sizeof mask, cudaMemcpyHostToDevice));
  m.clear(0x3C);
  CK(mirage_glm53_router_union_mask(d_logits, d_bias, 16, kE, kTop, kScale, m.index, m.weight, m.slot_expert,
                                    m.slot_w, m.nslots, d_mask, nullptr));
  CK(cudaDeviceSynchronize());
  Host h;
  h.get(m);
  check(h.nslots == 1 && h.slot_expert[0] == -1, "dead: the shared slot alone", h.nslots);
  for (int j = 0; j < kSlots; ++j)
    for (int r = 0; r < 16; ++r) check(h.slot_w[j * 16 + r] == (j == 0 ? 1.0f : 0.0f), "dead: slot weight", j * 16 + r);
  std::printf("3 all-dead mask: the shared slot alone, %d failures so far\n", failures);
}

void test_plan() {
  int *d_s0, *d_s1, *d_v0, *d_v1, *d_tok, *d_mask, *d_jrows;
  CK(cudaMalloc(&d_s0, 32 * 4));
  CK(cudaMalloc(&d_s1, 32 * 4));
  CK(cudaMalloc(&d_v0, 4));
  CK(cudaMalloc(&d_v1, 4));
  CK(cudaMalloc(&d_tok, 32 * 4));
  CK(cudaMalloc(&d_mask, 32 * 4));
  CK(cudaMalloc(&d_jrows, 4));
  Lcg g(5);
  const int vals[] = {-3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100};
  int cases = 0;
  for (int width : {8, 4, 1, 16})
    for (int a = -1; a < 12; ++a)
      for (int b = -1; b < 12; ++b) {
        int s0[32], s1[32];
        for (int i = 0; i < 32; ++i) { s0[i] = static_cast<int>(g.next() % 154880); s1[i] = static_cast<int>(g.next() % 154880); }
        CK(cudaMemcpy(d_s0, s0, sizeof s0, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_s1, s1, sizeof s1, cudaMemcpyHostToDevice));
        if (a >= 0) CK(cudaMemcpy(d_v0, &vals[a], 4, cudaMemcpyHostToDevice));
        if (b >= 0) CK(cudaMemcpy(d_v1, &vals[b], 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_tok, 0xFF, 32 * 4));
        CK(cudaMemset(d_mask, 0xFF, 32 * 4));
        CK(mirage_glm53_joint_plan2(d_s0, d_s1, a >= 0 ? d_v0 : nullptr, b >= 0 ? d_v1 : nullptr, width, d_tok, d_mask,
                                    d_jrows, nullptr));
        CK(cudaDeviceSynchronize());
        int tok[32], mask[32], jrows = 0;
        CK(cudaMemcpy(tok, d_tok, sizeof tok, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(mask, d_mask, sizeof mask, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&jrows, d_jrows, 4, cudaMemcpyDeviceToHost));
        const auto live = [&](int k) { return k < 0 ? width : std::min(width, std::max(1, vals[k])); };
        for (int t = 0; t < 2 * width; ++t) {
          const int bank = t / width, i = t % width;
          check(tok[t] == (bank == 0 ? s0 : s1)[8 + i], "plan: token", t);
          check(mask[t] == (i < live(bank == 0 ? a : b) ? 1 : 0), "plan: mask", t);
        }
        check(2 * width == 32 || (tok[2 * width] == -1 && mask[2 * width] == -1), "plan: no write past the rows", width);
        check(jrows == width + live(b), "plan: jrows", jrows);
        ++cases;
      }
  std::printf("4 joint_plan2 == its definition: %d cases, %d failures so far\n", cases, failures);
}

void test_copies() {
  // cands [world][16][4] -> bank b's [world][8][4]
  const int world = 4;
  std::vector<float> cands(world * 16 * 4);
  for (size_t i = 0; i < cands.size(); ++i) cands[i] = static_cast<float>(i);
  float *d_c, *d_b;
  CK(cudaMalloc(&d_c, cands.size() * 4));
  CK(cudaMalloc(&d_b, world * 8 * 4 * 4));
  CK(cudaMemcpy(d_c, cands.data(), cands.size() * 4, cudaMemcpyHostToDevice));
  for (int b = 0; b < 2; ++b) {
    const glm53_joint::Copy2D x = glm53_joint::cands_bank(b, world);
    CK(cudaMemset(d_b, 0xFF, world * 8 * 4 * 4));
    CK(cudaMemcpy2DAsync(reinterpret_cast<char*>(d_b) + x.dst_off, x.dpitch, reinterpret_cast<char*>(d_c) + x.src_off,
                         x.spitch, x.width, x.height, cudaMemcpyDeviceToDevice, nullptr));
    CK(cudaDeviceSynchronize());
    std::vector<float> got(world * 8 * 4);
    CK(cudaMemcpy(got.data(), d_b, got.size() * 4, cudaMemcpyDeviceToHost));
    for (int w = 0; w < world; ++w)
      for (int r = 0; r < 8; ++r)
        for (int k = 0; k < 4; ++k)
          check(got[(w * 8 + r) * 4 + k] == cands[(w * 16 + 8 * b + r) * 4 + k], "copy: cands bank", b);
  }
  // KDA stash buffers [layers][2][16][elems] BF16 (as uint16): slot 0 half 1 rows 8..15 -> slot 1 half 1 rows 0..7
  for (int elems : {16, 2048, 6144}) {
    const int layers = 30;
    const size_t n = static_cast<size_t>(layers) * 2 * 16 * elems;
    std::vector<std::uint16_t> s0(n), s1(n);
    for (size_t i = 0; i < n; ++i) { s0[i] = static_cast<std::uint16_t>(i * 7 + 1); s1[i] = static_cast<std::uint16_t>(i * 3 + 2); }
    std::uint16_t *d0, *d1;
    CK(cudaMalloc(&d0, n * 2));
    CK(cudaMalloc(&d1, n * 2));
    CK(cudaMemcpy(d0, s0.data(), n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d1, s1.data(), n * 2, cudaMemcpyHostToDevice));
    const glm53_joint::Copy2D x = glm53_joint::kda_bank1(elems, layers);
    CK(cudaMemcpy2DAsync(reinterpret_cast<char*>(d1) + x.dst_off, x.dpitch, reinterpret_cast<char*>(d0) + x.src_off,
                         x.spitch, x.width, x.height, cudaMemcpyDeviceToDevice, nullptr));
    CK(cudaDeviceSynchronize());
    std::vector<std::uint16_t> got(n);
    CK(cudaMemcpy(got.data(), d1, n * 2, cudaMemcpyDeviceToHost));
    for (int l = 0; l < layers; ++l)
      for (int h = 0; h < 2; ++h)
        for (int r = 0; r < 16; ++r) {
          const size_t at = ((static_cast<size_t>(l) * 2 + h) * 16 + r) * elems;
          const bool moved = h == 1 && r < 8;
          const size_t from = moved ? ((static_cast<size_t>(l) * 2 + 1) * 16 + 8 + r) * elems : at;
          const std::vector<std::uint16_t>& src = moved ? s0 : s1;
          check(std::memcmp(&got[at], &src[from], static_cast<size_t>(elems) * 2) == 0, "copy: kda bank 1", l * 1000 + h * 100 + r);
        }
    CK(cudaFree(d0));
    CK(cudaFree(d1));
  }
  // the same copies recorded under stream capture and replayed from the graph (the joint graphs record them so)
  {
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int layers = 30, elems = 2048;
    const size_t n = static_cast<size_t>(layers) * 2 * 16 * elems;
    std::vector<std::uint16_t> s0(n), s1(n);
    for (size_t i = 0; i < n; ++i) { s0[i] = static_cast<std::uint16_t>(i * 5 + 3); s1[i] = static_cast<std::uint16_t>(i * 11 + 4); }
    std::uint16_t *d0, *d1;
    float* d_b1;
    CK(cudaMalloc(&d0, n * 2));
    CK(cudaMalloc(&d1, n * 2));
    CK(cudaMalloc(&d_b1, world * 8 * 4 * 4));
    CK(cudaMemcpy(d0, s0.data(), n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d1, s1.data(), n * 2, cudaMemcpyHostToDevice));
    const glm53_joint::Copy2D xk = glm53_joint::kda_bank1(elems, layers), xc = glm53_joint::cands_bank(1, world);
    cudaGraph_t g;
    cudaGraphExec_t x;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    CK(cudaMemcpy2DAsync(reinterpret_cast<char*>(d1) + xk.dst_off, xk.dpitch, reinterpret_cast<char*>(d0) + xk.src_off,
                         xk.spitch, xk.width, xk.height, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpy2DAsync(reinterpret_cast<char*>(d_b1) + xc.dst_off, xc.dpitch, reinterpret_cast<char*>(d_c) + xc.src_off,
                         xc.spitch, xc.width, xc.height, cudaMemcpyDeviceToDevice, st));
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&x, g, 0));
    CK(cudaGraphLaunch(x, st));
    CK(cudaStreamSynchronize(st));
    std::vector<std::uint16_t> got(n);
    CK(cudaMemcpy(got.data(), d1, n * 2, cudaMemcpyDeviceToHost));
    std::vector<float> gb(world * 8 * 4);
    CK(cudaMemcpy(gb.data(), d_b1, gb.size() * 4, cudaMemcpyDeviceToHost));
    for (int l = 0; l < layers; ++l)
      for (int r = 0; r < 8; ++r) {
        const size_t at = ((static_cast<size_t>(l) * 2 + 1) * 16 + r) * elems, from = ((static_cast<size_t>(l) * 2 + 1) * 16 + 8 + r) * elems;
        check(std::memcmp(&got[at], &s0[from], static_cast<size_t>(elems) * 2) == 0, "graph copy: kda bank 1", l * 100 + r);
      }
    for (int w = 0; w < world; ++w)
      for (int r = 0; r < 8; ++r)
        for (int k = 0; k < 4; ++k)
          check(gb[(w * 8 + r) * 4 + k] == cands[(w * 16 + 8 + r) * 4 + k], "graph copy: cands bank 1", w);
    CK(cudaGraphExecDestroy(x));
    CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(st));
  }
  std::printf("5 copy layouts (cands per bank, the KDA bank-1 rows; eager and from a captured graph): %d failures so far\n",
              failures);
}

void test_merged() {
  const int H = 4096, B = 16, W = 8, n = 512, positions = 2048;
  std::vector<std::uint16_t> z(static_cast<size_t>(B) * H), coeff(static_cast<size_t>(B) * 1024), base(4 * H);
  unsigned v = 12345u;
  auto bf16 = [&] {  // small finite BF16 values (sign, exponent 119 .. 130, mantissa)
    v = v * 1664525u + 1013904223u;
    return static_cast<std::uint16_t>(((v >> 31) << 15) | ((119u + (v >> 8) % 12u) << 7) | ((v >> 16) & 0x7fu));
  };
  for (auto& x : z) x = bf16();
  for (auto& x : coeff) x = bf16();
  for (auto& x : base) x = bf16();
  std::uint16_t *dz, *dc, *db, *da, *dm;
  CK(cudaMalloc(&dz, z.size() * 2)); CK(cudaMalloc(&dc, coeff.size() * 2)); CK(cudaMalloc(&db, base.size() * 2));
  CK(cudaMalloc(&da, z.size() * 2)); CK(cudaMalloc(&dm, z.size() * 2));
  CK(cudaMemcpy(dz, z.data(), z.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dc, coeff.data(), coeff.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, base.data(), base.size() * 2, cudaMemcpyHostToDevice));
  for (int side = 0; side < 2; ++side) {
    CK(cudaMemset(da, 0x7b, z.size() * 2)); CK(cudaMemset(dm, 0x7b, z.size() * 2));
    for (int b = 0; b < 2; ++b)
      CK(mirage_glm53_gconv(dz + static_cast<size_t>(b) * W * H, W, H, dc + static_cast<size_t>(b) * W * 1024, side, db,
                            da + static_cast<size_t>(b) * W * H, nullptr));
    CK(mirage_glm53_gconv_banked(dz, B, H, dc, side, db, dm, W, nullptr));
    CK(cudaDeviceSynchronize());
    std::vector<std::uint16_t> ga(z.size()), gm(z.size());
    CK(cudaMemcpy(ga.data(), da, ga.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gm.data(), dm, gm.size() * 2, cudaMemcpyDeviceToHost));
    check(ga == gm, "gconv_banked == gconv per bank", side);
  }
  std::vector<std::uint16_t> src(static_cast<size_t>(B) * n);
  for (auto& x : src) x = bf16();
  const int st0[4] = {0, 37, 0, 0}, st1[4] = {0, 911, 0, 0};
  int *ds0, *ds1;
  std::uint16_t *dsrc, *a0, *a1, *m0, *m1;
  const size_t cache = static_cast<size_t>(positions) * n * 2;
  CK(cudaMalloc(&ds0, 16)); CK(cudaMalloc(&ds1, 16)); CK(cudaMalloc(&dsrc, src.size() * 2));
  CK(cudaMalloc(&a0, cache)); CK(cudaMalloc(&a1, cache)); CK(cudaMalloc(&m0, cache)); CK(cudaMalloc(&m1, cache));
  CK(cudaMemcpy(ds0, st0, 16, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds1, st1, 16, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsrc, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
  for (std::uint16_t* p : {a0, a1, m0, m1}) CK(cudaMemset(p, 0x3c, cache));
  CK(mirage_glm53_write_at_pos_rows(dsrc, W, n, ds0, a0, n, nullptr));
  CK(mirage_glm53_write_at_pos_rows(dsrc + static_cast<size_t>(W) * n, W, n, ds1, a1, n, nullptr));
  CK(mirage_glm53_write_at_pos2(dsrc, W, n, ds0, m0, ds1, m1, n, nullptr));
  CK(cudaDeviceSynchronize());
  std::vector<std::uint16_t> ha(cache / 2), hm(cache / 2);
  for (int b = 0; b < 2; ++b) {
    CK(cudaMemcpy(ha.data(), b ? a1 : a0, cache, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hm.data(), b ? m1 : m0, cache, cudaMemcpyDeviceToHost));
    check(ha == hm, "write_at_pos2 == write_at_pos_rows per bank", b);
  }
  for (void* p : {static_cast<void*>(dz), static_cast<void*>(dc), static_cast<void*>(db), static_cast<void*>(da),
                  static_cast<void*>(dm), static_cast<void*>(ds0), static_cast<void*>(ds1), static_cast<void*>(dsrc),
                  static_cast<void*>(a0), static_cast<void*>(a1), static_cast<void*>(m0), static_cast<void*>(m1)})
    CK(cudaFree(p));
  std::printf("6 merged small launches (gconv_banked, write_at_pos2 == per-bank launches): %d failures so far\n",
              failures);
}

unsigned lcg = 987654321u;
std::uint16_t rand_bf16() {  // small finite BF16 values (sign, exponent 119 .. 130, mantissa)
  lcg = lcg * 1664525u + 1013904223u;
  return static_cast<std::uint16_t>(((lcg >> 31) << 15) | ((119u + (lcg >> 8) % 12u) << 7) | ((lcg >> 16) & 0x7fu));
}

void test_mhc_once() {
  const int h = 4096, width = 4 * h;
  std::vector<std::uint16_t> x(static_cast<size_t>(16) * width), fn(static_cast<size_t>(24) * width), nw(h);
  for (auto& v : x) v = rand_bf16();
  for (auto& v : fn) v = rand_bf16();
  for (auto& v : nw) v = rand_bf16();
  std::vector<float> base(24), scale(3);
  for (int i = 0; i < 24; ++i) base[i] = 0.01f * static_cast<float>(i % 7) - 0.03f;
  scale[0] = 0.5f; scale[1] = 0.25f; scale[2] = 0.125f;
  std::uint16_t *dx, *dfn, *dnw, *dn[2];
  float *db, *dsc, *dpart[2], *dpost[2], *dcomb[2];
  int* dact;
  CK(cudaMalloc(&dx, x.size() * 2)); CK(cudaMalloc(&dfn, fn.size() * 2)); CK(cudaMalloc(&dnw, nw.size() * 2));
  CK(cudaMalloc(&db, 24 * 4)); CK(cudaMalloc(&dsc, 3 * 4)); CK(cudaMalloc(&dact, 4));
  const size_t pb = static_cast<size_t>(16) * 64 * 25 * 4, nb = static_cast<size_t>(16) * h * 2;
  for (int v = 0; v < 2; ++v) {
    CK(cudaMalloc(&dpart[v], pb)); CK(cudaMalloc(&dpost[v], 16 * 4 * 4)); CK(cudaMalloc(&dcomb[v], 16 * 16 * 4));
    CK(cudaMalloc(&dn[v], nb));
  }
  CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dfn, fn.data(), fn.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dnw, nw.data(), nw.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, base.data(), 24 * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsc, scale.data(), 3 * 4, cudaMemcpyHostToDevice));
  const int prev = mirage_glm53_mhc_once();
  for (int rows = 1; rows <= 16; ++rows)
    for (int cut = 0; cut <= 1; ++cut) {
      const int live = cut ? std::max(1, rows - 3) : rows;
      CK(cudaMemcpy(dact, &live, 4, cudaMemcpyHostToDevice));
      for (int v = 0; v < 2; ++v) {
        mirage_glm53_set_mhc_once(v);
        CK(cudaMemset(dpart[v], 0x7f, pb)); CK(cudaMemset(dpost[v], 0x7f, 16 * 4 * 4));
        CK(cudaMemset(dcomb[v], 0x7f, 16 * 16 * 4)); CK(cudaMemset(dn[v], 0x7f, nb));
        CK(mirage_glm53_mhc_pre_norm_rows(dx, rows, h, dfn, db, dsc, 1e-6f, 1e-6f, 20, dnw, 1e-5f, dpart[v], dpost[v],
                                          dcomb[v], dn[v], cut ? dact : nullptr, nullptr));
      }
      CK(cudaDeviceSynchronize());
      std::vector<char> a(pb), b(pb);
      CK(cudaMemcpy(a.data(), dpart[0], pb, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), dpart[1], pb, cudaMemcpyDeviceToHost));
      bool ok = a == b;
      for (int k = 0; k < 3 && ok; ++k) {
        const size_t n = k == 0 ? 16 * 4 * 4 : k == 1 ? 16 * 16 * 4 : nb;
        std::vector<char> p(n), q(n);
        CK(cudaMemcpy(p.data(), k == 0 ? static_cast<void*>(dpost[0]) : k == 1 ? static_cast<void*>(dcomb[0])
                                                                                : static_cast<void*>(dn[0]),
                      n, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(q.data(), k == 0 ? static_cast<void*>(dpost[1]) : k == 1 ? static_cast<void*>(dcomb[1])
                                                                                : static_cast<void*>(dn[1]),
                      n, cudaMemcpyDeviceToHost));
        ok = p == q;
      }
      check(ok, "mhc_pre_norm_rows one fn pass == per row group", rows * 2 + cut);
    }
  mirage_glm53_set_mhc_once(prev);
  for (void* p : {static_cast<void*>(dx), static_cast<void*>(dfn), static_cast<void*>(dnw), static_cast<void*>(db),
                  static_cast<void*>(dsc), static_cast<void*>(dact)})
    CK(cudaFree(p));
  for (int v = 0; v < 2; ++v) { CK(cudaFree(dpart[v])); CK(cudaFree(dpost[v])); CK(cudaFree(dcomb[v])); CK(cudaFree(dn[v])); }
  std::printf("7 mhc_pre_norm_rows, one fn pass per CTA == per row group (rows 1 .. 16, cutoff or not): %d failures so "
              "far\n", failures);
}

void test_pool_live() {
  const int max_pools = 8192, topk = 2048, R = 8, kd = 128, kh = 32;
  std::vector<std::uint16_t> q(static_cast<size_t>(R) * kh * kd), w(static_cast<size_t>(R) * kh),
      keys(static_cast<size_t>(max_pools) * kd);
  for (auto& v : q) v = rand_bf16();
  for (auto& v : w) v = rand_bf16();
  for (auto& v : keys) v = rand_bf16();
  std::uint16_t *dq, *dw, *dk;
  int *dst, *dtop[2];
  float* dsc[2];
  CK(cudaMalloc(&dq, q.size() * 2)); CK(cudaMalloc(&dw, w.size() * 2)); CK(cudaMalloc(&dk, keys.size() * 2));
  CK(cudaMalloc(&dst, 16));
  const size_t sb = static_cast<size_t>(R) * max_pools * 4, tb = static_cast<size_t>(R) * (topk + 3) * 4;
  for (int v = 0; v < 2; ++v) { CK(cudaMalloc(&dsc[v], sb)); CK(cudaMalloc(&dtop[v], tb)); }
  CK(cudaMemcpy(dq, q.data(), q.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dk, keys.data(), keys.size() * 2, cudaMemcpyHostToDevice));
  const int prev = mirage_glm53_pool_live();
  for (int pos : {3, 61, 1000, 9000, 4 * max_pools - 16})
    for (int rows = 1; rows <= R; ++rows) {
      const int st[4] = {0, pos, 0, 0};
      CK(cudaMemcpy(dst, st, 16, cudaMemcpyHostToDevice));
      for (int v = 0; v < 2; ++v) {
        mirage_glm53_set_pool_live(v);
        CK(cudaMemset(dsc[v], 0x6b, sb)); CK(cudaMemset(dtop[v], 0x6b, tb));
        CK(mirage_glm53_indexer_select_rows(dq, dw, dk, dst, rows, max_pools, topk, dsc[v], dtop[v], nullptr, nullptr));
      }
      CK(cudaDeviceSynchronize());
      std::vector<char> a(sb), b(sb), c(tb), d(tb);
      CK(cudaMemcpy(a.data(), dsc[0], sb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), dsc[1], sb, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(c.data(), dtop[0], tb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(d.data(), dtop[1], tb, cudaMemcpyDeviceToHost));
      check(a == b && c == d, "pool scores over the live context == every CTA staging", pos * 10 + rows);
    }
  mirage_glm53_set_pool_live(prev);
  for (void* p : {static_cast<void*>(dq), static_cast<void*>(dw), static_cast<void*>(dk), static_cast<void*>(dst)})
    CK(cudaFree(p));
  for (int v = 0; v < 2; ++v) { CK(cudaFree(dsc[v])); CK(cudaFree(dtop[v])); }
  std::printf("8 pool scores over the live context == every CTA staging the query (rows 1 .. 8, 5 positions): %d "
              "failures so far\n", failures);
}

}  // namespace

int main() {
  float *d_logits, *d_compact, *d_bias;
  int *d_act, *d_mask;
  CK(cudaMalloc(&d_logits, 16 * kE * 4));
  CK(cudaMalloc(&d_compact, 16 * kE * 4));
  CK(cudaMalloc(&d_bias, kE * 4));
  CK(cudaMalloc(&d_act, 4));
  CK(cudaMalloc(&d_mask, 16 * 4));
  Dev a, m;
  test_prefix(d_logits, d_bias, d_act, d_mask, a, m);
  test_random(d_logits, d_compact, d_bias, d_mask, a, m);
  test_dead(d_logits, d_bias, d_mask, m);
  test_plan();
  test_copies();
  test_merged();
  test_mhc_once();
  test_pool_live();
  std::printf("joint_test: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
