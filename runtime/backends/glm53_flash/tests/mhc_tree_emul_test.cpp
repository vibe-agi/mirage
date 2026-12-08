// Fast prefill phase 3 K1 (P3.2, MIRAGE_GLM53_MHC_TREE; docs/plans/glm-prefill-phase3.md section 13, P3.2 step 6): a
// CPU FP32 emulation of one CTA (8 warps x 32 lanes, one k per thread) of mhc.cu's mhc_pre_partial -- each sum's xor
// butterfly 16, 8, 4, 2, 1, lane 0's root, the 8-warp sum from 0.0f in warp order -- and of mhc_pre_partial_t's
// transposed schedule as written in mhc.cu (row slots s = row s ^ m, m = 2 b4 + b3; xor 16 / 8 on rows; xor 4 / 2 / 1
// on j octets with selects; the sums of squares' two row levels and plain xor 4 / 2 / 1; red[warp][m][j]; the same
// 8-warp sum). Every shuffle level is emulated SIMT-style: all lanes' sources are read before any lane writes.
// Arithmetic: std::fma / + on FP32 (built with -ffp-contract=off; the canary below fails the run if the host fuses),
// IEEE subnormals, and every result's NaN canonicalized to 0x7fffffff -- the GPU's FP32 NaN result, the design's
// premise "GPU NaN results are canonical" (x86 and aarch64 propagate an operand's payload instead, so without this
// a + b and b + a could differ in bits). The leaves are mhc.cu's fmaf(f, x, +0) (and +0 for an idle k).
// Data: the prototype's four kinds -- normal; wide exponents with subnormal products; heavy signed zeros; exact
// cancellation across the xor-16 halves -- and three more: NaN / Inf / subnormal / extreme values mixed in, raw
// random BF16 bits (any class), products at FP32's subnormal boundary; idle k (threads past the width), zeroed lanes,
// dead rows (1 .. 3 live rows of 4).
// Checks: every live (row, j) per-warp root and every partial of the two schedules bit-identical; every red slot of the
// transposed schedule written exactly once per warp; at least 2,000,000 per-warp sums compared. Control: the reference
// butterfly run in reversed order (xor 1, 2, 4, 8, 16) must differ from the transposed schedule somewhere (> 0), or the
// data does not exercise the order and the test is void.
// Prints per-kind counts and "mhc_tree_emul_test: PASS" / "FAIL"; exit 0 only on PASS.
// Build (local or build.sh): g++ -O2 -std=c++20 -ffp-contract=off backend/tests/mhc_tree_emul_test.cpp
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kThreads = 256, kWarps = 8, kLanes = 32, kRowGroup = 4, kJ = 25;

std::uint32_t bits(float v) {
  std::uint32_t u;
  std::memcpy(&u, &v, 4);
  return u;
}
float from_bits(std::uint32_t u) {
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}
float canon(float v) { return std::isnan(v) ? from_bits(0x7fffffffU) : v; }  // the GPU's FP32 NaN result
float add(float a, float b) { return canon(a + b); }                           // FADD
float fma3(float a, float b, float c) { return canon(std::fma(a, b, c)); }     // FFMA
float bf(std::uint16_t h) { return from_bits(static_cast<std::uint32_t>(h) << 16); }  // __bfloat162float

// One CTA's inputs: per thread (k) its 24 fn values and the group's x rows; on = k < width; nr live rows.
struct Cta {
  float f[kThreads][24];
  float x[kRowGroup][kThreads];
  bool on[kThreads];
  int nr;
};

// mhc_pre_partial (mhc.cu), one CTA, one k per thread: red[w][rr][j] (lane 0's root) and the partials [rr][j]
void reference(const Cta& c, bool reversed, float red[kWarps][kRowGroup][kJ], float part[kRowGroup][kJ]) {
  static float v[kThreads][kRowGroup][kJ];
  for (int t = 0; t < kThreads; ++t) {
    for (int rr = 0; rr < kRowGroup; ++rr)
      for (int j = 0; j < kJ; ++j) v[t][rr][j] = 0.0f;
    if (!c.on[t]) continue;  // the k loop does not run: v stays 0.0f
    for (int rr = 0; rr < kRowGroup; ++rr) {
      if (rr >= c.nr) break;
      const float xv = c.x[rr][t];
      v[t][rr][24] = fma3(xv, xv, v[t][rr][24]);
      for (int j = 0; j < 24; ++j) v[t][rr][j] = fma3(c.f[t][j], xv, v[t][rr][j]);
    }
  }
  for (int w = 0; w < kWarps; ++w)
    for (int rr = 0; rr < kRowGroup; ++rr) {
      if (rr >= c.nr) break;
      for (int j = 0; j < kJ; ++j) {
        float tl[kLanes];
        for (int l = 0; l < kLanes; ++l) tl[l] = v[w * kLanes + l][rr][j];
        for (int lvl = 0; lvl < 5; ++lvl) {  // t += __shfl_xor_sync(t, off): every lane reads its partner's old value
          const int off = reversed ? (1 << lvl) : (16 >> lvl);
          float u[kLanes];
          for (int l = 0; l < kLanes; ++l) u[l] = add(tl[l], tl[l ^ off]);
          std::memcpy(tl, u, sizeof tl);
        }
        red[w][rr][j] = tl[0];  // lane 0 stores
      }
    }
  for (int rr = 0; rr < c.nr; ++rr)
    for (int j = 0; j < kJ; ++j) {
      float t = 0.0f;
      for (int w = 0; w < kWarps; ++w) t = add(t, red[w][rr][j]);
      part[rr][j] = t;
    }
}

// mhc_pre_partial_t (mhc.cu), transcribed statement by statement over the 32 lanes of each warp
void transposed(const Cta& c, float red[kWarps][kRowGroup][kJ], int writes[kWarps][kRowGroup][kJ],
                float part[kRowGroup][kJ]) {
  for (int w = 0; w < kWarps; ++w) {
    float f[kLanes][24], xs[kLanes][kRowGroup], xp[kLanes][kRowGroup];
    int m[kLanes], b2[kLanes], b1[kLanes], b0[kLanes];
    for (int lane = 0; lane < kLanes; ++lane) {
      const int t = w * kLanes + lane;
      const bool on = c.on[t];
      for (int j = 0; j < 24; ++j) f[lane][j] = on ? c.f[t][j] : 0.0f;
      for (int rr = 0; rr < kRowGroup; ++rr) xs[lane][rr] = on && rr < c.nr ? c.x[rr][t] : 0.0f;
      m[lane] = ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1);
      b2[lane] = (lane >> 2) & 1;
      b1[lane] = (lane >> 1) & 1;
      b0[lane] = lane & 1;
      for (int s = 0; s < kRowGroup; ++s) {
        const int r = s ^ m[lane];
        const float* q = xs[lane];
        xp[lane][s] = (r & 2) ? ((r & 1) ? q[3] : q[2]) : ((r & 1) ? q[1] : q[0]);
      }
    }
    for (int o = 0; o < 3; ++o) {
      float a[kLanes][kRowGroup][8];
      for (int lane = 0; lane < kLanes; ++lane)
        for (int s = 0; s < kRowGroup; ++s)
          for (int jj = 0; jj < 8; ++jj) a[lane][s][jj] = fma3(f[lane][8 * o + jj], xp[lane][s], 0.0f);
      for (int jj = 0; jj < 8; ++jj) {  // xor 16: a[0] += partner's a[2]; a[1] += partner's a[3]
        float s2[kLanes], s3[kLanes];
        for (int lane = 0; lane < kLanes; ++lane) { s2[lane] = a[lane][2][jj]; s3[lane] = a[lane][3][jj]; }
        for (int lane = 0; lane < kLanes; ++lane) a[lane][0][jj] = add(a[lane][0][jj], s2[lane ^ 16]);
        for (int lane = 0; lane < kLanes; ++lane) a[lane][1][jj] = add(a[lane][1][jj], s3[lane ^ 16]);
      }
      for (int jj = 0; jj < 8; ++jj) {  // xor 8: a[0] += partner's a[1]
        float s1[kLanes];
        for (int lane = 0; lane < kLanes; ++lane) s1[lane] = a[lane][1][jj];
        for (int lane = 0; lane < kLanes; ++lane) a[lane][0][jj] = add(a[lane][0][jj], s1[lane ^ 8]);
      }
      float v[kLanes][8];
      for (int lane = 0; lane < kLanes; ++lane)
        for (int jj = 0; jj < 8; ++jj) v[lane][jj] = a[lane][0][jj];
      const auto level = [&](int off, int n, const int* bsel) {  // keep + shfl(send, off) for p < n, in p order
        for (int p = 0; p < n; ++p) {
          float send[kLanes], keep[kLanes];
          for (int lane = 0; lane < kLanes; ++lane) {
            send[lane] = bsel[lane] ? v[lane][p] : v[lane][p + n];
            keep[lane] = bsel[lane] ? v[lane][p + n] : v[lane][p];
          }
          for (int lane = 0; lane < kLanes; ++lane) v[lane][p] = add(keep[lane], send[lane ^ off]);
        }
      };
      level(4, 4, b2);
      level(2, 2, b1);
      level(1, 1, b0);
      for (int lane = 0; lane < kLanes; ++lane) {
        const int j = 8 * o + 4 * b2[lane] + 2 * b1[lane] + b0[lane];
        red[w][m[lane]][j] = v[lane][0];
        ++writes[w][m[lane]][j];
      }
    }
    {  // j = 24
      float q[kLanes][kRowGroup];
      for (int lane = 0; lane < kLanes; ++lane)
        for (int s = 0; s < kRowGroup; ++s) q[lane][s] = fma3(xp[lane][s], xp[lane][s], 0.0f);
      float s2[kLanes], s3[kLanes];
      for (int lane = 0; lane < kLanes; ++lane) { s2[lane] = q[lane][2]; s3[lane] = q[lane][3]; }
      for (int lane = 0; lane < kLanes; ++lane) q[lane][0] = add(q[lane][0], s2[lane ^ 16]);
      for (int lane = 0; lane < kLanes; ++lane) q[lane][1] = add(q[lane][1], s3[lane ^ 16]);
      float s1[kLanes];
      for (int lane = 0; lane < kLanes; ++lane) s1[lane] = q[lane][1];
      for (int lane = 0; lane < kLanes; ++lane) q[lane][0] = add(q[lane][0], s1[lane ^ 8]);
      for (int off = 4; off > 0; off >>= 1) {
        float s0[kLanes];
        for (int lane = 0; lane < kLanes; ++lane) s0[lane] = q[lane][0];
        for (int lane = 0; lane < kLanes; ++lane) q[lane][0] = add(q[lane][0], s0[lane ^ off]);
      }
      for (int lane = 0; lane < kLanes; ++lane)
        if ((lane & 7) == 0) {
          red[w][m[lane]][24] = q[lane][0];
          ++writes[w][m[lane]][24];
        }
    }
  }
  for (int rr = 0; rr < c.nr; ++rr)
    for (int j = 0; j < kJ; ++j) {
      float t = 0.0f;
      for (int w = 0; w < kWarps; ++w) t = add(t, red[w][rr][j]);
      part[rr][j] = t;
    }
}

// a BF16 value of the given kind (k: the data kind; role 0 = fn, 1 = x)
std::uint16_t special(std::mt19937_64& g) {
  static const std::uint16_t s[] = {0x0000, 0x8000, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7fc1, 0x7f81, 0xffff, 0x0001,
                                    0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x7f7f, 0xff7f, 0x3f80, 0xbf80};
  return s[g() % (sizeof s / sizeof s[0])];
}
std::uint16_t value(std::mt19937_64& g, int kind, int role) {
  std::uint16_t h = static_cast<std::uint16_t>(g());
  const auto narrow = [&] { h = static_cast<std::uint16_t>((h & 0x80ffU) | ((0x3c00U + g() % 0x0600U) & 0x7f80U)); };
  switch (kind) {
    case 0: narrow(); break;                                                   // normal
    case 1: if ((h & 0x7f80U) == 0x7f80U) h &= 0x807fU; break;                 // wide exponents (finite)
    case 2: if (role == 1) narrow(); if (g() % 3 == 0) h &= 0x8000U; break;    // heavy signed zeros
    case 3: narrow(); break;                                                   // cancellation (fn mirrored below)
    case 4: if (g() % 3 == 0) h = special(g); else narrow(); break;           // NaN / Inf / subnormal / extremes
    case 5: break;                                                             // raw random bits, any class
    default:  // products at FP32's subnormal boundary: fn tiny normals (2^-126 .. 2^-117) times x near 1 (2^-7 .. 2^5)
      if (role == 0) h = static_cast<std::uint16_t>((h & 0x807fU) | ((1U + g() % 10U) << 7));
      else narrow();
      break;
  }
  return h;
}
constexpr int kKinds = 7;
const char* kKindName[kKinds] = {"normal", "wide exponents", "signed zeros", "cancellation", "NaN/Inf/subnormal mix",
                                 "random bits", "subnormal products"};

bool host_contraction_canary() {  // idx_exact_test's: a * b + c must not be fused on the host
  volatile float a = 1.0f + 1.0f / 4096.0f, b = 1.0f + 1.0f / 4096.0f, c = -(1.0f + 1.0f / 2048.0f);
  const float unfused = a * b + c;
  return unfused == 0.0f;
}

}  // namespace

int main() {
  int failures = 0;
  const bool canary = host_contraction_canary();
  std::printf("host contraction canary: %s\n", canary ? "not fused (ok)" : "FUSED (build with -ffp-contract=off)");
  if (!canary) ++failures;
  std::mt19937_64 g(0x6b31ULL);
  long long sums[kKinds] = {}, mism[kKinds] = {}, parts[kKinds] = {}, pmism[kKinds] = {}, ctrl[kKinds] = {};
  long long write_bad = 0;
  static Cta c;
  static float red_ref[kWarps][kRowGroup][kJ], red_rev[kWarps][kRowGroup][kJ], red_t[kWarps][kRowGroup][kJ];
  static float p_ref[kRowGroup][kJ], p_rev[kRowGroup][kJ], p_t[kRowGroup][kJ];
  static int writes[kWarps][kRowGroup][kJ];
  const int trials = 4200;
  for (int trial = 0; trial < trials; ++trial) {
    const int kind = trial % kKinds;
    c.nr = trial % 5 == 4 ? 1 + static_cast<int>(g() % 3) : 4;                       // dead rows
    const int width = trial % 11 == 5 ? 1 + static_cast<int>(g() % (kThreads - 1)) : kThreads;  // idle k
    for (int t = 0; t < kThreads; ++t) {
      c.on[t] = t < width;
      for (int j = 0; j < 24; ++j) c.f[t][j] = bf(value(g, kind, 0));
      for (int rr = 0; rr < kRowGroup; ++rr) c.x[rr][t] = bf(value(g, kind, 1));
    }
    if (kind == 3)  // exact cancellation: lanes 16 .. 31 of every warp carry the negated fn of lanes 0 .. 15
      for (int t = 0; t < kThreads; ++t)
        if (t % kLanes >= 16)
          for (int j = 0; j < 24; ++j) c.f[t][j] = -c.f[t - 16][j];
    if (trial % 7 == 3)  // zeroed lanes (f = x = 0 on a live k): +0 leaves among live ones
      for (int t = 0; t < kThreads; t += 5) {
        for (int j = 0; j < 24; ++j) c.f[t][j] = 0.0f;
        for (int rr = 0; rr < kRowGroup; ++rr) c.x[rr][t] = 0.0f;
      }
    std::memset(writes, 0, sizeof writes);
    reference(c, false, red_ref, p_ref);
    reference(c, true, red_rev, p_rev);
    transposed(c, red_t, writes, p_t);
    for (int w = 0; w < kWarps; ++w)
      for (int rr = 0; rr < kRowGroup; ++rr)
        for (int j = 0; j < kJ; ++j) {
          if (writes[w][rr][j] != 1) ++write_bad;
          if (rr >= c.nr) continue;
          ++sums[kind];
          if (bits(red_t[w][rr][j]) != bits(red_ref[w][rr][j])) {
            if (mism[kind] < 3)
              std::printf("  mismatch: trial %d kind %d warp %d row %d j %d ref %08x transposed %08x\n", trial, kind, w,
                          rr, j, bits(red_ref[w][rr][j]), bits(red_t[w][rr][j]));
            ++mism[kind];
          }
          if (bits(red_rev[w][rr][j]) != bits(red_t[w][rr][j])) ++ctrl[kind];
        }
    for (int rr = 0; rr < c.nr; ++rr)
      for (int j = 0; j < kJ; ++j) {
        ++parts[kind];
        if (bits(p_t[rr][j]) != bits(p_ref[rr][j])) ++pmism[kind];
      }
  }
  long long all_sums = 0, all_mism = 0, all_parts = 0, all_pmism = 0, all_ctrl = 0;
  for (int k = 0; k < kKinds; ++k) {
    std::printf("kind %d %-22s: %8lld sums, %lld bit mismatches; %7lld partials, %lld mismatches; control "
                "(reversed tree) %lld\n", k, kKindName[k], sums[k], mism[k], parts[k], pmism[k], ctrl[k]);
    all_sums += sums[k];
    all_mism += mism[k];
    all_parts += parts[k];
    all_pmism += pmism[k];
    all_ctrl += ctrl[k];
  }
  std::printf("red slots not written exactly once per warp: %lld\n", write_bad);
  std::printf("mhc_tree_emul_test: %lld sums, %lld bit mismatches; %lld partials, %lld mismatches; control %lld\n",
              all_sums, all_mism, all_parts, all_pmism, all_ctrl);
  if (all_mism != 0 || all_pmism != 0 || write_bad != 0) ++failures;
  if (all_sums < 2000000) {
    std::printf("FAIL: fewer than 2,000,000 sums\n");
    ++failures;
  }
  if (all_ctrl == 0) {
    std::printf("FAIL: the control found no difference (the data does not exercise the order): void\n");
    ++failures;
  }
  std::printf("mhc_tree_emul_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
