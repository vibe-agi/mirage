#pragma once
// Shared host+device Philox-4x32-10 RNG, SampleParams, and exact FP32/FP64
// Leviathan speculative sampling math for Mirage Kimi K3.1 Pro V2.
//
// Compiles cleanly under both nvcc (-std=c++20) and host g++ (-std=c++20 -Wall -Wextra -Wpedantic)
// so unit tests verify the exact same RNG, radix cutoff, and rejection-sampling math offline.
#include <cmath>
#include <cstdint>
#include <cstring>

namespace mirage::k31::v2 {

#ifdef __CUDACC__
#define K31_SAMP_HD __host__ __device__
#else
#define K31_SAMP_HD
#endif

constexpr uint32_t kRngTagDraft  = 0x44524654u;  // "DRFT"
constexpr uint32_t kRngTagAccept = 0x41434350u;  // "ACCP"
constexpr uint32_t kRngTagResid  = 0x52455344u;  // "RESD"

constexpr int kDraftTopK = 32;
constexpr double kFixedMassScale = 17592186044416.0;  // 2^44 (163840 * 2^44 < 2^62 < UINT64_MAX)

struct alignas(16) SampleParams {
  float temp;     // <= 0.f => greedy (bit-identical legacy path); > 0.f => sampled
  float top_p;    // (0, 1]
  int top_k;      // 0 => full vocab; > 0 => top-k
  int pad;        // 0
  uint64_t seed;  // 64-bit per-request base seed
  uint64_t pad2;  // 0
};
static_assert(sizeof(SampleParams) == 32);

struct PhiloxOut {
  uint32_t v[4];
};

// Standard Salmon et al. (2011) Philox-4x32-10 PRNG (deterministic across all 4 TP ranks).
K31_SAMP_HD inline PhiloxOut philox4x32_10(uint64_t seed, uint32_t c0, uint32_t c1,
                                           uint32_t c2 = 0u, uint32_t c3 = 0u) {
  uint32_t k0 = static_cast<uint32_t>(seed);
  uint32_t k1 = static_cast<uint32_t>(seed >> 32);
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
  for (int round = 0; round < 10; ++round) {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
    const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += kW0;
    k1 += kW1;
  }
  return PhiloxOut{{c0, c1, c2, c3}};
}

// Exact 53-bit uniform double strictly in [0.0, 1.0).
K31_SAMP_HD inline double philox_uniform_f64(uint64_t seed, uint32_t pos, uint32_t tag, uint32_t sub = 0u) {
  const PhiloxOut o = philox4x32_10(seed, pos, tag, sub, 0u);
  const uint64_t u53 = (static_cast<uint64_t>(o.v[0]) << 21) | (static_cast<uint64_t>(o.v[1]) >> 11);
  return static_cast<double>(u53) * (1.0 / 9007199254740992.0);
}

// Strict total-order mapping for finite IEEE-754 float -> uint32_t (-0.0f canonicalized to +0.0f).
K31_SAMP_HD inline uint32_t samp_orderable_f32(float f) {
  if (f == 0.f) f = 0.f;
#ifdef __CUDA_ARCH__
  uint32_t u = __float_as_uint(f);
#else
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
#endif
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Deterministic 2^44 fixed-point weight in [0, 2^44] for associative uint64_t top_p histogramming.
K31_SAMP_HD inline unsigned long long samp_weight_u64(float logit, float g_max, double inv_temp) {
  const double w = exp(static_cast<double>(logit - g_max) * inv_temp);
  const double scaled = w * kFixedMassScale;
#ifdef __CUDA_ARCH__
  return __double2ull_rn(scaled);
#else
  return static_cast<unsigned long long>(std::llround(scaled));
#endif
}

// Exact Leviathan acceptance test (zero division by near-zero q_d; q_d <= 0 safely rejects -> exact residual p).
K31_SAMP_HD inline bool leviathan_should_accept(double p_d, double q_d, double u_acc) {
  if (p_d <= 0.0 || q_d <= 0.0) return false;
  if (p_d >= q_d) return true;
  return (u_acc * q_d) < p_d;
}

#undef K31_SAMP_HD

}  // namespace mirage::k31::v2
