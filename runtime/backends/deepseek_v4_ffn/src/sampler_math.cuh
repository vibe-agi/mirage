#pragma once

// Exact arithmetic of the V4 token sampler (definition in
// include/mirage/backends/deepseek_v4_ffn/sampler.hpp). Every function is a
// fixed sequence of IEEE-754 operations (RN multiply/subtract/divide and fused
// multiply-add) or integer operations, so the device kernel and the host
// reference produce identical bits. Device code uses the _rn intrinsics (never
// contracted); host code must be compiled with -ffp-contract=off.

#include <cstdint>
#include <cstring>
#if !defined(__CUDA_ARCH__)
#include <cmath>
#endif

#if defined(__CUDACC__)
#define MIRAGE_SAMPLER_HD __host__ __device__ __forceinline__
#else
#define MIRAGE_SAMPLER_HD inline
#endif

namespace mirage::backends::deepseek_v4_ffn::sampler_math {

// 2^-40: weights below it have zero mass and are dropped (key 0).
inline constexpr std::uint32_t min_key = 0x2B800000U;  // bits of 2^-40
inline constexpr std::uint32_t one_key = 0x3F800000U;  // bits of 1.0f
inline constexpr float mass_scale = 1099511627776.0F;  // 2^40

MIRAGE_SAMPLER_HD std::uint32_t float_bits(float value) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(value);
#else
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
#endif
}

MIRAGE_SAMPLER_HD float bits_float(std::uint32_t bits) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(bits);
#else
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
#endif
}

MIRAGE_SAMPLER_HD float mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}

MIRAGE_SAMPLER_HD float sub_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}

MIRAGE_SAMPLER_HD float div_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fdiv_rn(a, b);
#else
  return a / b;
#endif
}

MIRAGE_SAMPLER_HD float fma_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
  return __fmaf_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

// Round to the nearest integer, ties to even (the default rounding mode).
MIRAGE_SAMPLER_HD float rint_rn(float value) {
#if defined(__CUDA_ARCH__)
  return rintf(value);
#else
  return std::nearbyint(value);
#endif
}

MIRAGE_SAMPLER_HD bool is_nan(float value) { return !(value == value); }

// exp(s) for s <= 0 as a fixed operation sequence: k = rint(s * log2 e),
// r = s - k ln2 (two-part Cody-Waite constant, exact k * ln2_hi), degree-6
// Taylor polynomial in Horner form, times 2^k. Returns exactly 1 for s = 0
// and 0 for NaN or s <= -28 (where floor(w * 2^40) is 0 anyway).
MIRAGE_SAMPLER_HD float sampler_exp(float s) {
  if (!(s > -28.0F)) return 0.0F;
  const float k = rint_rn(mul_rn(s, 1.44269502162933349609375F));
  float r = fma_rn(k, -0.693145751953125F, s);
  r = fma_rn(k, -1.428606765330187e-06F, r);
  float p = 1.38888889e-3F;
  p = fma_rn(p, r, 8.33333333e-3F);
  p = fma_rn(p, r, 4.16666667e-2F);
  p = fma_rn(p, r, 1.66666667e-1F);
  p = fma_rn(p, r, 0.5F);
  p = fma_rn(p, r, 1.0F);
  p = fma_rn(p, r, 1.0F);
  // k is in [-41, 0]: 2^k is a normal float and the product is exact.
  const int exponent = 127 + static_cast<int>(k);
  return mul_rn(p, bits_float(static_cast<std::uint32_t>(exponent) << 23));
}

// Sort key of one logit (w bits; 0 = no mass). `m` is the greedy logit (not
// -inf), `inv` = 1 / max(T, 1e-5).
MIRAGE_SAMPLER_HD std::uint32_t weight_key(float x, float m, float inv) {
  float w;
  if (m == bits_float(0x7F800000U)) {
    w = x == m ? 1.0F : 0.0F;
  } else if (is_nan(x)) {
    w = 0.0F;
  } else {
    w = sampler_exp(mul_rn(sub_rn(x, m), inv));
  }
  const std::uint32_t key = float_bits(w);
  return key >= min_key ? key : 0U;
}

// q = floor(w * 2^40) for a key (w * 2^40 is exact).
MIRAGE_SAMPLER_HD std::uint64_t key_mass(std::uint32_t key) {
  const float scaled = mul_rn(bits_float(key), mass_scale);
#if defined(__CUDA_ARCH__)
  return __float2ull_rz(scaled);
#else
  return static_cast<std::uint64_t>(scaled);
#endif
}

MIRAGE_SAMPLER_HD float inverse_temperature(float temperature) {
  return div_rn(1.0F, temperature > 1.0e-5F ? temperature : 1.0e-5F);
}

MIRAGE_SAMPLER_HD std::uint32_t top_p_24(float top_p) {
  if (!(top_p < 1.0F)) return 1U << 24;  // >= 1 or NaN: no nucleus cut
  if (!(top_p > 0.0F)) return 0U;
  return static_cast<std::uint32_t>(mul_rn(top_p, 16777216.0F));
}

// tau = max(1, ceil(p24 * kept / 2^24)), exact.
MIRAGE_SAMPLER_HD std::uint64_t nucleus_threshold(std::uint32_t p24, std::uint64_t kept) {
  const unsigned __int128 product =
      static_cast<unsigned __int128>(p24) * static_cast<unsigned __int128>(kept);
  const auto tau = static_cast<std::uint64_t>((product + ((1U << 24) - 1U)) >> 24);
  return tau == 0 ? 1 : tau;
}

// Philox4x32-10 (Salmon et al., Random123 constants).
MIRAGE_SAMPLER_HD void philox4x32_10(const std::uint32_t counter[4],
                                     const std::uint32_t key[2],
                                     std::uint32_t out[4]) {
  std::uint32_t c0 = counter[0], c1 = counter[1], c2 = counter[2], c3 = counter[3];
  std::uint32_t k0 = key[0], k1 = key[1];
  for (int round = 0; round < 10; ++round) {
    if (round != 0) {
      k0 += 0x9E3779B9U;
      k1 += 0xBB67AE85U;
    }
    const std::uint64_t p0 = static_cast<std::uint64_t>(0xD2511F53U) * c0;
    const std::uint64_t p1 = static_cast<std::uint64_t>(0xCD9E8D57U) * c2;
    const auto hi0 = static_cast<std::uint32_t>(p0 >> 32);
    const auto lo0 = static_cast<std::uint32_t>(p0);
    const auto hi1 = static_cast<std::uint32_t>(p1 >> 32);
    const auto lo1 = static_cast<std::uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
  }
  out[0] = c0;
  out[1] = c1;
  out[2] = c2;
  out[3] = c3;
}

// u = floor(R * mass / 2^128), R = the 128-bit Philox output for
// (seed, position); in [0, mass) for mass > 0.
MIRAGE_SAMPLER_HD std::uint64_t draw(std::uint64_t seed, std::uint64_t position,
                                     std::uint64_t mass) {
  const std::uint32_t counter[4]{static_cast<std::uint32_t>(position),
                                 static_cast<std::uint32_t>(position >> 32), 0U, 0U};
  const std::uint32_t key[2]{static_cast<std::uint32_t>(seed),
                             static_cast<std::uint32_t>(seed >> 32)};
  std::uint32_t out[4];
  philox4x32_10(counter, key, out);
  const std::uint64_t high = (static_cast<std::uint64_t>(out[0]) << 32) | out[1];
  const std::uint64_t low = (static_cast<std::uint64_t>(out[2]) << 32) | out[3];
  const unsigned __int128 a = static_cast<unsigned __int128>(high) * mass;
  const unsigned __int128 b = static_cast<unsigned __int128>(low) * mass;
  return static_cast<std::uint64_t>((a + (b >> 64)) >> 64);
}

}  // namespace mirage::backends::deepseek_v4_ffn::sampler_math
