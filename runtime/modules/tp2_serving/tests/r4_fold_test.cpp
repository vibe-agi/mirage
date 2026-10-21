// R4 (docs/plans/deepseek-v41-tp4-dspark.md §1): the shared host/device fold
// of r4_fold.hpp against an independent host reference, for world 2..8:
// every tuple over a special-value set (signed zeros, infinities, NaNs,
// subnormals, extremes, cancellation), random tuples whose sums depend on the
// order, and fixed tuples where R4 differs from other orders. FP32 is compared
// bitwise except NaN payloads (platform-defined; NaN-ness must match); BF16 is
// compared bitwise including the canonical NaN 0x7fff.
#include "r4_fold.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace tp = mirage::tp2_serving;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

float from_bits(std::uint32_t bits) { float value; std::memcpy(&value, &bits, 4); return value; }
std::uint32_t bits_of(float value) { std::uint32_t bits; std::memcpy(&bits, &value, 4); return bits; }

// Reference FP32 add: the exact sum rounded once. A double holds every float
// exactly, and rounding the double sum to float is innocuous (53 >= 2*24+2).
float reference_add(float a, float b) {
  return static_cast<float>(static_cast<double>(a) + static_cast<double>(b));
}
float reference_fold_fp32(const std::vector<float>& parts) {
  float acc = parts[0];
  for (std::size_t r = 1; r < parts.size(); ++r) acc = reference_add(acc, parts[r]);
  return acc;
}

double bf16_value(std::uint16_t bits) {
  return static_cast<double>(from_bits(static_cast<std::uint32_t>(bits) << 16));
}
// Reference round-to-nearest-even of a float to BF16 by comparing the two
// neighbouring BF16 values (not the +0x7fff carry trick r4_fold.hpp uses).
std::uint16_t reference_round_bf16(float value) {
  if (std::isnan(value)) return 0x7fff;
  const auto bits = bits_of(value);
  const auto low = static_cast<std::uint16_t>(bits >> 16);
  if ((bits & 0xffffU) == 0) return low;
  const auto high = static_cast<std::uint16_t>(low + 1);  // away from zero
  const auto magnitude = [](std::uint16_t b) {
    const auto mag = static_cast<std::uint16_t>(b & 0x7fffU);
    return mag == 0x7f80U ? std::ldexp(1.0, 128) : std::fabs(bf16_value(mag));
  };
  const double v = std::fabs(static_cast<double>(value));
  const double down = v - magnitude(low), up = magnitude(high) - v;
  if (down < up) return low;
  if (up < down) return high;
  return (low & 1U) == 0 ? low : high;
}
std::uint16_t reference_fold_bf16(const std::vector<std::uint16_t>& parts) {
  std::uint16_t acc = parts[0];
  for (std::size_t r = 1; r < parts.size(); ++r) {
    // The two BF16 values' sum, rounded to float (exact enough: 24 >= 2*8+2), then to BF16.
    const auto sum = static_cast<float>(bf16_value(acc) + bf16_value(parts[r]));
    acc = reference_round_bf16(sum);
  }
  return acc;
}

bool same_fp32(float actual, float expected) {
  if (std::isnan(expected)) return std::isnan(actual);
  return bits_of(actual) == bits_of(expected);
}

// Runs the buffer fold over `tuples` (element i holds tuple i) at `world`.
void fold_fp32_tuples(const std::vector<std::vector<float>>& tuples, std::uint32_t world,
                      const std::string& label) {
  const std::size_t count = tuples.size();
  std::vector<float> staging(world * count), output(count, -1.0F);
  for (std::size_t i = 0; i < count; ++i)
    for (std::uint32_t r = 0; r < world; ++r) staging[r * count + i] = tuples[i][r];
  tp::r4_fold_fp32(staging.data(), output.data(), count, world);
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto expected = reference_fold_fp32(tuples[i]);
    const bool element = same_fp32(tp::r4_element_fp32(&staging[i], count, world), expected);
    if (!same_fp32(output[i], expected) || !element) {
      if (mismatches++ < 4)
        std::fprintf(stderr, "  %s world=%u tuple %zu: got %08x expected %08x\n", label.c_str(), world, i,
                     bits_of(output[i]), bits_of(expected));
    }
  }
  check(mismatches == 0, label + " FP32 fold world=" + std::to_string(world) + " mismatches=" +
                             std::to_string(mismatches) + "/" + std::to_string(count));
}

void fold_bf16_tuples(const std::vector<std::vector<std::uint16_t>>& tuples, std::uint32_t world,
                      const std::string& label) {
  const std::size_t count = tuples.size();
  std::vector<std::uint16_t> staging(world * count), output(count, 0xdead);
  for (std::size_t i = 0; i < count; ++i)
    for (std::uint32_t r = 0; r < world; ++r) staging[r * count + i] = tuples[i][r];
  tp::r4_fold_bf16(staging.data(), output.data(), count, world);
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto expected = reference_fold_bf16(tuples[i]);
    if (output[i] != expected || tp::r4_element_bf16(&staging[i], count, world) != expected) {
      if (mismatches++ < 4)
        std::fprintf(stderr, "  %s world=%u tuple %zu: got %04x expected %04x\n", label.c_str(), world, i,
                     output[i], expected);
    }
  }
  check(mismatches == 0, label + " BF16 fold world=" + std::to_string(world) + " mismatches=" +
                             std::to_string(mismatches) + "/" + std::to_string(count));
}

const std::vector<float> fp32_specials{
    0.0F, -0.0F, 1.0F, -1.0F, std::numeric_limits<float>::infinity(),
    -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(),
    from_bits(0xffc00001U) /* negative NaN with payload */, std::numeric_limits<float>::max(),
    -std::numeric_limits<float>::max(), std::numeric_limits<float>::denorm_min(),
    -std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::min(), 1.0e8F, -1.0e8F,
    3.0F * std::numeric_limits<float>::epsilon() / 4.0F};

const std::vector<std::uint16_t> bf16_specials{
    0x0000, 0x8000, 0x3f80 /*1*/, 0xbf80 /*-1*/, 0x7f80 /*inf*/, 0xff80 /*-inf*/, 0x7fc0 /*NaN*/,
    0xffc1 /*-NaN payload*/, 0x7f7f /*max*/, 0xff7f, 0x0001 /*min subnormal*/, 0x8001, 0x0080 /*min normal*/,
    0x4b80 /*2^24*/, 0xcb80, 0x3b80 /*2^-8*/, 0x3c00 /*2^-7*/};

// Every world-tuple over the special set (world <= 4), as one buffer.
template <class T>
std::vector<std::vector<T>> exhaustive(const std::vector<T>& values, std::uint32_t world) {
  std::vector<std::vector<T>> tuples;
  std::vector<std::size_t> index(world, 0);
  for (;;) {
    std::vector<T> tuple(world);
    for (std::uint32_t r = 0; r < world; ++r) tuple[r] = values[index[r]];
    tuples.push_back(tuple);
    std::uint32_t r = 0;
    while (r < world && ++index[r] == values.size()) index[r++] = 0;
    if (r == world) return tuples;
  }
}

void fixed_order_cases() {
  // ((1e8 + 1) - 1e8) + 1 = 1, while the tree (1e8 + 1) + (-1e8 + 1) and the
  // reverse fold give 0: R4 is defined by its order, not by NCCL's.
  std::vector<float> staging{1.0e8F, 1.0F, -1.0e8F, 1.0F}, out(1);
  tp::r4_fold_fp32(staging.data(), out.data(), 1, 4);
  const float tree = (1.0e8F + 1.0F) + (-1.0e8F + 1.0F);
  const float reverse = ((1.0F + -1.0e8F) + 1.0F) + 1.0e8F;
  check(out[0] == 1.0F && tree == 0.0F && reverse == 0.0F, "FP32 fold order ((x0+x1)+x2)+x3");
  // BF16 (spacing 2 at 256): 256 + 1 ties to the even 256 at every add, so
  // ((256 + 1) + 1) + 1 = 256, while ((1 + 1) + 1) + 256 = 259 ties to 260.
  std::vector<std::uint16_t> b{0x4380 /*256*/, 0x3f80, 0x3f80, 0x3f80}, bout(1);
  tp::r4_fold_bf16(b.data(), bout.data(), 1, 4);
  check(bout[0] == 0x4380, "BF16 fold rounds after every add");
  std::vector<std::uint16_t> c{0x3f80, 0x3f80, 0x3f80, 0x4380};
  tp::r4_fold_bf16(c.data(), bout.data(), 1, 4);
  check(bout[0] == 0x4382 /*260*/, "BF16 fold order: ((1+1)+1)+256 = 259 -> 260");
  // Signed zeros: only all-negative-zero tuples stay -0.
  std::vector<float> zeros{-0.0F, -0.0F, -0.0F, -0.0F};
  tp::r4_fold_fp32(zeros.data(), out.data(), 1, 4);
  check(bits_of(out[0]) == 0x80000000U, "FP32 -0 + -0 + -0 + -0 = -0");
  zeros[2] = 0.0F;
  tp::r4_fold_fp32(zeros.data(), out.data(), 1, 4);
  check(bits_of(out[0]) == 0U, "FP32 one +0 makes the R4 sum +0");
  // NaN propagation and inf - inf.
  std::vector<float> infs{std::numeric_limits<float>::infinity(), 1.0F,
                          -std::numeric_limits<float>::infinity(), 1.0F};
  tp::r4_fold_fp32(infs.data(), out.data(), 1, 4);
  check(std::isnan(out[0]), "FP32 inf + (-inf) is NaN");
  std::vector<std::uint16_t> bnan{0x3f80, 0x3f80, 0x3f80, 0xffc1};
  tp::r4_fold_bf16(bnan.data(), bout.data(), 1, 4);
  check(bout[0] == 0x7fff, "BF16 NaN anywhere gives canonical 0x7fff");
  // One non-zero (the vocab-parallel embedding): R4 is the value + 0.
  std::vector<std::uint16_t> one{0x0000, 0x0000, 0x8000 /*-0*/, 0x0000};
  tp::r4_fold_bf16(one.data(), bout.data(), 1, 4);
  check(bout[0] == 0x0000, "BF16 single -0 among +0 gives +0");
  // world 2 is the pairwise sum used today (bf16_sum).
  check(tp::bf16_sum(0x3f80, 0x4380) == tp::r4_element_bf16(std::vector<std::uint16_t>{0x3f80, 0x4380}.data(), 1, 2),
        "world 2 BF16 fold equals bf16_sum");
}

void random_cases(std::uint32_t world) {
  std::mt19937_64 rng(1234 + world);
  // Narrow exponent window: sums lose different bits in different orders.
  std::uniform_int_distribution<int> exponent(-12, 12);
  std::uniform_real_distribution<float> mantissa(-1.0F, 1.0F);
  std::vector<std::vector<float>> tuples(200000, std::vector<float>(world));
  std::vector<std::vector<std::uint16_t>> btuples(200000, std::vector<std::uint16_t>(world));
  std::size_t order_sensitive = 0;
  for (std::size_t i = 0; i < tuples.size(); ++i) {
    for (std::uint32_t r = 0; r < world; ++r) {
      tuples[i][r] = std::ldexp(mantissa(rng), exponent(rng));
      btuples[i][r] = static_cast<std::uint16_t>(bits_of(tuples[i][r]) >> 16);
    }
    float reverse = tuples[i][world - 1];
    for (std::uint32_t r = world - 1; r-- > 0;) reverse = reverse + tuples[i][r];
    order_sensitive += bits_of(reverse) != bits_of(reference_fold_fp32(tuples[i]));
  }
  // Two-rank sums commute; from three ranks on the order matters.
  check(world == 2 ? order_sensitive == 0 : order_sensitive > tuples.size() / 20, "random FP32 tuples are order-sensitive (" +
                                                  std::to_string(order_sensitive) + ")");
  fold_fp32_tuples(tuples, world, "random");
  fold_bf16_tuples(btuples, world, "random");
}
}  // namespace

int main() {
  fixed_order_cases();
  for (std::uint32_t world : {2U, 3U, 4U}) {
    fold_fp32_tuples(exhaustive(fp32_specials, world), world, "special");
    fold_bf16_tuples(exhaustive(bf16_specials, world), world, "special");
  }
  for (std::uint32_t world : {2U, 4U, 8U}) random_cases(world);
  // All 2^16 BF16 patterns against +0 and 1 at world 4 (rounding, NaNs, subnormals).
  std::vector<std::vector<std::uint16_t>> all;
  for (std::uint32_t v = 0; v < 65536; ++v) {
    all.push_back({static_cast<std::uint16_t>(v), 0x0000, 0x0000, 0x0000});
    all.push_back({0x3f80, static_cast<std::uint16_t>(v), 0x8000, static_cast<std::uint16_t>(v)});
  }
  fold_bf16_tuples(all, 4, "all-bf16");
  if (failures) {
    std::fprintf(stderr, "r4 fold test: %d failures\n", failures);
    return 1;
  }
  std::printf("r4 fold test passed: FP32/BF16 R4 equals the host reference for world 2..8\n");
  return 0;
}
