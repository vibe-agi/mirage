// M6 probe: mirage_v41_main_hidden_mean (cuda/main_hidden_v41.cu) against a
// CPU model of torch's BF16 mean(dim=2) over the 4 hc copies: FP32 sum from 0
// in index order, * 0.25f, round-to-nearest-even to BF16. Random rows with
// wide exponent spreads, signed zeros, the row/export strides of both callers
// (decode: 40960 / 30720 B; prefill: the chunk's hc row bytes) and every third.
// Not run yet (no nvcc in the devcontainer); build in a GPU window:
//
//   nvcc -std=c++17 -O2 -arch=sm_121 -Xcompiler=-Wall,-Wextra,-Werror \
//     -I runtime/backends/deepseek_v41_ffn/include \
//     runtime/experiments/deepseek_v41/tp4/probes/main_hidden_probe.cu \
//     runtime/backends/deepseek_v41_ffn/cuda/main_hidden_v41.cu -o main_hidden_probe
//   ./main_hidden_probe            # prints "main_hidden_probe PASS rows=..." and exits 0
//
// The torch twin (the real gate, with torch on the GB10):
//   h = torch.from_numpy(bits).view(torch.bfloat16).view(rows, 4, 5120).cuda()
//   ref = h.mean(dim=2)            # compare bit for bit with the kernel's third
#include "mirage/backends/deepseek_v41_ffn/main_hidden_v41.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call)                                                                                   \
  do {                                                                                                \
    const cudaError_t status_ = (call);                                                               \
    if (status_ != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(status_)); \
      std::exit(1);                                                                                   \
    }                                                                                                 \
  } while (false)

namespace {

constexpr int columns = MIRAGE_V41_MAIN_HIDDEN_THIRD;
constexpr int width = MIRAGE_V41_MAIN_HIDDEN_WIDTH;

float bf16_to_float(std::uint16_t bits) {
  const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

// c10::BFloat16's round_to_nearest_even (NaN -> 0x7FC0).
std::uint16_t float_to_bf16(float value) {
  std::uint32_t word;
  std::memcpy(&word, &value, sizeof(word));
  if (std::isnan(value)) return 0x7FC0;
  const std::uint32_t rounding_bias = ((word >> 16) & 1U) + 0x7FFFU;
  return static_cast<std::uint16_t>((word + rounding_bias) >> 16);
}

// torch: acc = 0; acc += a_i (i = 0..3); acc * (1/4); cast. Host FP32 adds are
// IEEE round-to-nearest (no FMA possible here, no -ffast-math).
std::uint16_t reference(const std::uint16_t* row, int hc_stride_elements, int column) {
  volatile float acc = 0.0F;
  for (int copy = 0; copy < 4; ++copy) acc = acc + bf16_to_float(row[copy * columns + column]);
  static_cast<void>(hc_stride_elements);
  return float_to_bf16(static_cast<float>(acc) * 0.25F);
}

std::uint16_t random_bf16(std::mt19937_64& rng) {
  switch (rng() % 8) {
    case 0: return 0x0000;  // +0
    case 1: return 0x8000;  // -0
    case 2: return static_cast<std::uint16_t>(rng());  // any bits (incl. subnormals; NaN/inf filtered below)
    default: {
      // Hidden-state-like magnitudes with a wide exponent spread (2^-30 .. 2^30).
      const int exponent = 127 - 30 + static_cast<int>(rng() % 61);
      const std::uint16_t mantissa = static_cast<std::uint16_t>(rng() & 0x7F);
      const std::uint16_t sign = static_cast<std::uint16_t>((rng() & 1U) << 15);
      return static_cast<std::uint16_t>(sign | (static_cast<std::uint16_t>(exponent) << 7) | mantissa);
    }
  }
}

bool finite_bf16(std::uint16_t bits) { return ((bits >> 7) & 0xFF) != 0xFF; }

}  // namespace

int main() {
  std::mt19937_64 rng(20261021);
  struct Case {
    int rows;
    long long hc_stride_bytes, out_stride_bytes;
  };
  const Case cases[] = {{1, 40960, 30720}, {8, 40960, 30720}, {128, 40960, 30720}, {5, 40960 + 256, 30720 + 512}};
  std::uint64_t checked = 0, mismatches = 0;
  for (const auto& item : cases) {
    const auto hc_bytes = static_cast<std::size_t>(item.rows) * static_cast<std::size_t>(item.hc_stride_bytes);
    const auto out_bytes = static_cast<std::size_t>(item.rows) * static_cast<std::size_t>(item.out_stride_bytes);
    std::vector<std::uint8_t> hc(hc_bytes, 0xA5), out(out_bytes, 0xC3), got(out_bytes);
    for (int row = 0; row < item.rows; ++row) {
      auto* values = reinterpret_cast<std::uint16_t*>(hc.data() + static_cast<std::size_t>(row) * item.hc_stride_bytes);
      for (int index = 0; index < 4 * columns; ++index) {
        std::uint16_t bits = random_bf16(rng);
        while (!finite_bf16(bits)) bits = random_bf16(rng);
        values[index] = bits;
      }
    }
    void* hc_device{};
    void* out_device{};
    CHECK(cudaMalloc(&hc_device, hc_bytes));
    CHECK(cudaMalloc(&out_device, out_bytes));
    CHECK(cudaMemcpy(hc_device, hc.data(), hc_bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(out_device, out.data(), out_bytes, cudaMemcpyHostToDevice));
    for (int third = 0; third < 3; ++third)
      CHECK(mirage_v41_main_hidden_mean(hc_device, item.hc_stride_bytes, item.rows, out_device,
                                        item.out_stride_bytes, third, nullptr));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(got.data(), out_device, out_bytes, cudaMemcpyDeviceToHost));
    for (int row = 0; row < item.rows; ++row) {
      const auto* values =
          reinterpret_cast<const std::uint16_t*>(hc.data() + static_cast<std::size_t>(row) * item.hc_stride_bytes);
      const auto* result =
          reinterpret_cast<const std::uint16_t*>(got.data() + static_cast<std::size_t>(row) * item.out_stride_bytes);
      for (int third = 0; third < 3; ++third)
        for (int column = 0; column < columns; ++column) {
          const auto want = reference(values, 4 * columns, column);
          const auto have = result[third * columns + column];
          ++checked;
          if (want != have && ++mismatches <= 10)
            std::fprintf(stderr, "row %d third %d column %d: want %04x got %04x\n", row, third, column, want, have);
        }
      // Bytes past the row's 15360 elements (stride padding) are untouched.
      for (long long byte = static_cast<long long>(width) * 2; byte < item.out_stride_bytes; ++byte)
        if (got[static_cast<std::size_t>(row) * item.out_stride_bytes + byte] != 0xC3) ++mismatches;
    }
    CHECK(cudaFree(hc_device));
    CHECK(cudaFree(out_device));
  }
  // Argument checks fail closed before any launch.
  int dummy = 0;
  if (mirage_v41_main_hidden_mean(&dummy, 40960, 1, &dummy, 30720, 0, nullptr) != cudaErrorInvalidValue ||
      mirage_v41_main_hidden_mean(nullptr, 40960, 1, &dummy, 30720, 0, nullptr) != cudaErrorInvalidValue ||
      mirage_v41_main_hidden_mean(&dummy, 40958, 1, &dummy + 1, 30720, 0, nullptr) != cudaErrorInvalidValue ||
      mirage_v41_main_hidden_mean(&dummy, 40960, 1, &dummy + 1, 30720, 3, nullptr) != cudaErrorInvalidValue ||
      mirage_v41_main_hidden_mean(nullptr, 40960, 0, nullptr, 30720, 0, nullptr) != cudaSuccess)
    ++mismatches;
  std::printf("main_hidden_probe %s rows=%llu mismatches=%llu\n", mismatches == 0 ? "PASS" : "FAIL",
              static_cast<unsigned long long>(checked), static_cast<unsigned long long>(mismatches));
  return mismatches == 0 ? 0 : 1;
}
