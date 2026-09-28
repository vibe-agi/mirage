#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#ifdef MIRAGE_PREFILL_CUDA_TEST
#include <cuda.h>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace native = mirage::backends::deepseek_v41_ffn;
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
#ifdef MIRAGE_PREFILL_CUDA_TEST
void checked(CUresult status) {
  if (status == CUDA_SUCCESS) return;
  const char* name{};
  cuGetErrorName(status, &name);
  throw std::runtime_error(name == nullptr ? "CUDA failure" : name);
}
#endif

int main(int argc, char** argv) try {
  (void)argv;
  require(argc == 1 || argc == 2, "optional argument: the C16 glue cubin");
  for (const auto p : {std::uint64_t{1}, std::uint64_t{15}, std::uint64_t{511},
                       std::uint64_t{512}, std::numeric_limits<std::uint64_t>::max()})
    require(native::prefill16_window(p).rows == 0, "invalid position admitted");
  std::array<int, 128> ring;
  ring.fill(-1);
  std::vector<std::vector<int>> expected;
  for (int start = 0; start < 512; start += 16) {
    const auto w = native::prefill16_window(static_cast<std::uint64_t>(start));
    require(w.rows <= 143 && w.indices <= 128, "window footprint exceeds bound");
    std::vector<int> snapshot;
    for (int i = 0; i < w.history_rows; ++i)
      snapshot.push_back(ring[(w.history_start + i) % 128]);
    for (int p = start; p < start + 16; ++p) {
      snapshot.push_back(p);
      ring[p % 128] = p;
    }
    for (const int ratio : {0, 1, 2}) {
      const int compressed = ratio == 0 ? 0 : (start + 16) / ratio;
      require(w.rows + compressed <= static_cast<int>(native::prefill16_max_kv_rows) &&
                  w.indices + compressed <= static_cast<int>(native::prefill16_max_topk),
              "scratch footprint exceeds bound");
      std::vector<int> indices;
      for (int q = start; q < start + 16; ++q) {
        int count{};
        for (int p = std::max(0, q - 127); p <= q; ++p, ++count) {
          require(snapshot.at(p - w.history_start) == p, "ring overwrite lost history");
          indices.push_back(p - w.history_start);
        }
        while (count++ < w.indices) indices.push_back(-1);
        for (int k = 0; k < compressed; ++k)
          indices.push_back(k < (q + 1) / ratio ? w.rows + k : -1);
      }
      expected.push_back(std::move(indices));
    }
  }
  require(expected.size() == 96, "host case inventory differs");
  if (argc == 1) {
    std::cout << "32 aligned positions / 96 ring, ordering and footprint cases passed\n";
    return 0;
  }

#ifdef MIRAGE_PREFILL_CUDA_TEST
  checked(cuInit(0));
  CUdevice device{};
  checked(cuDeviceGet(&device, 0));
  int major{}, minor{};
  checked(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
  checked(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
  require(major == 12 && minor == 1, "GPU probe requires sm_121");
  CUcontext context{};
  checked(cuDevicePrimaryCtxRetain(&context, device));
  checked(cuCtxSetCurrent(context));
  CUmodule module{};
  checked(cuModuleLoad(&module, argv[1]));
  CUfunction topk{}, mask{};
  checked(cuModuleGetFunction(&topk, module, "deepseek_v41_c16_causal_topk"));
  checked(cuModuleGetFunction(&mask, module, "deepseek_v41_c16_candidate_mask"));
  constexpr std::size_t guard = 64, capacity = 16 * native::prefill16_max_topk;
  std::vector<int> observed(capacity + 2 * guard);
  constexpr unsigned int poison = 0x5a5a5a5aU;
  CUdeviceptr allocation{};
  checked(cuMemAlloc(&allocation, observed.size() * sizeof(int)));
  CUdeviceptr output = allocation + guard * sizeof(int);
  std::size_t test{};
  for (int start = 0; start < 512; start += 16) {
    int rows = native::prefill16_window(static_cast<std::uint64_t>(start)).rows;
    for (int ratio : {0, 1, 2}) {
      int compressed = ratio == 0 ? 0 : (start + 16) / ratio;
      checked(cuMemsetD32(allocation, poison, observed.size()));
      std::array<void*, 5> args{&start, &rows, &compressed, &ratio, &output};
      checked(cuLaunchKernel(topk, 16, 1, 1, 256, 1, 1, 0, nullptr, args.data(), nullptr));
      checked(cuMemcpyDtoH(observed.data(), allocation, observed.size() * sizeof(int)));
      for (std::size_t i = 0; i < observed.size(); ++i)
        require(observed[i] == (i >= guard && i < guard + expected[test].size()
                                   ? expected[test][i - guard] : static_cast<int>(poison)),
                "CUDA top-k value/order/guard differs");
      ++test;
      if (ratio == 0) continue;
      int state_rows = 512;
      checked(cuMemsetD32(allocation, poison, observed.size()));
      std::array<void*, 4> mask_args{&start, &ratio, &state_rows, &output};
      checked(cuLaunchKernel(mask, 2, 16, 1, 256, 1, 1, 0, nullptr, mask_args.data(), nullptr));
      checked(cuMemcpyDtoH(observed.data(), allocation, observed.size() * sizeof(int)));
      const auto* bytes = reinterpret_cast<const unsigned char*>(observed.data());
      for (std::size_t i = 0; i < observed.size() * sizeof(int); ++i) {
        const auto offset = i - guard * sizeof(int);
        auto value = static_cast<unsigned char>(0x5a);
        if (i >= guard * sizeof(int) && offset < 16 * 512) {
          const auto visible = (start + offset / 512 + 1) / static_cast<std::size_t>(ratio);
          value = static_cast<unsigned char>(offset % 512 < ((visible + 7) / 8) * 8 &&
                                            offset % 512 < static_cast<std::size_t>((start + 16) / ratio));
        }
        require(bytes[i] == value, "CUDA candidate mask/guard differs");
      }
    }
  }
  checked(cuMemFree(allocation));
  checked(cuModuleUnload(module));
  checked(cuDevicePrimaryCtxRelease(device));
  std::cout << "96 CUDA top-k + 64 candidate-mask cases passed with front/tail guards\n";
  return 0;
#else
  throw std::runtime_error("cubin execution requires MIRAGE_PREFILL_CUDA_TEST build");
#endif
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
