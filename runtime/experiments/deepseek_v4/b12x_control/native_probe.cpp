#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "deepseek_v4_w4a16_m1_e6.h"

namespace {
void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}

std::vector<std::byte> read(const std::filesystem::path& path,
                            std::size_t expected) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || static_cast<std::size_t>(stream.tellg()) != expected)
    throw std::runtime_error("artifact size differs: " + path.string());
  std::vector<std::byte> bytes(expected);
  stream.seekg(0);
  if (!stream.read(reinterpret_cast<char*>(bytes.data()), expected))
    throw std::runtime_error("artifact read failed: " + path.string());
  return bytes;
}

struct DeviceBuffer {
  void* value{};
  explicit DeviceBuffer(std::size_t bytes) { check(cudaMalloc(&value, bytes), "cudaMalloc"); }
  DeviceBuffer(const std::filesystem::path& path, std::size_t bytes)
      : DeviceBuffer(bytes) {
    const auto source = read(path, bytes);
    check(cudaMemcpy(value, source.data(), bytes, cudaMemcpyHostToDevice),
          "cudaMemcpy H2D");
  }
  ~DeviceBuffer() { if (value) cudaFree(value); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("usage: native_probe ARTIFACT_DIR");
  const std::filesystem::path root(argv[1]);
  constexpr std::size_t hidden_bytes = 4096 * 2;
  DeviceBuffer input(root / "input.bf16", hidden_bytes);
  DeviceBuffer w13(root / "w13.u8", 50'331'648);
  DeviceBuffer w13_scale(root / "w13_scale.u8", 3'145'728);
  DeviceBuffer w2(root / "w2.u8", 25'165'824);
  DeviceBuffer w2_scale(root / "w2_scale.u8", 1'572'864);
  DeviceBuffer unit(root / "unit.f32", 6 * 4);
  DeviceBuffer ids(root / "ids.i32", 6 * 4);
  DeviceBuffer weights(root / "weights.f32", 6 * 4);
  DeviceBuffer intermediate(6 * 8 * 128 * 4);
  DeviceBuffer output(hidden_bytes);
  DeviceBuffer barrier_count(4), barrier_epoch(4);
  check(cudaMemset(barrier_count.value, 0, 4), "clear barrier count");
  check(cudaMemset(barrier_epoch.value, 0, 4), "clear barrier epoch");

  mirage_deepseek_v4_w4a16_m1_e6_Kernel_Module_t module{};
  mirage_deepseek_v4_w4a16_m1_e6_Kernel_Module_Load(&module);
  mirage_deepseek_v4_w4a16_m1_e6_Tensor_barrier_count_t count{
      barrier_count.value};
  mirage_deepseek_v4_w4a16_m1_e6_Tensor_barrier_epoch_t epoch{
      barrier_epoch.value};
  const auto launch = [&] {
    const auto status = cute_dsl_mirage_deepseek_v4_w4a16_m1_e6_wrapper(
        &module, input.value, w13.value, w13_scale.value, unit.value,
        unit.value, unit.value, intermediate.value, w2.value, w2_scale.value,
        unit.value, ids.value, weights.value, output.value, &count, &epoch,
        1, 48, nullptr);
    if (status) throw std::runtime_error("AOT wrapper launch failed");
  };
  for (int i = 0; i < 10; ++i) launch();
  check(cudaDeviceSynchronize(), "warmup synchronize");
  cudaEvent_t begin{}, end{};
  check(cudaEventCreate(&begin), "create begin event");
  check(cudaEventCreate(&end), "create end event");
  check(cudaEventRecord(begin), "record begin");
  for (int i = 0; i < 200; ++i) launch();
  check(cudaEventRecord(end), "record end");
  check(cudaEventSynchronize(end), "timed synchronize");
  float elapsed{};
  check(cudaEventElapsedTime(&elapsed, begin, end), "elapsed time");
  check(cudaEventDestroy(begin), "destroy begin event");
  check(cudaEventDestroy(end), "destroy end event");

  std::vector<std::byte> actual(hidden_bytes);
  check(cudaMemcpy(actual.data(), output.value, hidden_bytes,
                   cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
  const auto expected = read(root / "reference_output.bf16", hidden_bytes);
  const bool exact = actual == expected;
  mirage_deepseek_v4_w4a16_m1_e6_Kernel_Module_Unload(&module);
  std::cout << "{\"bit_exact\":" << (exact ? "true" : "false")
            << ",\"kernel_ms\":" << elapsed / 200.0F << "}\n";
  return exact ? 0 : 1;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 2;
}
