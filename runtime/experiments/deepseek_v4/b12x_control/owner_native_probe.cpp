#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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

#include "deepseek_v4_w4a16_m1_e128.h"

namespace {
constexpr std::size_t hidden = 4096, top_k = 6, owner_experts = 128;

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

template <class T, std::size_t N>
std::array<T, N> read_array(const std::filesystem::path& path) {
  const auto bytes = read(path, sizeof(T) * N);
  std::array<T, N> result{};
  std::memcpy(result.data(), bytes.data(), bytes.size());
  return result;
}

struct DeviceBuffer {
  void* value{};
  explicit DeviceBuffer(std::size_t bytes) {
    check(cudaMalloc(&value, bytes), "cudaMalloc");
  }
  DeviceBuffer(const std::filesystem::path& path, std::size_t bytes)
      : DeviceBuffer(bytes) {
    const auto source = read(path, bytes);
    check(cudaMemcpy(value, source.data(), bytes, cudaMemcpyHostToDevice),
          "cudaMemcpy H2D");
  }
  template <class T, std::size_t N>
  explicit DeviceBuffer(const std::array<T, N>& source)
      : DeviceBuffer(sizeof(source)) {
    check(cudaMemcpy(value, source.data(), sizeof(source), cudaMemcpyHostToDevice),
          "cudaMemcpy H2D");
  }
  ~DeviceBuffer() {
    if (value) cudaFree(value);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 11)
    throw std::runtime_error(
        "usage: owner_native_probe OWNER_ARTIFACT CONTROL OWNER "
        "GLOBAL_ID{0..5} OUTPUT");
  const std::filesystem::path artifact(argv[1]), control(argv[2]), output(argv[10]);
  const int owner = std::stoi(argv[3]);
  if (owner != 0 && owner != 1) throw std::runtime_error("owner differs");

  std::array<std::int32_t, top_k> global_ids{}, local_ids{};
  std::array<bool, owner_experts> used{};
  for (std::size_t slot = 0; slot < top_k; ++slot) {
    global_ids[slot] = std::stoi(argv[4 + slot]);
    if (global_ids[slot] < 0 || global_ids[slot] >= 256)
      throw std::runtime_error("global Expert ID differs");
    if (global_ids[slot] / 128 == owner) {
      local_ids[slot] = global_ids[slot] % 128;
      if (used[local_ids[slot]]) throw std::runtime_error("route repeats Expert");
      used[local_ids[slot]] = true;
    }
  }
  auto weights = read_array<float, top_k>(control / "weights.f32");
  int next_dummy{};
  for (std::size_t slot = 0; slot < top_k; ++slot) {
    if (global_ids[slot] / 128 == owner) continue;
    while (used[next_dummy]) ++next_dummy;
    local_ids[slot] = next_dummy;
    used[next_dummy++] = true;
    weights[slot] = 0.0F;
  }
  std::array<float, owner_experts> unit{};
  unit.fill(1.0F);

  DeviceBuffer input(control / "input.bf16", hidden * 2);
  DeviceBuffer w13(artifact / "w13.u8", 1'073'741'824);
  DeviceBuffer w13_scale(artifact / "w13_scale.u8", 67'108'864);
  DeviceBuffer w2(artifact / "w2.u8", 536'870'912);
  DeviceBuffer w2_scale(artifact / "w2_scale.u8", 33'554'432);
  DeviceBuffer scales(unit), ids(local_ids), route_weights(weights);
  DeviceBuffer intermediate(top_k * 8 * 128 * 4);
  DeviceBuffer result(hidden * 2), barrier_count(4), barrier_epoch(4);
  check(cudaMemset(barrier_count.value, 0, 4), "clear barrier count");
  check(cudaMemset(barrier_epoch.value, 0, 4), "clear barrier epoch");

  mirage_deepseek_v4_w4a16_m1_e128_Kernel_Module_t module{};
  mirage_deepseek_v4_w4a16_m1_e128_Kernel_Module_Load(&module);
  mirage_deepseek_v4_w4a16_m1_e128_Tensor_barrier_count_t count{
      barrier_count.value};
  mirage_deepseek_v4_w4a16_m1_e128_Tensor_barrier_epoch_t epoch{
      barrier_epoch.value};
  const auto launch = [&] {
    const auto status = cute_dsl_mirage_deepseek_v4_w4a16_m1_e128_wrapper(
        &module, input.value, w13.value, w13_scale.value, scales.value,
        scales.value, scales.value, intermediate.value, w2.value,
        w2_scale.value, scales.value, ids.value, route_weights.value,
        result.value, &count, &epoch, 1, 48, nullptr);
    if (status) throw std::runtime_error("AOT owner launch failed");
  };
  for (int index = 0; index < 10; ++index) launch();
  check(cudaDeviceSynchronize(), "warmup synchronize");
  cudaEvent_t begin{}, end{};
  check(cudaEventCreate(&begin), "create begin event");
  check(cudaEventCreate(&end), "create end event");
  check(cudaEventRecord(begin), "record begin");
  for (int index = 0; index < 200; ++index) launch();
  check(cudaEventRecord(end), "record end");
  check(cudaEventSynchronize(end), "timed synchronize");
  float elapsed{};
  check(cudaEventElapsedTime(&elapsed, begin, end), "elapsed time");
  check(cudaEventDestroy(begin), "destroy begin event");
  check(cudaEventDestroy(end), "destroy end event");

  std::vector<std::byte> host(hidden * 2);
  check(cudaMemcpy(host.data(), result.value, host.size(), cudaMemcpyDeviceToHost),
        "cudaMemcpy D2H");
  std::ofstream stream(output, std::ios::binary | std::ios::trunc);
  if (!stream.write(reinterpret_cast<const char*>(host.data()), host.size()))
    throw std::runtime_error("owner output write failed");
  stream.close();
  mirage_deepseek_v4_w4a16_m1_e128_Kernel_Module_Unload(&module);
  std::cout << "{\"owner\":" << owner << ",\"kernel_ms\":"
            << elapsed / 200.0F << "}\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
