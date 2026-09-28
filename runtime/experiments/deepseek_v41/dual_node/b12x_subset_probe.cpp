#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "deepseek_v41_w4a16_m1_e192_fused.h"
#include "deepseek_v41_w4a16_m1_e192_sum.h"

namespace {
constexpr std::size_t hidden = 5120, intermediate = 2304, top_k = 6;
constexpr std::size_t selected_experts = 6, owner_experts = 192;
constexpr std::size_t w13_slot = 11'796'480, w13_scale_slot = 737'280;
constexpr std::size_t w2_slot = 5'898'240, w2_scale_slot = 368'640;
constexpr std::size_t fc1_elements = top_k * 2 * intermediate;
constexpr std::size_t activated_elements = top_k * intermediate;
constexpr std::size_t fc2_elements = top_k * hidden;
constexpr std::size_t fc1_scratch_elements = 442'368;
constexpr std::size_t fc2_scratch_elements = 491'520;
constexpr std::size_t lock_elements = 48 * 4 + 2;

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

float elapsed(cudaStream_t stream, const auto& operation, int iterations) {
  cudaEvent_t begin{}, end{};
  check(cudaEventCreate(&begin), "create begin event");
  check(cudaEventCreate(&end), "create end event");
  check(cudaEventRecord(begin, stream), "record begin");
  for (int index = 0; index < iterations; ++index) operation();
  check(cudaEventRecord(end, stream), "record end");
  check(cudaEventSynchronize(end), "timed synchronize");
  float milliseconds{};
  check(cudaEventElapsedTime(&milliseconds, begin, end), "elapsed time");
  check(cudaEventDestroy(begin), "destroy begin event");
  check(cudaEventDestroy(end), "destroy end event");
  return milliseconds / static_cast<float>(iterations);
}

float bf16(std::uint16_t value) {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float result{};
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 11)
    throw std::runtime_error(
        "usage: b12x_subset_probe ARTIFACT ORACLE OWNER "
        "PACKED_GLOBAL_ID{0..5} OUTPUT");
  const std::filesystem::path artifact(argv[1]), oracle(argv[2]), output(argv[10]);
  const int owner = std::stoi(argv[3]);
  if (owner != 0 && owner != 1) throw std::runtime_error("owner differs");

  std::array<std::int32_t, selected_experts> packed_ids{};
  std::array<bool, owner_experts> used{};
  for (std::size_t slot = 0; slot < selected_experts; ++slot) {
    packed_ids[slot] = std::stoi(argv[4 + slot]);
    if (packed_ids[slot] < owner * 192 || packed_ids[slot] >= (owner + 1) * 192)
      throw std::runtime_error("packed Expert owner differs");
    if (std::find(packed_ids.begin(), packed_ids.begin() + slot,
                  packed_ids[slot]) != packed_ids.begin() + slot)
      throw std::runtime_error("packed Expert repeats");
  }

  const auto global_ids = read_array<std::int64_t, top_k>(oracle / "route_ids_i64.bin");
  auto weights = read_array<float, top_k>(oracle / "route_weights_fp32.bin");
  std::array<std::int32_t, top_k> local_ids{};
  for (std::size_t route = 0; route < top_k; ++route) {
    const auto found = std::find(packed_ids.begin(), packed_ids.end(), global_ids[route]);
    if (found != packed_ids.end()) {
      local_ids[route] = static_cast<std::int32_t>(global_ids[route] - owner * 192);
      used[local_ids[route]] = true;
    } else if (global_ids[route] / 192 == owner) {
      throw std::runtime_error("local route is absent from packed Experts");
    }
  }
  for (std::size_t route = 0; route < top_k; ++route) {
    if (global_ids[route] / 192 == owner) continue;
    weights[route] = 0.0F;
    const auto dummy = std::find_if(packed_ids.begin(), packed_ids.end(),
                                    [&](const auto id) {
      return !used[static_cast<std::size_t>(id - owner * 192)];
    });
    if (dummy == packed_ids.end()) throw std::runtime_error("no dummy Expert remains");
    local_ids[route] = *dummy - owner * 192;
    used[local_ids[route]] = true;
  }

  std::array<float, owner_experts> unit{};
  unit.fill(1.0F);
  DeviceBuffer input(oracle / "input_bf16.bin", hidden * 2);
  DeviceBuffer source_w13(artifact / "w13.u8", selected_experts * w13_slot);
  DeviceBuffer source_w13_scale(artifact / "w13_scale.u8",
                                selected_experts * w13_scale_slot);
  DeviceBuffer source_w2(artifact / "w2.u8", selected_experts * w2_slot);
  DeviceBuffer source_w2_scale(artifact / "w2_scale.u8",
                               selected_experts * w2_scale_slot);
  DeviceBuffer w13(owner_experts * w13_slot),
      w13_scale(owner_experts * w13_scale_slot);
  DeviceBuffer w2(owner_experts * w2_slot),
      w2_scale(owner_experts * w2_scale_slot);
  DeviceBuffer scales(unit), ids(local_ids), route_weights(weights);
  DeviceBuffer fc1(fc1_elements * sizeof(std::uint16_t));
  DeviceBuffer activated(activated_elements * sizeof(std::uint16_t));
  DeviceBuffer fc2(fc2_elements * sizeof(std::uint16_t));
  DeviceBuffer fc1_scratch(fc1_scratch_elements * sizeof(float));
  DeviceBuffer fc2_scratch(fc2_scratch_elements * sizeof(float));
  DeviceBuffer locks(lock_elements * sizeof(std::int32_t));
  DeviceBuffer result(hidden * sizeof(std::uint16_t));
  check(cudaMemset(locks.value, 0, lock_elements * sizeof(std::int32_t)),
        "clear locks");
  cudaStream_t stream{};

  const auto copy_slots = [&] {
    for (std::size_t slot = 0; slot < selected_experts; ++slot) {
      const auto destination_slot =
          static_cast<std::size_t>(packed_ids[slot] - owner * 192);
      const auto copy = [&](DeviceBuffer& destination, const DeviceBuffer& source,
                            std::size_t bytes) {
        check(cudaMemcpyAsync(static_cast<std::byte*>(destination.value) +
                                  destination_slot * bytes,
                              static_cast<std::byte*>(source.value) + slot * bytes,
                              bytes, cudaMemcpyDeviceToDevice, stream),
              "cudaMemcpy D2D");
      };
      copy(w13, source_w13, w13_slot);
      copy(w13_scale, source_w13_scale, w13_scale_slot);
      copy(w2, source_w2, w2_slot);
      copy(w2_scale, source_w2_scale, w2_scale_slot);
    }
  };

  mirage_deepseek_v41_w4a16_m1_e192_fused_Kernel_Module_t fused_module{};
  mirage_deepseek_v41_w4a16_m1_e192_sum_Kernel_Module_t sum_module{};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Kernel_Module_Load(&fused_module);
  mirage_deepseek_v41_w4a16_m1_e192_sum_Kernel_Module_Load(&sum_module);
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_w13_i32_flat_t w13_arg{w13.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_w2_i32_flat_t w2_arg{w2.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_fc1_bf16_flat_t fc1_arg{fc1.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_activated_bf16_flat_t activated_arg{
      activated.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_fc2_bf16_flat_t fc2_arg{fc2.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_w13_scales_i32_flat_t w13_scale_arg{
      w13_scale.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_w2_scales_i32_flat_t w2_scale_arg{
      w2_scale.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_w13_global_scale_t w13_global_arg{
      scales.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_w2_global_scale_t w2_global_arg{
      scales.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_packed_route_indices_t routes_arg{
      ids.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_block_expert_ids_t experts_arg{
      ids.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_packed_route_count_t route_count_arg{
      ids.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_fc1_c_tmp_f32_flat_t fc1_scratch_arg{
      fc1_scratch.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_fc2_c_tmp_f32_flat_t fc2_scratch_arg{
      fc2_scratch.value};
  mirage_deepseek_v41_w4a16_m1_e192_fused_Tensor_locks_i32_flat_t locks_arg{
      locks.value};
  const auto launch = [&] {
    if (cute_dsl_mirage_deepseek_v41_w4a16_m1_e192_fused_wrapper(
            &fused_module, input.value, &w13_arg, &w2_arg, &fc1_arg,
            &activated_arg, &fc2_arg, &w13_scale_arg, &w2_scale_arg,
            &w13_global_arg, &w2_global_arg, &routes_arg, &experts_arg,
            &route_count_arg, route_weights.value, &fc1_scratch_arg,
            &fc2_scratch_arg, &locks_arg, 1, 144, stream) ||
        cute_dsl_mirage_deepseek_v41_w4a16_m1_e192_sum_wrapper(
            &sum_module, fc2.value, result.value, 1, stream))
      throw std::runtime_error("AOT fused owner launch failed");
  };

  copy_slots();
  for (int index = 0; index < 10; ++index) launch();
  check(cudaStreamSynchronize(stream), "warmup synchronize");
  const auto kernel_ms = elapsed(stream, launch, 200);
  const auto gather_ms = elapsed(stream, copy_slots, 50);
  const auto combined_ms = elapsed(stream, [&] { copy_slots(); launch(); }, 50);

  std::array<std::uint16_t, hidden> actual{};
  check(cudaMemcpyAsync(actual.data(), result.value, sizeof(actual),
                        cudaMemcpyDeviceToHost, stream), "output download");
  check(cudaStreamSynchronize(stream), "output synchronize");
  const auto expected = read_array<float, hidden>(
      oracle / (owner ? "routed_rank1_fp32.bin" : "routed_rank0_fp32.bin"));
  double dot{}, actual_squared{}, expected_squared{}, error_squared{};
  float max_abs{};
  for (std::size_t index = 0; index < hidden; ++index) {
    const auto value = bf16(actual[index]);
    const auto error = value - expected[index];
    dot += static_cast<double>(value) * expected[index];
    actual_squared += static_cast<double>(value) * value;
    expected_squared += static_cast<double>(expected[index]) * expected[index];
    error_squared += static_cast<double>(error) * error;
    max_abs = std::max(max_abs, std::abs(error));
  }
  std::ofstream output_stream(output, std::ios::binary | std::ios::trunc);
  if (!output_stream.write(reinterpret_cast<const char*>(actual.data()), sizeof(actual)))
    throw std::runtime_error("owner output write failed");
  output_stream.close();
  mirage_deepseek_v41_w4a16_m1_e192_sum_Kernel_Module_Unload(&sum_module);
  mirage_deepseek_v41_w4a16_m1_e192_fused_Kernel_Module_Unload(&fused_module);
  std::cout << "{\"owner\":" << owner << ",\"kernel_ms\":" << kernel_ms
            << ",\"gather_ms\":" << gather_ms
            << ",\"combined_ms\":" << combined_ms
            << ",\"cosine\":"
            << dot / std::sqrt(actual_squared * expected_squared)
            << ",\"relative_l2\":" << std::sqrt(error_squared / expected_squared)
            << ",\"max_abs\":" << max_abs << "}\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
