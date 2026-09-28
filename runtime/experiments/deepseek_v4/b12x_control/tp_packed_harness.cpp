#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "deepseek_v4_w4a16_m1_e256_i1024_fused.h"
#include "deepseek_v4_w4a16_m1_e256_i1024_sum.h"

namespace {
constexpr std::size_t hidden = 4096, top_k = 6;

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
  std::vector<std::byte> result(expected);
  stream.seekg(0);
  if (!stream.read(reinterpret_cast<char*>(result.data()), expected))
    throw std::runtime_error("artifact read failed: " + path.string());
  return result;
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
  DeviceBuffer(const void* source, std::size_t bytes) : DeviceBuffer(bytes) {
    check(cudaMemcpy(value, source, bytes, cudaMemcpyHostToDevice),
          "cudaMemcpy H2D");
  }
  ~DeviceBuffer() { cudaFree(value); }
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
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

struct Result {
  std::array<std::uint16_t, hidden> output{};
  float milliseconds{};
};

Result run_rank(const std::filesystem::path& weights,
                const std::filesystem::path& oracle,
                const std::array<std::int32_t, top_k>& ids) {
  constexpr std::size_t w13_bytes = 1'073'741'824;
  constexpr std::size_t w13_scale_bytes = 67'108'864;
  constexpr std::size_t w2_bytes = 536'870'912;
  constexpr std::size_t w2_scale_bytes = 33'554'432;
  constexpr std::size_t global_scale_bytes = 1'024;
  constexpr std::size_t fc_bytes = top_k * hidden * sizeof(std::uint16_t);
  constexpr std::size_t activated_bytes = top_k * 1024 * sizeof(std::uint16_t);
  constexpr std::size_t fc1_scratch_bytes = 196'608 * sizeof(float);
  constexpr std::size_t fc2_scratch_bytes = 393'216 * sizeof(float);
  constexpr std::size_t locks_bytes = 194 * sizeof(std::int32_t);

  DeviceBuffer input(oracle / "input.bf16", hidden * sizeof(std::uint16_t));
  DeviceBuffer route_weights(oracle / "weights.f32", top_k * sizeof(float));
  DeviceBuffer routes(ids.data(), sizeof(ids));
  DeviceBuffer w13(weights / "w13.i32", w13_bytes);
  DeviceBuffer w13_scale(weights / "w13_scale.u8", w13_scale_bytes);
  DeviceBuffer w13_global(weights / "w13_global_scale.f32", global_scale_bytes);
  DeviceBuffer w2(weights / "w2.i32", w2_bytes);
  DeviceBuffer w2_scale(weights / "w2_scale.u8", w2_scale_bytes);
  DeviceBuffer w2_global(weights / "w2_global_scale.f32", global_scale_bytes);
  DeviceBuffer fc(fc_bytes), activated(activated_bytes), output(hidden * 2);
  DeviceBuffer fc1_scratch(fc1_scratch_bytes), fc2_scratch(fc2_scratch_bytes);
  DeviceBuffer locks(locks_bytes);
  check(cudaMemset(locks.value, 0, locks_bytes), "clear locks");

  cudaStream_t stream{};
  check(cudaStreamCreate(&stream), "create stream");
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_t fused{};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_t sum{};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_Load(&fused);
  mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_Load(&sum);

  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_i32_flat_t w13_arg{w13.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_i32_flat_t w2_arg{w2.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc1_bf16_flat_t fc1_arg{fc.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_activated_bf16_flat_t activation_arg{activated.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc2_bf16_flat_t fc2_arg{fc.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_scales_i32_flat_t w13_scale_arg{w13_scale.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_scales_i32_flat_t w2_scale_arg{w2_scale.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_global_scale_t w13_global_arg{w13_global.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_global_scale_t w2_global_arg{w2_global.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_packed_route_indices_t route_arg{routes.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_block_expert_ids_t expert_arg{routes.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_packed_route_count_t count_arg{routes.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc1_c_tmp_f32_flat_t fc1_scratch_arg{fc1_scratch.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc2_c_tmp_f32_flat_t fc2_scratch_arg{fc2_scratch.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_locks_i32_flat_t locks_arg{locks.value};

  const auto launch = [&] {
    if (cute_dsl_mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_wrapper(
            &fused, input.value, &w13_arg, &w2_arg, &fc1_arg, &activation_arg,
            &fc2_arg, &w13_scale_arg, &w2_scale_arg, &w13_global_arg,
            &w2_global_arg, &route_arg, &expert_arg, &count_arg,
            route_weights.value, &fc1_scratch_arg, &fc2_scratch_arg,
            &locks_arg, 1, 144, stream) ||
        cute_dsl_mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_wrapper(
            &sum, fc.value, output.value, 1, stream))
      throw std::runtime_error("packed TP launch failed");
  };
  for (int index = 0; index < 10; ++index) launch();
  check(cudaStreamSynchronize(stream), "warmup synchronize");
  Result result;
  result.milliseconds = elapsed(stream, launch, 200);
  check(cudaMemcpyAsync(result.output.data(), output.value, hidden * 2,
                        cudaMemcpyDeviceToHost, stream), "output download");
  check(cudaStreamSynchronize(stream), "output synchronize");
  mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_Unload(&sum);
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_Unload(&fused);
  check(cudaStreamDestroy(stream), "destroy stream");
  return result;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 11)
    throw std::runtime_error(
        "usage: tp_packed_harness RANK0 RANK1 ORACLE EXPERT_ID{0..5} OUTPUT");
  const std::filesystem::path rank0(argv[1]), rank1(argv[2]), oracle(argv[3]);
  std::array<std::int32_t, top_k> ids{};
  for (std::size_t index = 0; index < top_k; ++index) ids[index] = std::stoi(argv[4 + index]);
  const auto left = run_rank(rank0, oracle, ids);
  const auto right = run_rank(rank1, oracle, ids);
  const auto reference = read(oracle / "reference_output.bf16", hidden * 2);
  const auto* expected = reinterpret_cast<const std::uint16_t*>(reference.data());
  std::array<float, hidden> combined{};
  double dot{}, actual_squared{}, expected_squared{}, error_squared{};
  float max_abs{};
  for (std::size_t index = 0; index < hidden; ++index) {
    combined[index] = bf16(left.output[index]) + bf16(right.output[index]);
    const auto target = bf16(expected[index]);
    const auto error = combined[index] - target;
    dot += static_cast<double>(combined[index]) * target;
    actual_squared += static_cast<double>(combined[index]) * combined[index];
    expected_squared += static_cast<double>(target) * target;
    error_squared += static_cast<double>(error) * error;
    max_abs = std::max(max_abs, std::abs(error));
  }
  std::ofstream output(argv[10], std::ios::binary | std::ios::trunc);
  output.write(reinterpret_cast<const char*>(combined.data()), sizeof(combined));
  if (!output) throw std::runtime_error("combined output write failed");
  std::cout << "{\"rank_ms\":[" << left.milliseconds << ',' << right.milliseconds
            << "],\"parallel_ceiling_ms\":" << std::max(left.milliseconds, right.milliseconds)
            << ",\"cosine\":" << dot / std::sqrt(actual_squared * expected_squared)
            << ",\"relative_l2\":" << std::sqrt(error_squared / expected_squared)
            << ",\"max_abs\":" << max_abs << "}\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
