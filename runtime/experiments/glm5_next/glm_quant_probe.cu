#include "glm_pilot_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void cuda_check(const cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

template <typename Value>
void write_binary(const std::filesystem::path& path,
                  const std::vector<Value>& values) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(Value)));
  if (!stream) {
    throw std::runtime_error("cannot write quantization probe output");
  }
}

}  // namespace

int main(int argc, char** argv) {
  using namespace mirage::experiments::glm5_next;
  if (argc != 2) {
    std::cerr << "usage: mirage_experiment_glm5_quant OUTPUT_DIR\n";
    return EXIT_FAILURE;
  }
  float* device_input = nullptr;
  void* device_quantized = nullptr;
  float* device_scales = nullptr;
  try {
    const std::filesystem::path output = argv[1];
    std::filesystem::create_directories(output);
    std::vector<float> input(hidden);
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] = std::sin(static_cast<float>(index) * 0.013F) * 0.25F;
    }
    std::vector<std::uint8_t> quantized(hidden);
    std::vector<float> scales(hidden / quant_block);
    cuda_check(cudaMalloc(&device_input, input.size() * sizeof(float)),
               "cudaMalloc input");
    cuda_check(cudaMalloc(&device_quantized, quantized.size()),
               "cudaMalloc quantized");
    cuda_check(cudaMalloc(&device_scales, scales.size() * sizeof(float)),
               "cudaMalloc scales");
    cuda_check(cudaMemcpy(device_input, input.data(), input.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "copy input");
    launch_dynamic_quantize_128(device_input, input.size(), device_quantized,
                                device_scales);
    cuda_check(cudaGetLastError(), "dynamic quantization launch");
    cuda_check(cudaDeviceSynchronize(), "dynamic quantization synchronize");
    cuda_check(cudaMemcpy(quantized.data(), device_quantized, quantized.size(),
                          cudaMemcpyDeviceToHost),
               "copy quantized");
    cuda_check(cudaMemcpy(scales.data(), device_scales,
                          scales.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "copy scales");
    write_binary(output / "input.f32", input);
    write_binary(output / "quantized.fp8", quantized);
    write_binary(output / "scales.f32", scales);
    std::cout << "elements=" << input.size() << " groups=" << scales.size()
              << " output=" << output << '\n';
    cudaFree(device_scales);
    cudaFree(device_quantized);
    cudaFree(device_input);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_experiment_glm5_quant: " << error.what() << '\n';
    if (device_scales != nullptr) cudaFree(device_scales);
    if (device_quantized != nullptr) cudaFree(device_quantized);
    if (device_input != nullptr) cudaFree(device_input);
    return EXIT_FAILURE;
  }
}
