#include "mirage/arena.hpp"  // Generic Runtime; this probe is adapter-specific.

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr std::size_t kHidden = 4096;
constexpr std::size_t kIntermediate = 2048;
constexpr std::size_t kBlock = 128;
constexpr std::size_t kW13Offset = 0;
constexpr std::size_t kW2Offset = 16'777'216;
constexpr std::size_t kW13ScaleOffset = 25'165'824;
constexpr std::size_t kW2ScaleOffset = 25'169'920;
constexpr std::size_t kUsefulBytes = 25'171'968;
constexpr std::size_t kStoredBytes = 25'174'016;
constexpr int kThreads = 256;

struct DevicePageEntry {
  std::uintptr_t address;
  std::uint64_t generation;
  std::uint32_t ready;
};

__global__ void gate_up_swiglu(const DevicePageEntry* pages,
                               const std::uint64_t generation,
                               const float* input, float* activated) {
  if (pages[0].ready == 0 || pages[0].generation != generation) {
    return;
  }
  const auto* base = reinterpret_cast<const std::uint8_t*>(pages[0].address);
  const auto* w13 = reinterpret_cast<const __nv_fp8_e4m3*>(base + kW13Offset);
  const auto* scales = reinterpret_cast<const float*>(base + kW13ScaleOffset);
  const auto output = static_cast<std::size_t>(blockIdx.x);
  const auto gate_row = output;
  const auto up_row = output + kIntermediate;
  float gate = 0.0F;
  float up = 0.0F;
  for (std::size_t input_index = threadIdx.x; input_index < kHidden;
       input_index += blockDim.x) {
    const auto scale_column = input_index / kBlock;
    const auto gate_scale = scales[(gate_row / kBlock) * 32 + scale_column];
    const auto up_scale = scales[(up_row / kBlock) * 32 + scale_column];
    gate += input[input_index] *
            static_cast<float>(w13[gate_row * kHidden + input_index]) *
            gate_scale;
    up += input[input_index] *
          static_cast<float>(w13[up_row * kHidden + input_index]) * up_scale;
  }

  __shared__ float gate_partial[kThreads];
  __shared__ float up_partial[kThreads];
  gate_partial[threadIdx.x] = gate;
  up_partial[threadIdx.x] = up;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      gate_partial[threadIdx.x] += gate_partial[threadIdx.x + stride];
      up_partial[threadIdx.x] += up_partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const auto gate_value = gate_partial[0];
    activated[output] =
        (gate_value / (1.0F + expf(-gate_value))) * up_partial[0];
  }
}

__global__ void down_projection(const DevicePageEntry* pages,
                                const std::uint64_t generation,
                                const float* activated, float* output) {
  if (pages[0].ready == 0 || pages[0].generation != generation) {
    return;
  }
  const auto* base = reinterpret_cast<const std::uint8_t*>(pages[0].address);
  const auto* w2 = reinterpret_cast<const __nv_fp8_e4m3*>(base + kW2Offset);
  const auto* scales = reinterpret_cast<const float*>(base + kW2ScaleOffset);
  const auto output_index = static_cast<std::size_t>(blockIdx.x);
  float sum = 0.0F;
  for (std::size_t index = threadIdx.x; index < kIntermediate;
       index += blockDim.x) {
    const auto scale =
        scales[(output_index / kBlock) * 16 + index / kBlock];
    sum += activated[index] *
           static_cast<float>(w2[output_index * kIntermediate + index]) * scale;
  }
  __shared__ float partial[kThreads];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    output[output_index] = partial[0];
  }
}

void cuda_check(const cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

std::uint64_t parse_unsigned(const char* raw, const char* name) {
  char* end = nullptr;
  errno = 0;
  const auto value = std::strtoull(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0') {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return value;
}

ssize_t direct_read(const int fd, void* destination, const std::size_t length,
                    const off_t offset) {
  while (true) {
    const auto result = ::pread(fd, destination, length, offset);
    if (result < 0 && errno == EINTR) {
      continue;
    }
    return result;
  }
}

float decode_e4m3(const std::uint8_t raw) {
  const auto sign = (raw & 0x80U) != 0 ? -1.0F : 1.0F;
  const auto exponent = (raw >> 3U) & 0x0FU;
  const auto mantissa = raw & 0x07U;
  if (exponent == 0) {
    return sign * std::ldexp(static_cast<float>(mantissa), -9);
  }
  if (exponent == 15 && mantissa == 7) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  return sign * std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F,
                           static_cast<int>(exponent) - 7);
}

std::vector<float> cpu_reference(const std::uint8_t* base,
                                 const std::vector<float>& input) {
  const auto* w13 = base + kW13Offset;
  const auto* w2 = base + kW2Offset;
  const auto* w13_scale =
      reinterpret_cast<const float*>(base + kW13ScaleOffset);
  const auto* w2_scale =
      reinterpret_cast<const float*>(base + kW2ScaleOffset);
  std::vector<float> activated(kIntermediate);
  for (std::size_t output = 0; output < kIntermediate; ++output) {
    float gate = 0.0F;
    float up = 0.0F;
    const auto up_row = output + kIntermediate;
    for (std::size_t index = 0; index < kHidden; ++index) {
      const auto scale_column = index / kBlock;
      gate += input[index] * decode_e4m3(w13[output * kHidden + index]) *
              w13_scale[(output / kBlock) * 32 + scale_column];
      up += input[index] * decode_e4m3(w13[up_row * kHidden + index]) *
            w13_scale[(up_row / kBlock) * 32 + scale_column];
    }
    activated[output] = (gate / (1.0F + std::exp(-gate))) * up;
  }

  std::vector<float> result(kHidden);
  for (std::size_t output = 0; output < kHidden; ++output) {
    float sum = 0.0F;
    for (std::size_t index = 0; index < kIntermediate; ++index) {
      sum += activated[index] * decode_e4m3(w2[output * kIntermediate + index]) *
             w2_scale[(output / kBlock) * 16 + index / kBlock];
    }
    result[output] = sum;
  }
  return result;
}

struct ErrorMetrics {
  double max_absolute;
  double max_relative;
  double rmse;
  double expected_rms;
  double normalized_rmse;
  double cosine;
  std::size_t non_finite;
};

ErrorMetrics compare(const std::vector<float>& expected,
                     const std::vector<float>& observed) {
  double max_absolute = 0.0;
  double max_relative = 0.0;
  double squared_error = 0.0;
  double dot = 0.0;
  double expected_norm = 0.0;
  double observed_norm = 0.0;
  std::size_t non_finite = 0;
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (!std::isfinite(expected[index]) || !std::isfinite(observed[index])) {
      ++non_finite;
      continue;
    }
    const auto difference =
        std::abs(static_cast<double>(expected[index]) - observed[index]);
    max_absolute = std::max(max_absolute, difference);
    max_relative = std::max(
        max_relative,
        difference / std::max(std::abs(static_cast<double>(expected[index])), 1e-6));
    squared_error += difference * difference;
    dot += static_cast<double>(expected[index]) * observed[index];
    expected_norm += static_cast<double>(expected[index]) * expected[index];
    observed_norm += static_cast<double>(observed[index]) * observed[index];
  }
  const auto rmse =
      std::sqrt(squared_error / static_cast<double>(expected.size()));
  const auto expected_rms =
      std::sqrt(expected_norm / static_cast<double>(expected.size()));
  return ErrorMetrics{max_absolute,
                      max_relative,
                      rmse,
                      expected_rms,
                      rmse / std::max(expected_rms, 1e-12),
                      dot / std::sqrt(expected_norm * observed_norm),
                      non_finite};
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const auto middle = values.size() / 2;
  return values.size() % 2 == 0
             ? (values[middle - 1] + values[middle]) / 2.0
             : values[middle];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: mirage_glm_fp8_expert_probe FILE BLOCK_OFFSET\n";
    return EXIT_FAILURE;
  }

  int fd = -1;
  void* arena = nullptr;
  bool registered = false;
  DevicePageEntry* page_table = nullptr;
  float* device_input = nullptr;
  float* device_activated = nullptr;
  float* device_output = nullptr;
  try {
    const std::string path = argv[1];
    const auto offset = parse_unsigned(argv[2], "block offset");
    if (offset % 4096 != 0) {
      throw std::invalid_argument("block offset must be 4 KiB aligned");
    }
    fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
      throw std::runtime_error("O_DIRECT open failed: " +
                               std::string(std::strerror(errno)));
    }
    struct stat status {};
    if (::fstat(fd, &status) != 0 ||
        offset + kStoredBytes > static_cast<std::uint64_t>(status.st_size)) {
      throw std::runtime_error("Expert Block is outside the package");
    }
    if (::posix_memalign(&arena, 4096, kStoredBytes) != 0) {
      throw std::runtime_error("Arena slot allocation failed");
    }

    cuda_check(cudaSetDevice(0), "cudaSetDevice");
    cuda_check(cudaFree(nullptr), "CUDA context initialization");
    cudaDeviceProp device_properties{};
    cuda_check(cudaGetDeviceProperties(&device_properties, 0),
               "cudaGetDeviceProperties");
    cuda_check(cudaHostRegister(arena, kStoredBytes, cudaHostRegisterMapped),
               "cudaHostRegister Arena");
    registered = true;
    void* device_arena = nullptr;
    cuda_check(cudaHostGetDevicePointer(&device_arena, arena, 0),
               "cudaHostGetDevicePointer Arena");
    cuda_check(cudaMallocManaged(&page_table, sizeof(DevicePageEntry)),
               "cudaMallocManaged Page Table");
    cuda_check(cudaMalloc(&device_input, kHidden * sizeof(float)),
               "cudaMalloc input");
    cuda_check(cudaMalloc(&device_activated, kIntermediate * sizeof(float)),
               "cudaMalloc activation");
    cuda_check(cudaMalloc(&device_output, kHidden * sizeof(float)),
               "cudaMalloc output");

    mirage::ExpertArena metadata(1, 1, kStoredBytes);
    const auto fault = metadata.begin_fault(0, mirage::SlotRegion::cache, {}).value();
    const auto read_start = std::chrono::steady_clock::now();
    const auto returned = direct_read(fd, arena, kStoredBytes, offset);
    const auto read_stop = std::chrono::steady_clock::now();
    if (returned != static_cast<ssize_t>(kStoredBytes)) {
      static_cast<void>(metadata.fail_fault(fault));
      throw std::runtime_error("O_DIRECT returned a short Expert Block");
    }
    page_table[0] = DevicePageEntry{
        reinterpret_cast<std::uintptr_t>(device_arena), fault.generation, 1};
    metadata.complete_fault(fault, false, false);
    const auto lease = metadata.pin(0, true, true);

    std::vector<float> input(kHidden);
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] = std::sin(static_cast<float>(index) * 0.013F) * 0.25F;
    }
    const auto reference_start = std::chrono::steady_clock::now();
    const auto expected =
        cpu_reference(static_cast<const std::uint8_t*>(arena), input);
    const auto reference_stop = std::chrono::steady_clock::now();
    cuda_check(cudaMemcpy(device_input, input.data(), kHidden * sizeof(float),
                          cudaMemcpyHostToDevice),
               "copy input");

    std::vector<double> kernel_ms;
    std::vector<float> observed(kHidden);
    constexpr int iterations = 7;
    for (int iteration = 0; iteration < iterations; ++iteration) {
      const auto kernel_start = std::chrono::steady_clock::now();
      gate_up_swiglu<<<kIntermediate, kThreads>>>(
          page_table, fault.generation, device_input, device_activated);
      cuda_check(cudaGetLastError(), "gate_up_swiglu launch");
      down_projection<<<kHidden, kThreads>>>(page_table, fault.generation,
                                            device_activated, device_output);
      cuda_check(cudaGetLastError(), "down_projection launch");
      cuda_check(cudaDeviceSynchronize(), "Expert kernel synchronize");
      const auto kernel_stop = std::chrono::steady_clock::now();
      kernel_ms.push_back(
          std::chrono::duration<double, std::milli>(kernel_stop - kernel_start)
              .count());
    }
    cuda_check(cudaMemcpy(observed.data(), device_output,
                          kHidden * sizeof(float), cudaMemcpyDeviceToHost),
               "copy output");
    const auto metrics = compare(expected, observed);
    static_cast<void>(metadata.unpin(lease));
    const auto state = metadata.snapshot();

    std::cout
        << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"kernel_abi\": "
           "\"glm5-next-fp8-block128-swiglu-w8a32-pilot-v1\",\n"
        << "  \"cuda_device\": \"" << device_properties.name << "\",\n"
        << "  \"compute_capability\": \"" << device_properties.major << '.'
        << device_properties.minor << "\",\n"
        << "  \"block_offset\": " << offset << ",\n"
        << "  \"stored_bytes\": " << kStoredBytes << ",\n"
        << "  \"useful_bytes\": " << kUsefulBytes << ",\n"
        << "  \"weight_copy_h2d_calls\": 0,\n"
        << "  \"arena_address_alignment\": "
        << reinterpret_cast<std::uintptr_t>(arena) % 4096 << ",\n"
        << "  \"page_table_ready\": " << state.ready << ",\n"
        << "  \"direct_read_ms\": "
        << std::chrono::duration<double, std::milli>(read_stop - read_start).count()
        << ",\n"
        << "  \"kernel_ms_median\": " << median(kernel_ms) << ",\n"
        << "  \"cpu_reference_ms\": "
        << std::chrono::duration<double, std::milli>(reference_stop - reference_start)
               .count()
        << ",\n"
        << "  \"max_absolute_error\": " << metrics.max_absolute << ",\n"
        << "  \"max_relative_error\": " << metrics.max_relative << ",\n"
        << "  \"rmse\": " << metrics.rmse << ",\n"
        << "  \"expected_rms\": " << metrics.expected_rms << ",\n"
        << "  \"normalized_rmse\": " << metrics.normalized_rmse << ",\n"
        << "  \"cosine_similarity\": " << metrics.cosine << ",\n"
        << "  \"non_finite_values\": " << metrics.non_finite << "\n"
        << "}\n";

    cuda_check(cudaFree(device_output), "cudaFree output");
    device_output = nullptr;
    cuda_check(cudaFree(device_activated), "cudaFree activation");
    device_activated = nullptr;
    cuda_check(cudaFree(device_input), "cudaFree input");
    device_input = nullptr;
    cuda_check(cudaFree(page_table), "cudaFree Page Table");
    page_table = nullptr;
    cuda_check(cudaHostUnregister(arena), "cudaHostUnregister Arena");
    registered = false;
    std::free(arena);
    arena = nullptr;
    ::close(fd);
    fd = -1;
    return metrics.non_finite == 0 && metrics.cosine > 0.99999 &&
                   metrics.normalized_rmse < 1e-4
               ? EXIT_SUCCESS
               : EXIT_FAILURE;
  } catch (const std::exception& error) {
    std::cerr << "mirage_glm_fp8_expert_probe: " << error.what() << '\n';
    if (device_output != nullptr) {
      cudaFree(device_output);
    }
    if (device_activated != nullptr) {
      cudaFree(device_activated);
    }
    if (device_input != nullptr) {
      cudaFree(device_input);
    }
    if (page_table != nullptr) {
      cudaFree(page_table);
    }
    if (registered) {
      cudaHostUnregister(arena);
    }
    std::free(arena);
    if (fd >= 0) {
      ::close(fd);
    }
    return EXIT_FAILURE;
  }
}
