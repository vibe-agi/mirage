#include <cuda_bf16.h>  // GLM5Next adapter experiment, not Runtime core.
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kHidden = 4096;
constexpr std::size_t kExperts = 288;
constexpr std::size_t kTopK = 8;
constexpr std::size_t kWeightBytes = 2'359'296;
constexpr std::size_t kBiasOffset = kWeightBytes;
constexpr std::size_t kStoredBytes = 2'363'392;
constexpr int kThreads = 256;
constexpr float kRoutedScalingFactor = 2.5F;

__global__ void glm_router(const __nv_bfloat16* weight, const float* bias,
                           const float* input, float* logits, float* scores,
                           float* adjusted_scores) {
  const auto expert = static_cast<std::size_t>(blockIdx.x);
  float sum = 0.0F;
  for (std::size_t index = threadIdx.x; index < kHidden;
       index += blockDim.x) {
    sum += input[index] *
           __bfloat162float(weight[expert * kHidden + index]);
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
    const auto logit = partial[0];
    const auto score = 1.0F / (1.0F + expf(-logit));
    logits[expert] = logit;
    scores[expert] = score;
    adjusted_scores[expert] = score + bias[expert];
  }
}

void cuda_check(const cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

ssize_t positional_read(const int fd, void* destination, const std::size_t length,
                        const off_t offset) {
  std::size_t consumed = 0;
  while (consumed < length) {
    const auto result = ::pread(fd, static_cast<std::uint8_t*>(destination) + consumed,
                                length - consumed, offset + consumed);
    if (result < 0 && errno == EINTR) {
      continue;
    }
    if (result <= 0) {
      return result;
    }
    consumed += static_cast<std::size_t>(result);
  }
  return static_cast<ssize_t>(consumed);
}

float bf16_to_float(const std::uint16_t raw) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(raw) << 16U);
}

struct RouterResult {
  std::vector<float> logits;
  std::vector<float> scores;
  std::vector<float> adjusted;
};

RouterResult cpu_router(const std::uint8_t* image,
                        const std::vector<float>& input) {
  const auto* weight = reinterpret_cast<const std::uint16_t*>(image);
  const auto* bias = reinterpret_cast<const float*>(image + kBiasOffset);
  RouterResult result{std::vector<float>(kExperts), std::vector<float>(kExperts),
                      std::vector<float>(kExperts)};
  for (std::size_t expert = 0; expert < kExperts; ++expert) {
    float sum = 0.0F;
    for (std::size_t index = 0; index < kHidden; ++index) {
      sum += input[index] * bf16_to_float(weight[expert * kHidden + index]);
    }
    const auto score = 1.0F / (1.0F + std::exp(-sum));
    result.logits[expert] = sum;
    result.scores[expert] = score;
    result.adjusted[expert] = score + bias[expert];
  }
  return result;
}

struct TopKResult {
  std::vector<std::size_t> ids;
  std::vector<float> weights;
};

TopKResult topk(const std::vector<float>& scores,
                const std::vector<float>& adjusted) {
  std::vector<std::size_t> ids(kExperts);
  std::iota(ids.begin(), ids.end(), 0);
  std::partial_sort(
      ids.begin(), ids.begin() + kTopK, ids.end(),
      [&](const std::size_t left, const std::size_t right) {
        if (adjusted[left] == adjusted[right]) {
          return left < right;
        }
        return adjusted[left] > adjusted[right];
      });
  ids.resize(kTopK);
  auto denominator = 0.0F;
  for (const auto id : ids) {
    denominator += scores[id];
  }
  std::vector<float> weights;
  weights.reserve(kTopK);
  for (const auto id : ids) {
    weights.push_back(scores[id] / denominator * kRoutedScalingFactor);
  }
  return TopKResult{std::move(ids), std::move(weights)};
}

double maximum_error(const std::vector<float>& left,
                     const std::vector<float>& right) {
  double result = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    result = std::max(
        result,
        std::abs(static_cast<double>(left[index]) - right[index]));
  }
  return result;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const auto middle = values.size() / 2;
  return values.size() % 2 == 0
             ? (values[middle - 1] + values[middle]) / 2.0
             : values[middle];
}

void print_array(const std::vector<std::size_t>& values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    std::cout << (index == 0 ? "" : ", ") << values[index];
  }
  std::cout << ']';
}

void print_array(const std::vector<float>& values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    std::cout << (index == 0 ? "" : ", ") << values[index];
  }
  std::cout << ']';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mirage_glm_router_probe ROUTER_IMAGE\n";
    return EXIT_FAILURE;
  }

  int fd = -1;
  void* image = nullptr;
  bool registered = false;
  float* device_input = nullptr;
  float* device_logits = nullptr;
  float* device_scores = nullptr;
  float* device_adjusted = nullptr;
  try {
    const std::string path = argv[1];
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      throw std::runtime_error("Router image open failed: " +
                               std::string(std::strerror(errno)));
    }
    struct stat status {};
    if (::fstat(fd, &status) != 0 || status.st_size != kStoredBytes) {
      throw std::runtime_error("Router image size does not match ABI");
    }
    if (::posix_memalign(&image, 4096, kStoredBytes) != 0 ||
        positional_read(fd, image, kStoredBytes, 0) !=
            static_cast<ssize_t>(kStoredBytes)) {
      throw std::runtime_error("Router image read failed");
    }

    cuda_check(cudaSetDevice(0), "cudaSetDevice");
    cuda_check(cudaFree(nullptr), "CUDA context initialization");
    cuda_check(cudaHostRegister(image, kStoredBytes, cudaHostRegisterMapped),
               "cudaHostRegister Router");
    registered = true;
    void* device_image = nullptr;
    cuda_check(cudaHostGetDevicePointer(&device_image, image, 0),
               "cudaHostGetDevicePointer Router");
    cuda_check(cudaMalloc(&device_input, kHidden * sizeof(float)),
               "cudaMalloc Router input");
    cuda_check(cudaMalloc(&device_logits, kExperts * sizeof(float)),
               "cudaMalloc Router logits");
    cuda_check(cudaMalloc(&device_scores, kExperts * sizeof(float)),
               "cudaMalloc Router scores");
    cuda_check(cudaMalloc(&device_adjusted, kExperts * sizeof(float)),
               "cudaMalloc Router adjusted scores");

    std::vector<float> input(kHidden);
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] = std::sin(static_cast<float>(index) * 0.013F) * 0.25F;
    }
    const auto cpu = cpu_router(static_cast<const std::uint8_t*>(image), input);
    cuda_check(cudaMemcpy(device_input, input.data(), kHidden * sizeof(float),
                          cudaMemcpyHostToDevice),
               "copy Router input");

    std::vector<double> kernel_ms;
    constexpr int iterations = 7;
    for (int iteration = 0; iteration < iterations; ++iteration) {
      const auto start = std::chrono::steady_clock::now();
      glm_router<<<kExperts, kThreads>>>(
          static_cast<const __nv_bfloat16*>(device_image),
          reinterpret_cast<const float*>(
              static_cast<const std::uint8_t*>(device_image) + kBiasOffset),
          device_input, device_logits, device_scores, device_adjusted);
      cuda_check(cudaGetLastError(), "glm_router launch");
      cuda_check(cudaDeviceSynchronize(), "glm_router synchronize");
      const auto stop = std::chrono::steady_clock::now();
      kernel_ms.push_back(
          std::chrono::duration<double, std::milli>(stop - start).count());
    }

    RouterResult gpu{std::vector<float>(kExperts), std::vector<float>(kExperts),
                     std::vector<float>(kExperts)};
    cuda_check(cudaMemcpy(gpu.logits.data(), device_logits,
                          kExperts * sizeof(float), cudaMemcpyDeviceToHost),
               "copy Router logits");
    cuda_check(cudaMemcpy(gpu.scores.data(), device_scores,
                          kExperts * sizeof(float), cudaMemcpyDeviceToHost),
               "copy Router scores");
    cuda_check(cudaMemcpy(gpu.adjusted.data(), device_adjusted,
                          kExperts * sizeof(float), cudaMemcpyDeviceToHost),
               "copy Router adjusted scores");
    const auto cpu_topk = topk(cpu.scores, cpu.adjusted);
    const auto gpu_topk = topk(gpu.scores, gpu.adjusted);
    const auto ids_equal = cpu_topk.ids == gpu_topk.ids;

    std::cout << "{\n"
              << "  \"schema_version\": 1,\n"
              << "  \"kernel_abi\": "
                 "\"glm-sigmoid-topk-router-bf16-fp32acc-v1\",\n"
              << "  \"storage_dtype\": \"BF16\",\n"
              << "  \"compute_dtype\": \"F32\",\n"
              << "  \"accumulation_dtype\": \"F32\",\n"
              << "  \"kernel_ms_median\": " << median(kernel_ms) << ",\n"
              << "  \"max_logit_error\": "
              << maximum_error(cpu.logits, gpu.logits) << ",\n"
              << "  \"max_score_error\": "
              << maximum_error(cpu.scores, gpu.scores) << ",\n"
              << "  \"topk_ids_equal\": " << (ids_equal ? "true" : "false")
              << ",\n  \"topk_ids\": ";
    print_array(gpu_topk.ids);
    std::cout << ",\n  \"topk_weights\": ";
    print_array(gpu_topk.weights);
    std::cout << "\n}\n";

    cuda_check(cudaFree(device_adjusted), "cudaFree adjusted scores");
    device_adjusted = nullptr;
    cuda_check(cudaFree(device_scores), "cudaFree scores");
    device_scores = nullptr;
    cuda_check(cudaFree(device_logits), "cudaFree logits");
    device_logits = nullptr;
    cuda_check(cudaFree(device_input), "cudaFree Router input");
    device_input = nullptr;
    cuda_check(cudaHostUnregister(image), "cudaHostUnregister Router");
    registered = false;
    std::free(image);
    image = nullptr;
    ::close(fd);
    fd = -1;
    return ids_equal ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::exception& error) {
    std::cerr << "mirage_glm_router_probe: " << error.what() << '\n';
    if (device_adjusted != nullptr) {
      cudaFree(device_adjusted);
    }
    if (device_scores != nullptr) {
      cudaFree(device_scores);
    }
    if (device_logits != nullptr) {
      cudaFree(device_logits);
    }
    if (device_input != nullptr) {
      cudaFree(device_input);
    }
    if (registered) {
      cudaHostUnregister(image);
    }
    std::free(image);
    if (fd >= 0) {
      ::close(fd);
    }
    return EXIT_FAILURE;
  }
}
