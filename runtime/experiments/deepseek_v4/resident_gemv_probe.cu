// Bounded provider experiment, not a replacement for the frozen model Oracle.
// nvcc -O3 -arch=sm_121 resident_gemv_probe.cu -lcublas -o resident_gemv_probe
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr int columns = 4096;
void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void check(cublasStatus_t error) {
  if (error != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS status " + std::to_string(error));
}
struct Buffer {
  void* data{};
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
  ~Buffer() { if (cudaFree(data) != cudaSuccess) std::terminate(); }
};
struct Provider {
  cublasHandle_t blas{};
  cudaStream_t stream{};
  cudaEvent_t start{}, stop{};
  Buffer workspace{4 * 1024 * 1024};
  Provider() {
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cublasCreate(&blas));
    check(cublasSetStream(blas, stream));
    check(cublasSetWorkspace(blas, workspace.data, 4 * 1024 * 1024));
    check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
  }
  ~Provider() {
    if (cudaStreamSynchronize(stream) != cudaSuccess ||
        cublasDestroy(blas) != CUBLAS_STATUS_SUCCESS ||
        cudaEventDestroy(start) != cudaSuccess ||
        cudaEventDestroy(stop) != cudaSuccess ||
        cudaStreamDestroy(stream) != cudaSuccess) std::terminate();
  }
  template<class Launch> float measure(Launch launch) {
    for (int i = 0; i < 3; ++i) launch();
    check(cudaEventRecord(start, stream));
    for (int i = 0; i < 20; ++i) launch();
    check(cudaEventRecord(stop, stream));
    check(cudaEventSynchronize(stop));
    float milliseconds{};
    check(cudaEventElapsedTime(&milliseconds, start, stop));
    return milliseconds / 20;
  }
};
__global__ void initialize(__nv_bfloat16* narrow, float* wide,
                           std::size_t count, std::uint32_t seed) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  auto bits = static_cast<std::uint32_t>(index) + seed;
  bits ^= bits >> 16;
  bits *= 0x7feb352dU;
  bits ^= bits >> 15;
  const auto value = __float2bfloat16_rn(
      static_cast<float>(bits & 0xffffff) / 8388608.0F - 1.0F);
  narrow[index] = value;
  wide[index] = __bfloat162float(value);
}

void load_bf16(const char* path, std::uint64_t offset, std::size_t count,
               Buffer& narrow, Buffer& wide) {
  std::ifstream file(path, std::ios::binary);
  std::vector<__nv_bfloat16> values(count);
  if (!file || !file.seekg(offset) ||
      !file.read(reinterpret_cast<char*>(values.data()), count * 2))
    throw std::runtime_error("short BF16 probe operand");
  std::vector<float> expanded(count);
  for (std::size_t i = 0; i < count; ++i) {
    expanded[i] = __bfloat162float(values[i]);
    if (!std::isfinite(expanded[i])) throw std::runtime_error("non-finite probe input");
  }
  check(cudaMemcpy(narrow.data, values.data(), count * 2, cudaMemcpyHostToDevice));
  check(cudaMemcpy(wide.data, expanded.data(), count * 4, cudaMemcpyHostToDevice));
}

void run(int rows, const char* weight = nullptr, std::uint64_t offset = 0,
         const char* input = nullptr) {
  Provider provider;
  const auto count = static_cast<std::size_t>(rows) * columns;
  Buffer w16(count * 2), w32(count * 4), x16(columns * 2), x32(columns * 4);
  Buffer reference(rows * 4), candidate(rows * 4);
  if (weight) {
    load_bf16(weight, offset, count, w16, w32);
    load_bf16(input, 0, columns, x16, x32);
  } else {
    initialize<<<(count + 255) / 256, 256, 0, provider.stream>>>(
      static_cast<__nv_bfloat16*>(w16.data), static_cast<float*>(w32.data), count, 41);
    initialize<<<columns / 256, 256, 0, provider.stream>>>(
      static_cast<__nv_bfloat16*>(x16.data), static_cast<float*>(x32.data), columns, 701);
  }
  check(cudaGetLastError());
  constexpr float alpha = 1, beta = 0;
  const auto scalar = [&] {
    check(cublasSgemv(provider.blas, CUBLAS_OP_T, columns, rows, &alpha,
        static_cast<const float*>(w32.data), columns,
        static_cast<const float*>(x32.data), 1, &beta,
        static_cast<float*>(reference.data), 1));
  };
  const auto mixed = [&] {
    check(cublasGemmEx(provider.blas, CUBLAS_OP_T, CUBLAS_OP_N,
        rows, 1, columns, &alpha, w16.data, CUDA_R_16BF, columns,
        x16.data, CUDA_R_16BF, columns, &beta, candidate.data, CUDA_R_32F, rows,
        CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
  };
  const auto scalar_ms = provider.measure(scalar);
  const auto mixed_ms = provider.measure(mixed);
  std::vector<float> a(rows), b(rows);
  check(cudaMemcpy(a.data(), reference.data, rows * 4, cudaMemcpyDeviceToHost));
  check(cudaMemcpy(b.data(), candidate.data, rows * 4, cudaMemcpyDeviceToHost));
  double dot{}, aa{}, bb{}, max_abs{};
  std::size_t bit_equal{};
  for (int i = 0; i < rows; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
      throw std::runtime_error("non-finite provider output");
    dot += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
    max_abs = std::max(max_abs, std::abs(static_cast<double>(a[i]) - b[i]));
    bit_equal += a[i] == b[i];
  }
  std::cout << std::setprecision(12) << "{\"rows\":" << rows
            << ",\"columns\":" << columns << ",\"fp32_sgemv_ms\":" << scalar_ms
            << ",\"bf16_fp32_gemm_ms\":" << mixed_ms
            << ",\"equal_values\":" << bit_equal << ",\"max_abs\":" << max_abs
            << ",\"cosine\":" << dot / std::sqrt(aa * bb) << "}\n";
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 1) {
    for (const int rows : {256, 1024, 64640}) run(rows);
  } else if (argc == 4) {
    std::size_t consumed{};
    const auto offset = std::stoull(argv[2], &consumed);
    if (argv[2][0] == '-' || argv[2][consumed] || offset % 2 ||
        offset > INT64_MAX - 129280ULL * columns * 2)
      throw std::runtime_error("invalid BF16 pack offset");
    for (int rank = 0; rank < 2; ++rank)
      run(64640, argv[1], offset + rank * 64640ULL * columns * 2, argv[3]);
  } else {
    throw std::runtime_error("usage: resident_gemv_probe [BF16_PACK OFFSET INPUT_BF16]");
  }
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
