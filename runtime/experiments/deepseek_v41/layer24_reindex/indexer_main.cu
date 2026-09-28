#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool value, const std::string& reason) {
  if (!value) throw std::runtime_error(reason);
}

std::vector<std::byte> read_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(stream), "cannot open " + path.string());
  const auto end = stream.tellg();
  require(end >= 0, "cannot size " + path.string());
  std::vector<std::byte> result(static_cast<std::size_t>(end));
  stream.seekg(0);
  require(result.empty() || static_cast<bool>(stream.read(
              reinterpret_cast<char*>(result.data()), end)),
          "short read from " + path.string());
  return result;
}

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void check(CUresult status, const char* operation) {
  if (status != CUDA_SUCCESS) {
    const char* reason = nullptr;
    cuGetErrorString(status, &reason);
    throw std::runtime_error(std::string(operation) + ": " +
                             (reason == nullptr ? "unknown" : reason));
  }
}

void check(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cublas status " +
                             std::to_string(static_cast<int>(status)));
  }
}

struct Buffer final {
  void* value{};
  std::size_t bytes{};

  explicit Buffer(std::size_t size) : bytes(size) {
    check(cudaMalloc(&value, size), "cudaMalloc");
  }
  explicit Buffer(const std::vector<std::byte>& source) : Buffer(source.size()) {
    check(cudaMemcpy(value, source.data(), source.size(), cudaMemcpyHostToDevice),
          "cudaMemcpy H2D");
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() noexcept {
    if (value != nullptr && cudaFree(value) != cudaSuccess) std::terminate();
  }
};

void compare(const Buffer& observed, const std::vector<std::byte>& expected,
             const char* label) {
  require(observed.bytes == expected.size(), std::string(label) + " size differs");
  std::vector<std::byte> actual(observed.bytes);
  check(cudaMemcpy(actual.data(), observed.value, actual.size(), cudaMemcpyDeviceToHost),
        "cudaMemcpy D2H");
  if (actual != expected) {
    const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
    throw std::runtime_error(std::string(label) + " differs at byte " +
                             std::to_string(mismatch.first - actual.begin()));
  }
}

__global__ void scale_weights(__nv_bfloat16* values) {
  const int index = static_cast<int>(threadIdx.x);
  if (index < 16) {
    values[index] = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(values[index]), 1.0F / 64.0F));
  }
}

__global__ void reduce_scores(const __nv_bfloat16* logits0,
                              const __nv_bfloat16* logits1,
                              const __nv_bfloat16* weights0,
                              const __nv_bfloat16* weights1,
                              __nv_bfloat16* local0,
                              __nv_bfloat16* local1,
                              __nv_bfloat16* combined) {
  const int position = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (position >= 513) return;
  float sums[2]{};
#pragma unroll
  for (int head = 0; head < 16; ++head) {
    const __nv_bfloat16 left = logits0[head * 513 + position];
    const __nv_bfloat16 right = logits1[head * 513 + position];
    const float left_relu = fmaxf(__bfloat162float(left), 0.0F);
    const float right_relu = fmaxf(__bfloat162float(right), 0.0F);
    const __nv_bfloat16 left_product = __float2bfloat16_rn(
        __fmul_rn(left_relu, __bfloat162float(weights0[head])));
    const __nv_bfloat16 right_product = __float2bfloat16_rn(
        __fmul_rn(right_relu, __bfloat162float(weights1[head])));
    sums[0] = __fadd_rn(sums[0], __bfloat162float(left_product));
    sums[1] = __fadd_rn(sums[1], __bfloat162float(right_product));
  }
  local0[position] = __float2bfloat16_rn(sums[0]);
  local1[position] = __float2bfloat16_rn(sums[1]);
  combined[position] = __float2bfloat16_rn(__fadd_rn(
      __bfloat162float(local0[position]), __bfloat162float(local1[position])));
}

__global__ void topk_512_of_513(const __nv_bfloat16* scores, int* output) {
  // ponytail: bounded D3 gate only; replace with the production variable-width
  // selector when Reindex moves beyond the first 513-candidate acceptance case.
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int omitted = 0;
  float minimum = __bfloat162float(scores[0]);
  for (int index = 1; index < 513; ++index) {
    const float value = __bfloat162float(scores[index]);
    if (value <= minimum) {
      minimum = value;
      omitted = index;
    }
  }
  int destination = 0;
  for (int index = 0; index < 513; ++index) {
    if (index != omitted) output[destination++] = index + 128;
  }
}

}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3 || argc == 4,
          "usage: mirage_deepseek_v41_layer24_indexer INDEX_Q_CUBIN ORACLE_DIR [REINDEX_CUBIN]");
  const std::filesystem::path cubin_path(argv[1]);
  const std::filesystem::path oracle(argv[2]);
  check(cudaSetDevice(0), "cudaSetDevice");

  const auto cubin = read_file(cubin_path);
  CUmodule module{};
  CUfunction projection{};
  check(cuModuleLoadData(&module, cubin.data()), "cuModuleLoadData(index_q)");
  check(cuModuleGetFunction(&projection, module, "fp8_gemm_kernel__kernel"),
        "cuModuleGetFunction(index_q)");
  check(cuFuncSetAttribute(projection,
          CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 10240),
        "cuFuncSetAttribute(index_q)");

  const Buffer qr(read_file(oracle / "input_qr_fp8.bin"));
  const Buffer qr_scale(read_file(oracle / "input_qr_scale_e8m0.bin"));
  std::array<Buffer, 2> wq{
      Buffer(read_file(oracle / "wq_b_weight_rank0_fp8.bin")),
      Buffer(read_file(oracle / "wq_b_weight_rank1_fp8.bin"))};
  std::array<Buffer, 2> wq_scale{
      Buffer(read_file(oracle / "wq_b_scale_rank0_e8m0.bin")),
      Buffer(read_file(oracle / "wq_b_scale_rank1_e8m0.bin"))};
  std::array<Buffer, 2> projected{Buffer(2048 * 2), Buffer(2048 * 2)};
  int tokens = 1;
  for (std::size_t rank = 0; rank < 2; ++rank) {
    void* input = qr.value;
    void* weight = wq[rank].value;
    void* output = projected[rank].value;
    void* input_scale = qr_scale.value;
    void* weight_scale = wq_scale[rank].value;
    void* arguments[]{&input, &weight, &output, &input_scale, &weight_scale,
                      &tokens};
    check(cuLaunchKernel(projection, 16, 1, 1, 128, 1, 1, 10240, nullptr,
                         arguments, nullptr), "cuLaunchKernel(index_q)");
    compare(projected[rank], read_file(oracle /
            ("q_projected_rank" + std::to_string(rank) + "_bf16.bin")),
            "index query projection");
  }

  cublasHandle_t blas{};
  check(cublasCreate(&blas), "cublasCreate");
  check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
  check(cublasSetAtomicsMode(blas, CUBLAS_ATOMICS_NOT_ALLOWED),
        "cublasSetAtomicsMode");
  const float alpha = 1.0F, beta = 0.0F;
  const Buffer x(read_file(oracle / "input_x_bf16.bin"));
  const Buffer index_k(read_file(oracle / "input_index_k_bf16.bin"));
  std::array<Buffer, 2> q{
      Buffer(read_file(oracle / "q_rank0_bf16.bin")),
      Buffer(read_file(oracle / "q_rank1_bf16.bin"))};
  std::array<Buffer, 2> weights_proj{
      Buffer(read_file(oracle / "weights_proj_rank0_bf16.bin")),
      Buffer(read_file(oracle / "weights_proj_rank1_bf16.bin"))};
  std::array<Buffer, 2> weights{Buffer(16 * 2), Buffer(16 * 2)};
  std::array<Buffer, 2> logits{Buffer(16 * 513 * 2), Buffer(16 * 513 * 2)};
  for (std::size_t rank = 0; rank < 2; ++rank) {
    check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 1, 5120,
          &alpha, weights_proj[rank].value, CUDA_R_16BF, 5120,
          x.value, CUDA_R_16BF, 5120, &beta, weights[rank].value,
          CUDA_R_16BF, 16, CUBLAS_COMPUTE_32F_PEDANTIC,
          CUBLAS_GEMM_DEFAULT), "cublasGemmEx(index weights)");
    scale_weights<<<1, 32>>>(static_cast<__nv_bfloat16*>(weights[rank].value));
    check(cudaGetLastError(), "scale_weights");
    compare(weights[rank], read_file(oracle /
            ("weights_rank" + std::to_string(rank) + "_bf16.bin")),
            "index weights");

    check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 513, 16, 128,
          &alpha, index_k.value, CUDA_R_16BF, 128,
          q[rank].value, CUDA_R_16BF, 128, &beta, logits[rank].value,
          CUDA_R_16BF, 513, CUBLAS_COMPUTE_32F_PEDANTIC,
          CUBLAS_GEMM_DEFAULT), "cublasGemmEx(index logits)");
    const auto expected_logits = read_file(oracle /
        ("index_logits_rank" + std::to_string(rank) + "_bf16.bin"));
    compare(logits[rank], expected_logits, "index logits");
    for (const int chunk : {256, 512}) {
      Buffer chunked(16 * 513 * 2);
      check(cudaMemset(chunked.value, 0x5a, chunked.bytes), "poison chunked logits");
      for (int start = 0; start < 513; start += chunk) {
        const int width = std::min(chunk, 513 - start);
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, 16, 128,
              &alpha, static_cast<const std::byte*>(index_k.value) + start * 128 * 2,
              CUDA_R_16BF, 128, q[rank].value, CUDA_R_16BF, 128,
              &beta, static_cast<std::byte*>(chunked.value) + start * 2,
              CUDA_R_16BF, 513, CUBLAS_COMPUTE_32F_PEDANTIC,
              CUBLAS_GEMM_DEFAULT), "cublasGemmEx(chunked index logits)");
      }
      compare(chunked, expected_logits,
              ("chunked index logits split " + std::to_string(chunk)).c_str());
    }
  }

  std::array<Buffer, 2> local{Buffer(513 * 2), Buffer(513 * 2)};
  Buffer combined(513 * 2);
  reduce_scores<<<3, 256>>>(
      static_cast<const __nv_bfloat16*>(logits[0].value),
      static_cast<const __nv_bfloat16*>(logits[1].value),
      static_cast<const __nv_bfloat16*>(weights[0].value),
      static_cast<const __nv_bfloat16*>(weights[1].value),
      static_cast<__nv_bfloat16*>(local[0].value),
      static_cast<__nv_bfloat16*>(local[1].value),
      static_cast<__nv_bfloat16*>(combined.value));
  check(cudaGetLastError(), "reduce_scores");
  for (std::size_t rank = 0; rank < 2; ++rank) {
    compare(local[rank], read_file(oracle /
            ("index_score_rank" + std::to_string(rank) + "_bf16.bin")),
            "local index score");
  }
  compare(combined, read_file(oracle / "index_score_global_bf16.bin"),
          "global index score");
  if (argc == 4) {
    const auto reindex_cubin = read_file(argv[3]);
    CUmodule reindex_module{};
    CUfunction reducer{};
    check(cuModuleLoadData(&reindex_module, reindex_cubin.data()),
          "cuModuleLoadData(reindex)");
    check(cuModuleGetFunction(&reducer, reindex_module,
                              "deepseek_v41_reduce_index_scores"),
          "cuModuleGetFunction(reduce_index_scores)");
    Buffer reduced(513 * 2);
    for (int start = 0; start < 513; start += 512) {
      int width = std::min(512, 513 - start);
      int stride = 513;
      CUdeviceptr left = reinterpret_cast<CUdeviceptr>(logits[0].value) +
                         static_cast<CUdeviceptr>(start) * 2;
      CUdeviceptr right = reinterpret_cast<CUdeviceptr>(logits[1].value) +
                          static_cast<CUdeviceptr>(start) * 2;
      CUdeviceptr w0 = reinterpret_cast<CUdeviceptr>(weights[0].value);
      CUdeviceptr w1 = reinterpret_cast<CUdeviceptr>(weights[1].value);
      CUdeviceptr output = reinterpret_cast<CUdeviceptr>(reduced.value) +
                           static_cast<CUdeviceptr>(start) * 2;
      std::array<void*, 7> arguments{&left, &right, &w0, &w1,
                                     &output, &width, &stride};
      check(cuLaunchKernel(reducer, (width + 255) / 256, 1, 1, 256, 1, 1,
                           0, nullptr, arguments.data(), nullptr),
            "cuLaunchKernel(chunked index score)");
    }
    compare(reduced, read_file(oracle / "index_score_global_bf16.bin"),
            "embedded chunked index score");
    check(cuModuleUnload(reindex_module), "cuModuleUnload(reindex)");
    std::cout << "embedded 512+1 index score bit-exact\n";
  }

  Buffer topk(512 * sizeof(int));
  topk_512_of_513<<<1, 1>>>(
      static_cast<const __nv_bfloat16*>(combined.value),
      static_cast<int*>(topk.value));
  check(cudaGetLastError(), "topk_512_of_513");
  compare(topk, read_file(oracle / "index_topk_i32.bin"), "index Top-512");

  // Reuse real Oracle K/Q operands while crossing the provider's large-M path.
  // This is a bounded GEMM equivalence probe, not an online Indexer.
  for (const int rows : {20'000, 1'048'576}) {
    Buffer wide(static_cast<std::size_t>(rows) * 128 * 2);
    for (int start = 0; start < rows; start += 513) {
      const int count = std::min(513, rows - start);
      check(cudaMemcpyAsync(static_cast<std::byte*>(wide.value) +
                                static_cast<std::size_t>(start) * 128 * 2,
                            index_k.value, static_cast<std::size_t>(count) * 128 * 2,
                            cudaMemcpyDeviceToDevice), "repeat Oracle index K");
    }
    for (std::size_t rank = 0; rank < 2; ++rank) {
      Buffer full(static_cast<std::size_t>(rows) * 16 * 2);
      check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 16, 128,
            &alpha, wide.value, CUDA_R_16BF, 128,
            q[rank].value, CUDA_R_16BF, 128, &beta, full.value,
            CUDA_R_16BF, rows, CUBLAS_COMPUTE_32F_PEDANTIC,
            CUBLAS_GEMM_DEFAULT), "cublasGemmEx(wide index logits)");
      std::vector<std::byte> expected_wide(full.bytes);
      check(cudaMemcpy(expected_wide.data(), full.value, full.bytes,
                       cudaMemcpyDeviceToHost), "download wide index logits");
      for (const int chunk : {512, 4096}) {
        Buffer chunked(full.bytes);
        check(cudaMemset(chunked.value, 0x5a, chunked.bytes),
              "poison wide chunked logits");
        for (int start = 0; start < rows; start += chunk) {
          const int width = std::min(chunk, rows - start);
          check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, 16, 128,
                &alpha, static_cast<const std::byte*>(wide.value) +
                            static_cast<std::size_t>(start) * 128 * 2,
                CUDA_R_16BF, 128, q[rank].value, CUDA_R_16BF, 128,
                &beta, static_cast<std::byte*>(chunked.value) +
                           static_cast<std::size_t>(start) * 2,
                CUDA_R_16BF, rows, CUBLAS_COMPUTE_32F_PEDANTIC,
                CUBLAS_GEMM_DEFAULT), "cublasGemmEx(wide chunked logits)");
        }
        compare(chunked, expected_wide, "wide chunked index logits");
        std::cout << "wide index logits bit-exact: rows=" << rows
                  << " rank=" << rank << " chunk=" << chunk << '\n';
      }
      // The online path cannot reserve 16 * history-length logits. Verify the
      // same arithmetic with one reusable 513-column tile, including the
      // provider transition at 20K and the final short tile at 1M.
      Buffer bounded(full.bytes);
      Buffer tile(16 * 513 * 2);
      check(cudaMemset(bounded.value, 0x5a, bounded.bytes),
            "poison bounded logits");
      for (int start = 0; start < rows; start += 512) {
        const int width = std::min(512, rows - start);
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, 16, 128,
              &alpha, static_cast<const std::byte*>(wide.value) +
                          static_cast<std::size_t>(start) * 128 * 2,
              CUDA_R_16BF, 128, q[rank].value, CUDA_R_16BF, 128,
              &beta, tile.value, CUDA_R_16BF, 513,
              CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
              "cublasGemmEx(bounded index logits)");
        check(cudaMemcpy2DAsync(
                  static_cast<std::byte*>(bounded.value) +
                      static_cast<std::size_t>(start) * 2,
                  static_cast<std::size_t>(rows) * 2, tile.value, 513 * 2,
                  static_cast<std::size_t>(width) * 2, 16,
                  cudaMemcpyDeviceToDevice),
              "assemble bounded index logits");
      }
      compare(bounded, expected_wide, "bounded wide index logits");
      std::cout << "bounded wide index logits bit-exact: rows=" << rows
                << " rank=" << rank << " tile=512 stride=513\n";
    }
  }
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  check(cublasDestroy(blas), "cublasDestroy");
  check(cuModuleUnload(module), "cuModuleUnload(index_q)");
  std::cout << "DeepSeek-V4.1 layer24 Reindex 513->512 native gate passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
