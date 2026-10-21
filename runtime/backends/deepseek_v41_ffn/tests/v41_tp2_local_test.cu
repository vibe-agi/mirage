// Zero-tolerance gate of the rank-local TP2 halves (cuda/tp2_local.cu) against
// the admitted central kernels they replace, with the cross-rank sum done the
// way NCCL does it for two ranks (tp2_serving/loopback_collective.hpp, the same
// host arithmetic the single-GPU loopback collective uses):
//   1. ParallelEmbedding: embedding_expand == bf16_sum(rank0 half, rank1 half)
//      (with the official -0 -> +0 of value + 0);
//   2. the host BF16 / FP32 sums == the admitted sum_bf16_pair / add_fp32;
//   3. the FP32 LM head: one M=129280 cuBLAS GEMM == two M=64640 halves
//      (the Plugin's call shape, C1 and C16 workspaces).
#include "deepseek_v41_ffn_glue.hpp"
#include "deepseek_v41_ffn_tp2_local.hpp"
#include "loopback_collective.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace e = mirage::backends::deepseek_v41_ffn::embedded;
namespace tp2 = mirage::tp2_serving;

namespace {

int failures = 0;

void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "%s: CUresult %d\n", what, static_cast<int>(status));
    std::exit(2);
  }
}
void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(2);
  }
}
void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "%s: cublas %d\n", what, static_cast<int>(status));
    std::exit(2);
  }
}
void expect(bool condition, const char* what, std::size_t mismatches = 0) {
  if (condition) return;
  ++failures;
  std::fprintf(stderr, "FAILED: %s (mismatches=%zu)\n", what, mismatches);
}

struct Rng {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
  double normal() {
    const double u = uniform() + 0x1.0p-60, v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
  // BF16 with a share of signed zeros and subnormals; never NaN/Inf.
  std::uint16_t bf16(double scale) {
    const auto pick = next() % 64;
    if (pick == 0) return 0x8000U;  // -0
    if (pick == 1) return 0x0000U;
    if (pick == 2) return static_cast<std::uint16_t>((next() & 0x807fU) | 1U);  // subnormal
    return tp2::float_to_bf16_rn(static_cast<float>(normal() * scale));
  }
};

CUfunction function(CUmodule module, const char* name) {
  CUfunction result{};
  check(cuModuleGetFunction(&result, module, name), name);
  return result;
}

template <class T>
CUdeviceptr upload(const std::vector<T>& values) {
  CUdeviceptr pointer{};
  check(cuMemAlloc(&pointer, values.size() * sizeof(T) + 256), "cuMemAlloc");
  check(cuMemcpyHtoD(pointer, values.data(), values.size() * sizeof(T)), "upload");
  return pointer;
}

template <class T>
std::vector<T> download(CUdeviceptr pointer, std::size_t count) {
  std::vector<T> values(count);
  check(cuMemcpyDtoH(values.data(), pointer, count * sizeof(T)), "download");
  return values;
}

// ranks = 2: the TP2 vocabulary halves and the two-rank BF16 sum; ranks = 4:
// the TP4 quarters (deepseek_v41_tp2_embedding is world-generic: begin, count)
// and the rank-ordered R4 fold of the four parts (value + 0 + 0 + 0).
void embedding_gate(CUmodule glue, CUmodule local, Rng& rng, int ranks = 2) {
  constexpr int vocab = 128, width = 4 * 5120;
  const int half = vocab / ranks;
  std::vector<std::uint16_t> table(static_cast<std::size_t>(vocab) * 5120);
  for (auto& value : table) value = rng.bf16(0.05);
  std::vector<long long> tokens(vocab);
  for (int index = 0; index < vocab; ++index) tokens[static_cast<std::size_t>(index)] = index;
  const auto weight = upload(table);
  const auto token_ids = upload(tokens);
  CUdeviceptr central_hidden{}, central_pre{};
  std::array<CUdeviceptr, 4> hidden_part{}, pre_part{};
  const std::size_t hidden_bytes = static_cast<std::size_t>(vocab) * width * 2;
  const std::size_t pre_bytes = static_cast<std::size_t>(vocab) * 4 * 4;
  check(cuMemAlloc(&central_hidden, hidden_bytes), "cuMemAlloc hidden");
  check(cuMemAlloc(&central_pre, pre_bytes), "cuMemAlloc pre");
  for (int r = 0; r < ranks; ++r) {
    check(cuMemAlloc(&hidden_part[static_cast<std::size_t>(r)], hidden_bytes), "cuMemAlloc hidden");
    check(cuMemAlloc(&pre_part[static_cast<std::size_t>(r)], pre_bytes), "cuMemAlloc pre");
  }
  CUdeviceptr token_argument = token_ids, weight_argument = weight;
  std::array<void*, 4> central{&token_argument, &weight_argument, &central_hidden,
                               &central_pre};
  check(cuLaunchKernel(function(glue, "deepseek_v41_embedding_expand"), 80, vocab, 1, 256,
                       1, 1, 0, nullptr, central.data(), nullptr),
        "embedding_expand");
  const auto rank_half = [&](long long begin, CUdeviceptr hidden, CUdeviceptr pre) {
    CUdeviceptr base = weight + static_cast<CUdeviceptr>(begin) * 5120 * 2;
    long long count = half;
    std::array<void*, 6> arguments{&token_argument, &base, &begin, &count, &hidden, &pre};
    check(cuLaunchKernel(function(local, "deepseek_v41_tp2_embedding"), 80, vocab, 1, 256, 1,
                         1, 0, nullptr, arguments.data(), nullptr),
          "tp2_embedding");
  };
  for (int r = 0; r < ranks; ++r)
    rank_half(static_cast<long long>(r) * half, hidden_part[static_cast<std::size_t>(r)],
              pre_part[static_cast<std::size_t>(r)]);
  check(cuCtxSynchronize(), "embedding sync");
  const auto expected = download<std::uint16_t>(central_hidden, hidden_bytes / 2);
  std::vector<std::vector<std::uint16_t>> parts;
  for (int r = 0; r < ranks; ++r)
    parts.push_back(download<std::uint16_t>(hidden_part[static_cast<std::size_t>(r)], hidden_bytes / 2));
  std::size_t mismatches = 0, negative_zero = 0;
  for (std::size_t index = 0; index < expected.size(); ++index) {
    // The official all-reduce returns value + 0: -0 becomes +0.
    const std::uint16_t official = expected[index] == 0x8000U ? 0 : expected[index];
    negative_zero += expected[index] == 0x8000U;
    std::uint16_t sum = parts[0][index];  // rank-ordered fold (R4; two ranks: a + b)
    for (int r = 1; r < ranks; ++r) sum = tp2::bf16_sum(sum, parts[static_cast<std::size_t>(r)][index]);
    mismatches += sum != official;
  }
  const auto central_pre_values = download<float>(central_pre, pre_bytes / 4);
  bool pre_equal = true;
  for (int r = 0; r < ranks; ++r) {
    const auto values = download<float>(pre_part[static_cast<std::size_t>(r)], pre_bytes / 4);
    pre_equal = pre_equal && std::memcmp(central_pre_values.data(), values.data(), pre_bytes) == 0;
  }
  expect(mismatches == 0 && negative_zero != 0,
         ranks == 2 ? "TP2 embedding halves + BF16 sum" : "TP4 embedding quarters + R4 BF16 fold",
         mismatches);
  expect(pre_equal, ranks == 2 ? "TP2 embedding pre-mix" : "TP4 embedding pre-mix");
  std::printf("embedding (%d ranks): tokens=%d values=%zu negative_zero_rows_normalized=%zu mismatched=%zu\n",
              ranks, vocab, expected.size(), negative_zero, mismatches);
  for (auto pointer : {weight, token_ids, central_hidden, central_pre})
    check(cuMemFree(pointer), "cuMemFree");
  for (int r = 0; r < ranks; ++r) {
    check(cuMemFree(hidden_part[static_cast<std::size_t>(r)]), "cuMemFree");
    check(cuMemFree(pre_part[static_cast<std::size_t>(r)]), "cuMemFree");
  }
}

void host_sum_gate(CUmodule glue, Rng& rng) {
  constexpr int tokens = 64, width = 5120;
  std::vector<std::uint16_t> left(tokens * width), right(tokens * width);
  for (auto& value : left) value = rng.bf16(rng.next() % 2 ? 1.0 : 1.0e-3);
  for (std::size_t index = 0; index < right.size(); ++index) {
    // Exponent gaps up to 2^30 exercise the FP32-intermediate rounding.
    right[index] = rng.bf16(std::ldexp(1.0, static_cast<int>(rng.next() % 61) - 30));
    if (index % 101 == 0) right[index] = static_cast<std::uint16_t>(left[index] ^ 0x8000U);
  }
  const auto a = upload(left), b = upload(right);
  CUdeviceptr out{};
  check(cuMemAlloc(&out, left.size() * 2), "cuMemAlloc sum");
  CUdeviceptr a_argument = a, b_argument = b, out_argument = out;
  std::array<void*, 3> arguments{&a_argument, &b_argument, &out_argument};
  check(cuLaunchKernel(function(glue, "deepseek_v41_sum_bf16_pair"), 20, tokens, 1, 256, 1, 1,
                       0, nullptr, arguments.data(), nullptr),
        "sum_bf16_pair");
  check(cuCtxSynchronize(), "sum sync");
  const auto device = download<std::uint16_t>(out, left.size());
  std::size_t mismatches = 0;
  for (std::size_t index = 0; index < left.size(); ++index)
    mismatches += tp2::bf16_sum(left[index], right[index]) != device[index];
  expect(mismatches == 0, "host BF16 two-rank sum == sum_bf16_pair", mismatches);
  // FP32: the admitted add_fp32 (rank0 += rank1) against the host a + b.
  std::vector<float> x(width), y(width);
  for (int index = 0; index < width; ++index) {
    x[static_cast<std::size_t>(index)] = static_cast<float>(rng.normal() * 3.0);
    y[static_cast<std::size_t>(index)] =
        index % 97 == 0 ? -x[static_cast<std::size_t>(index)]
                        : static_cast<float>(rng.normal() * std::ldexp(1.0, index % 40 - 20));
  }
  const auto fx = upload(x), fy = upload(y);
  CUdeviceptr input_argument = fy, accumulator_argument = fx;
  std::array<void*, 2> add_arguments{&input_argument, &accumulator_argument};
  check(cuLaunchKernel(function(glue, "deepseek_v41_add_fp32"), 20, 1, 1, 256, 1, 1, 0, nullptr,
                       add_arguments.data(), nullptr),
        "add_fp32");
  check(cuCtxSynchronize(), "add sync");
  const auto sum = download<float>(fx, width);
  std::size_t fp32_mismatches = 0;
  for (int index = 0; index < width; ++index) {
    const float host = x[static_cast<std::size_t>(index)] + y[static_cast<std::size_t>(index)];
    fp32_mismatches += std::memcmp(&host, &sum[static_cast<std::size_t>(index)], 4) != 0;
  }
  expect(fp32_mismatches == 0, "host FP32 two-rank sum == add_fp32", fp32_mismatches);
  std::printf("host sums: bf16 values=%zu mismatched=%zu fp32 values=%d mismatched=%zu\n",
              left.size(), mismatches, width, fp32_mismatches);
  for (auto pointer : {a, b, out, fx, fy}) check(cuMemFree(pointer), "cuMemFree");
}

__global__ void fill_normal(float* values, std::size_t count, std::uint64_t seed, float scale) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       index < count; index += stride) {
    std::uint64_t z = seed + index * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    const float u = (static_cast<float>(z >> 40) + 0.5F) * 0x1.0p-24F;
    const float v = (static_cast<float>((z >> 16) & 0xffffffU) + 0.5F) * 0x1.0p-24F;
    values[index] = scale * sqrtf(-2.0F * logf(u)) * cospif(2.0F * v);
  }
}

void lm_head_gate() {
  constexpr int vocab = 129280, half = 64640, hidden = 5120;
  cublasHandle_t blas{};
  check(cublasCreate(&blas), "cublasCreate");
  check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "math mode");
  check(cublasSetAtomicsMode(blas, CUBLAS_ATOMICS_NOT_ALLOWED), "atomics mode");
  float *weight{}, *input{}, *full{}, *split{};
  void* workspace{};
  check(cudaMalloc(&weight, static_cast<std::size_t>(vocab) * hidden * 4), "weight");
  check(cudaMalloc(&input, hidden * 4), "input");
  check(cudaMalloc(&full, vocab * 4), "full");
  check(cudaMalloc(&split, vocab * 4), "split");
  check(cudaMalloc(&workspace, 32U << 20), "workspace");
  fill_normal<<<1024, 256>>>(weight, static_cast<std::size_t>(vocab) * hidden, 71, 0.02F);
  std::size_t mismatches = 0;
  const float alpha = 1.0F, beta = 0.0F;
  for (int trial = 0; trial < 4; ++trial) {
    fill_normal<<<20, 256>>>(input, hidden, 1000 + trial, trial % 2 ? 1.0F : 30.0F);
    // C16 Plans give cuBLAS 32 MiB; C1 Plans 4 MiB minus the FP32 input.
    const std::size_t workspace_bytes = trial < 2 ? (32U << 20) : (4U << 20) - hidden * 4U;
    check(cublasSetWorkspace(blas, workspace, workspace_bytes), "workspace");
    check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, vocab, 1, hidden, &alpha, weight,
                       CUDA_R_32F, hidden, input, CUDA_R_32F, hidden, &beta, full, CUDA_R_32F,
                       vocab, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
          "full LM head");
    for (int rank = 0; rank < 2; ++rank)
      check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, half, 1, hidden, &alpha,
                         weight + static_cast<std::size_t>(rank) * half * hidden, CUDA_R_32F,
                         hidden, input, CUDA_R_32F, hidden, &beta, split + rank * half,
                         CUDA_R_32F, vocab, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
            "half LM head");
    check(cudaDeviceSynchronize(), "LM head sync");
    std::vector<float> a(vocab), b(vocab);
    check(cudaMemcpy(a.data(), full, vocab * 4, cudaMemcpyDeviceToHost), "full download");
    check(cudaMemcpy(b.data(), split, vocab * 4, cudaMemcpyDeviceToHost), "split download");
    for (int index = 0; index < vocab; ++index)
      mismatches += std::memcmp(&a[static_cast<std::size_t>(index)],
                                &b[static_cast<std::size_t>(index)], 4) != 0;
  }
  expect(mismatches == 0, "FP32 LM head: M=129280 == two M=64640 halves", mismatches);
  std::printf("lm head: cases=4 values=%d mismatched=%zu\n", 4 * vocab, mismatches);
  for (void* pointer : {static_cast<void*>(weight), static_cast<void*>(input),
                        static_cast<void*>(full), static_cast<void*>(split), workspace})
    check(cudaFree(pointer), "cudaFree");
  check(cublasDestroy(blas), "cublasDestroy");
}

}  // namespace

int main() {
  check(cudaSetDevice(0), "cudaSetDevice");
  check(cudaFree(nullptr), "context");
  CUmodule glue{}, local{};
  check(cuModuleLoadData(&glue, e::glue_cubin), "glue cubin");
  check(cuModuleLoadData(&local, e::tp2_local_cubin), "tp2_local cubin");
  Rng rng{20260930};
  embedding_gate(glue, local, rng);
  embedding_gate(glue, local, rng, 4);
  host_sum_gate(glue, rng);
  lm_head_gate();
  for (auto module : {glue, local}) check(cuModuleUnload(module), "unload");
  if (failures != 0) {
    std::printf("V4.1 TP2 local-half gate FAILED (%d)\n", failures);
    return 1;
  }
  std::printf("V4.1 TP2 local-half gate passed\n");
  return 0;
}
