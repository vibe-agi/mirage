// Bounded CUDA and ResidentKernelPluginV1 probe for the V4 layer-0 hash Router.
// This is not a ModelRuntime execution.
#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int hidden = 4096, experts = 256, topk = 6, vocab = 129280;
constexpr float route_scale = 1.5F;
constexpr std::size_t weight_bytes = std::size_t(hidden) * experts * sizeof(float);
constexpr std::size_t table_bytes = std::size_t(vocab) * topk * sizeof(std::int64_t);

void check(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}
void check(cublasStatus_t result, const char* operation) {
  if (result != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(operation) + ": " + std::to_string(result));
}
std::vector<char> read(const std::string& path, std::size_t expected) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input || input.tellg() != static_cast<std::streamoff>(expected))
    throw std::runtime_error("artifact length differs: " + path);
  std::vector<char> result(expected);
  input.seekg(0);
  if (!input.read(result.data(), expected)) throw std::runtime_error("artifact read failed: " + path);
  return result;
}

__global__ void to_fp32(const __nv_bfloat16* input, float* output) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < hidden) output[i] = __bfloat162float(input[i]);
}
__global__ void sqrtsoftplus(const float* logits, float* scores) {
  const int i = threadIdx.x;
  const float x = logits[i];
  scores[i] = sqrtf(x > 20.0F ? x : log1pf(expf(x)));
}
__global__ void hash_route(const float* scores, const std::int64_t* table,
                           int token, std::int32_t* ids, float* weights) {
  if (threadIdx.x != 0) return;
  float selected[topk];
  for (int i = 0; i < topk; ++i) {
    const auto id = table[token * topk + i];
    ids[i] = static_cast<std::int32_t>(id);
    selected[i] = scores[id];
  }
  // The pinned Torch CUDA six-value sum folds lanes (0,4,2) and (1,5,3).
  const float sum = ((selected[0] + selected[4]) + selected[2]) +
                    ((selected[1] + selected[5]) + selected[3]);
  for (int i = 0; i < topk; ++i) weights[i] = selected[i] / sum * route_scale;
}

std::vector<char> download(const void* device, std::size_t bytes) {
  std::vector<char> result(bytes);
  check(cudaMemcpy(result.data(), device, bytes, cudaMemcpyDeviceToHost), "download");
  return result;
}
void compare(const std::string& role, const std::vector<char>& actual,
             const std::string& oracle_root, bool integral = false) {
  const auto expected = read(oracle_root + "/" + role + ".bin", actual.size());
  if (integral) {
    if (actual != expected) throw std::runtime_error(role + " differs");
    std::cout << role << " exact\n";
    return;
  }
  std::size_t equal = 0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < actual.size(); i += sizeof(float)) {
    float got, want;
    std::memcpy(&got, actual.data() + i, sizeof(float));
    std::memcpy(&want, expected.data() + i, sizeof(float));
    if (!std::isfinite(got) || !std::isfinite(want)) throw std::runtime_error(role + " is not finite");
    equal += std::memcmp(actual.data() + i, expected.data() + i, sizeof(float)) == 0;
    max_abs = std::max(max_abs, std::abs(double(got) - double(want)));
  }
  std::cout << role << " bit_exact=" << equal << "/" << actual.size() / sizeof(float)
            << " max_abs=" << max_abs << '\n';
  if (equal != actual.size() / sizeof(float)) throw std::runtime_error(role + " differs");
}

void run(const std::string& pack_path, const std::string& oracle_root, int token) {
  if (token < 0 || token >= vocab) throw std::runtime_error("token is outside the Router table");
  const auto pack = read(pack_path, weight_bytes + table_bytes);
  for (int slot = 0; slot < topk; ++slot) {
    std::int64_t id{};
    std::memcpy(&id, pack.data() + weight_bytes + (token * topk + slot) * sizeof(id), sizeof(id));
    if (id < 0 || id >= experts) throw std::runtime_error("selected hash Router ID is invalid");
  }
  const auto input = read(oracle_root + "/input_bf16.bin", hidden * sizeof(__nv_bfloat16));
  void *d_pack{}, *d_input{}, *d_input_fp32{}, *d_logits{}, *d_scores{}, *d_ids{}, *d_weights{};
  cublasHandle_t blas{};
  check(cudaMalloc(&d_pack, pack.size()), "allocate pack");
  check(cudaMalloc(&d_input, input.size()), "allocate input");
  check(cudaMalloc(&d_input_fp32, hidden * sizeof(float)), "allocate FP32 input");
  check(cudaMalloc(&d_logits, experts * sizeof(float)), "allocate logits");
  check(cudaMalloc(&d_scores, experts * sizeof(float)), "allocate scores");
  check(cudaMalloc(&d_ids, topk * sizeof(std::int32_t)), "allocate IDs");
  check(cudaMalloc(&d_weights, topk * sizeof(float)), "allocate weights");
  check(cudaMemcpy(d_pack, pack.data(), pack.size(), cudaMemcpyHostToDevice), "upload pack");
  check(cudaMemcpy(d_input, input.data(), input.size(), cudaMemcpyHostToDevice), "upload input");
  to_fp32<<<(hidden + 255) / 256, 256>>>(static_cast<const __nv_bfloat16*>(d_input),
                                         static_cast<float*>(d_input_fp32));
  check(cudaGetLastError(), "input conversion");
  check(cublasCreate(&blas), "create cuBLAS");
  check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "pedantic cuBLAS");
  constexpr float alpha = 1.0F, beta = 0.0F;
  check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, experts, 1, hidden,
                    &alpha, static_cast<const float*>(d_pack), hidden,
                    static_cast<const float*>(d_input_fp32), hidden,
                    &beta, static_cast<float*>(d_logits), experts), "FP32 Router GEMM");
  sqrtsoftplus<<<1, experts>>>(static_cast<const float*>(d_logits), static_cast<float*>(d_scores));
  check(cudaGetLastError(), "sqrtsoftplus");
  hash_route<<<1, 1>>>(static_cast<const float*>(d_scores),
                       reinterpret_cast<const std::int64_t*>(static_cast<const char*>(d_pack) + weight_bytes),
                       token, static_cast<std::int32_t*>(d_ids), static_cast<float*>(d_weights));
  check(cudaGetLastError(), "hash route");
  check(cudaDeviceSynchronize(), "Router synchronize");
  compare("logits_fp32", download(d_logits, experts * sizeof(float)), oracle_root);
  compare("scores_fp32", download(d_scores, experts * sizeof(float)), oracle_root);
  compare("route_ids_i32", download(d_ids, topk * sizeof(std::int32_t)), oracle_root, true);
  compare("route_weights_fp32", download(d_weights, topk * sizeof(float)), oracle_root);

  using namespace mirage;
  const auto& plugin = backends::deepseek_v4_ffn::router_plugin();
  const RuntimeTensorDescriptorV1 inputs[]{
      {"hidden", hidden * 2, ScalarType::bf16, 2,
       {1, hidden, 0, 0}, {hidden, 1, 0, 0}},
      {"token", sizeof(std::int64_t), ScalarType::int64, 1,
       {1, 0, 0, 0}, {1, 0, 0, 0}},
  };
  const RuntimeTensorDescriptorV1 outputs[]{
      {"ids", topk * 4, ScalarType::int32, 2,
       {1, topk, 0, 0}, {topk, 1, 0, 0}},
      {"weights", topk * 4, ScalarType::fp32, 2,
       {1, topk, 0, 0}, {topk, 1, 0, 0}},
  };
  const ResidentOperandDescriptorV1 operands[]{
      {"router.weight_fp32", 0, weight_bytes, ScalarType::fp32, 2,
       {experts, hidden, 0, 0}, {hidden, 1, 0, 0}},
      {"router.tid2eid", weight_bytes, table_bytes, ScalarType::int64, 2,
       {vocab, topk, 0, 0}, {topk, 1, 0, 0}},
  };
  constexpr std::size_t workspace_bytes = 4 * 1024 * 1024 + hidden * 4 + 2 * experts * 4;
  const ResidentNodeDescriptorV1 node{
      "layer.0.router", "deepseek_v4.hash_router.v1", "sm_121",
      workspace_bytes, 256, inputs, 2, outputs, 2, nullptr, 0, operands, 2};
  const char* reason{};
  if (!plugin.validate(&node, &reason))
    throw std::runtime_error(reason ? reason : "Router descriptor rejected");
  auto wrong = node;
  wrong.workspace_bytes = 0;
  if (plugin.validate(&wrong, nullptr))
    throw std::runtime_error("Router accepted an undersized workspace");
  CUcontext context{};
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context)
    throw std::runtime_error("Router CUDA context absent");
  backends::deepseek_v4_ffn::ActivationInput activation{
      context, std::make_shared<int>(1)};
  const ResidentNodeDescriptorV1* nodes[]{&node};
  void* instance = plugin.create(&activation, nodes, 1, &reason);
  if (!instance) throw std::runtime_error(reason ? reason : "Router activation failed");
  void *d_token{}, *d_workspace{};
  cudaStream_t stream{};
  const auto token_bytes = read(oracle_root + "/token_i64.bin", sizeof(std::int64_t));
  check(cudaMalloc(&d_token, token_bytes.size()), "allocate token");
  check(cudaMalloc(&d_workspace, workspace_bytes), "allocate Router workspace");
  check(cudaMemcpy(d_token, token_bytes.data(), token_bytes.size(),
                   cudaMemcpyHostToDevice), "upload token");
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create Router stream");
  const void* input_ptrs[]{d_input, d_token};
  void* output_ptrs[]{d_ids, d_weights};
  const void* operand_ptrs[]{d_pack, static_cast<const char*>(d_pack) + weight_bytes};
  const ResidentLaunchV1 request{
      &node, input_ptrs, output_ptrs, nullptr, operand_ptrs,
      d_workspace, 1, 1, 0, stream};
  if (plugin.launch(instance, &request) !=
      static_cast<std::int32_t>(KernelStatusV1::success))
    throw std::runtime_error("Router Plugin launch rejected");
  check(cudaStreamSynchronize(stream), "Router Plugin synchronize");
  std::cout << "ResidentKernelPluginV1:\n";
  compare("route_ids_i32", download(d_ids, topk * sizeof(std::int32_t)), oracle_root, true);
  compare("route_weights_fp32", download(d_weights, topk * sizeof(float)), oracle_root);
  plugin.destroy(instance);
  check(cudaStreamDestroy(stream), "destroy Router stream");
  check(cudaFree(d_workspace), "free Router workspace");
  check(cudaFree(d_token), "free token");
  check(cublasDestroy(blas), "destroy cuBLAS");
  for (void* pointer : {d_weights, d_ids, d_scores, d_logits, d_input_fp32, d_input, d_pack})
    check(cudaFree(pointer), "free probe buffer");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::runtime_error("usage: router_driver ROUTER_PACK ORACLE_DIRECTORY TOKEN_ID");
    run(argv[1], argv[2], std::stoi(argv[3]));
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
