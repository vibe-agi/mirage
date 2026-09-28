#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"
#include "mirage/backends/glm_moe_dsa_resident/plugin.hpp"

#include <cuda_bf16.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::KernelStatusV1;
using mirage::ResidentLaunchV1;
using mirage::ResidentNodeDescriptorV1;
using mirage::ResidentOperandDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

namespace {

void check(const cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    std::exit(1);
  }
}

void require(const bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

RuntimeTensorDescriptorV1 tensor(const char* id, const ScalarType dtype,
                                 const std::int64_t columns,
                                 const std::size_t element_bytes) {
  return {id,
          static_cast<std::size_t>(columns) * element_bytes,
          dtype,
          2,
          {1, columns, 0, 0},
          {columns, 1, 0, 0}};
}

void run_router_smoke() {
  std::vector<__nv_bfloat16> hidden(backend::hidden_size,
                                    __float2bfloat16(0.0F));
  hidden[0] = __float2bfloat16(1.0F);
  std::vector<__nv_bfloat16> weight(
      backend::routed_expert_count * backend::hidden_size,
      __float2bfloat16(0.0F));
  std::array<float, backend::routed_expert_count> expected_logits{};
  for (std::size_t expert = 0; expert < backend::routed_expert_count; ++expert) {
    const float value =
        (static_cast<float>(expert) - 128.0F) * (1.0F / 128.0F);
    weight[expert * backend::hidden_size] = __float2bfloat16(value);
    expected_logits[expert] =
        __bfloat162float(weight[expert * backend::hidden_size]);
  }
  std::array<float, backend::routed_expert_count> bias{};

  __nv_bfloat16* device_hidden = nullptr;
  __nv_bfloat16* device_weight = nullptr;
  float* device_logits = nullptr;
  float* device_bias = nullptr;
  std::int32_t* device_ids = nullptr;
  float* device_route_weights = nullptr;
  cudaStream_t stream = nullptr;
  check(cudaStreamCreate(&stream), "cudaStreamCreate");
  check(cudaMalloc(&device_hidden, hidden.size() * sizeof(hidden[0])),
        "cudaMalloc hidden");
  check(cudaMalloc(&device_weight, weight.size() * sizeof(weight[0])),
        "cudaMalloc weight");
  check(cudaMalloc(&device_logits, expected_logits.size() * sizeof(float)),
        "cudaMalloc logits");
  check(cudaMalloc(&device_bias, bias.size() * sizeof(float)),
        "cudaMalloc bias");
  check(cudaMalloc(&device_ids, backend::routed_top_k * sizeof(std::int32_t)),
        "cudaMalloc ids");
  check(cudaMalloc(&device_route_weights,
                   backend::routed_top_k * sizeof(float)),
        "cudaMalloc route weights");
  check(cudaMemcpyAsync(device_hidden, hidden.data(),
                        hidden.size() * sizeof(hidden[0]),
                        cudaMemcpyHostToDevice, stream),
        "copy hidden");
  check(cudaMemcpyAsync(device_weight, weight.data(),
                        weight.size() * sizeof(weight[0]),
                        cudaMemcpyHostToDevice, stream),
        "copy weight");
  check(cudaMemcpyAsync(device_bias, bias.data(), bias.size() * sizeof(float),
                        cudaMemcpyHostToDevice, stream),
        "copy bias");

  auto gate_input =
      tensor("hidden", ScalarType::bf16, backend::hidden_size, 2);
  auto gate_output = tensor("logits", ScalarType::fp32,
                            backend::routed_expert_count, 4);
  ResidentOperandDescriptorV1 gate_weight{
      "weight",
      0,
      weight.size() * sizeof(weight[0]),
      ScalarType::bf16,
      2,
      {static_cast<std::int64_t>(backend::routed_expert_count),
       static_cast<std::int64_t>(backend::hidden_size), 0, 0},
      {static_cast<std::int64_t>(backend::hidden_size), 1, 0, 0}};
  ResidentNodeDescriptorV1 gate_node{"layer.fixture.router-gate",
                                     backend::router_gate_kernel_id,
                                     backend::target_sm,
                                     0,
                                     256,
                                     &gate_input,
                                     1,
                                     &gate_output,
                                     1,
                                     nullptr,
                                     0,
                                     &gate_weight,
                                     1};
  const void* gate_inputs[]{device_hidden};
  void* gate_outputs[]{device_logits};
  const void* gate_operands[]{device_weight};
  ResidentLaunchV1 gate_launch{&gate_node,
                               gate_inputs,
                               gate_outputs,
                               nullptr,
                               gate_operands,
                               nullptr,
                               1,
                               1,
                               0,
                               reinterpret_cast<void*>(stream)};
  const auto& plugin = backend::resident_plugin();
  std::array<float, backend::routed_expert_count> actual_logits{};

  auto topk_input = tensor("logits", ScalarType::fp32,
                           backend::routed_expert_count, 4);
  RuntimeTensorDescriptorV1 topk_outputs[2]{
      tensor("route-ids", ScalarType::int32, backend::routed_top_k, 4),
      tensor("route-weights", ScalarType::fp32, backend::routed_top_k, 4)};
  ResidentOperandDescriptorV1 correction{
      "bias",
      0,
      bias.size() * sizeof(float),
      ScalarType::fp32,
      1,
      {static_cast<std::int64_t>(backend::routed_expert_count), 0, 0, 0},
      {1, 0, 0, 0}};
  ResidentNodeDescriptorV1 topk_node{"layer.fixture.router-topk",
                                     backend::router_topk_kernel_id,
                                     backend::target_sm,
                                     0,
                                     256,
                                     &topk_input,
                                     1,
                                     topk_outputs,
                                     2,
                                     nullptr,
                                     0,
                                     &correction,
                                     1};
  const void* topk_inputs[]{device_logits};
  void* topk_output_pointers[]{device_ids, device_route_weights};
  const void* topk_operands[]{device_bias};
  ResidentLaunchV1 topk_launch{&topk_node,
                               topk_inputs,
                               topk_output_pointers,
                               nullptr,
                               topk_operands,
                               nullptr,
                               1,
                               1,
                               0,
                               reinterpret_cast<void*>(stream)};
  const ResidentNodeDescriptorV1* selected[]{&gate_node, &topk_node};
  const char* reason = nullptr;
  int device = 0;
  check(cudaGetDevice(&device), "cudaGetDevice");
  CUcontext context{};
  require(cuDevicePrimaryCtxRetain(&context, device) == CUDA_SUCCESS,
          "Router test must retain its primary context");
  const backend::RouterActivationInput activation_input{
      context, std::shared_ptr<const void>(context, [device](const void*) noexcept {
        require(cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS,
                "Router test primary context release failed");
      })};
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
      plugin.create(&activation_input, selected, 2, &reason), plugin.destroy);
  require(instance != nullptr, reason == nullptr ? "Router activation failed" : reason);
  require(plugin.launch(instance.get(), &gate_launch) ==
              static_cast<std::int32_t>(KernelStatusV1::success),
          "Gate launch failed");
  check(cudaMemcpyAsync(actual_logits.data(), device_logits,
                        actual_logits.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, stream),
        "copy logits");
  require(plugin.launch(instance.get(), &topk_launch) ==
              static_cast<std::int32_t>(KernelStatusV1::success),
          "Top-K launch failed");

  std::array<std::int32_t, backend::routed_top_k> ids{};
  std::array<float, backend::routed_top_k> route_weights{};
  check(cudaMemcpyAsync(ids.data(), device_ids, ids.size() * sizeof(ids[0]),
                        cudaMemcpyDeviceToHost, stream),
        "copy ids");
  check(cudaMemcpyAsync(route_weights.data(), device_route_weights,
                        route_weights.size() * sizeof(route_weights[0]),
                        cudaMemcpyDeviceToHost, stream),
        "copy route weights");
  check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  instance.reset();

  for (std::size_t expert = 0; expert < backend::routed_expert_count; ++expert) {
    require(actual_logits[expert] == expected_logits[expert],
            "Gate BF16-round/F32-expand result differs");
  }
  float expected_sum = 0.0F;
  std::array<float, backend::routed_top_k> expected_weights{};
  for (std::size_t slot = 0; slot < backend::routed_top_k; ++slot) {
    const auto expert = backend::routed_expert_count - 1 - slot;
    require(ids[slot] == static_cast<std::int32_t>(expert),
            "Top-K route order differs");
    expected_weights[slot] =
        0.5F * std::tanh(0.5F * expected_logits[expert]) + 0.5F;
    expected_sum += expected_weights[slot];
  }
  for (std::size_t slot = 0; slot < backend::routed_top_k; ++slot) {
    const float expected = backend::routed_scaling_factor *
                           expected_weights[slot] / (expected_sum + 1.0e-20F);
    require(std::fabs(route_weights[slot] - expected) < 2.0e-6F,
            "Top-K route weight differs");
  }

  check(cudaFree(device_route_weights), "cudaFree route weights");
  check(cudaFree(device_ids), "cudaFree ids");
  check(cudaFree(device_bias), "cudaFree bias");
  check(cudaFree(device_logits), "cudaFree logits");
  check(cudaFree(device_weight), "cudaFree weight");
  check(cudaFree(device_hidden), "cudaFree hidden");
  check(cudaStreamDestroy(stream), "cudaStreamDestroy");
}

}  // namespace

int main() {
  run_router_smoke();
  std::cout << "glm_moe_dsa resident CUDA Router smoke passed\n";
  return 0;
}
