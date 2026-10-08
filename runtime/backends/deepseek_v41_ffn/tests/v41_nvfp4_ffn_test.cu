#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "nvfp4_projection.cuh"
#include "prefill_ffn_v41.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <array>
#include <limits>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>

namespace {

void test_workspace_contract() {
  const auto old_bytes = mirage_v41_prefill_ffn_workspace_bytes(32768, 16384);
  assert(old_bytes != 0);
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  const auto native_bytes = mirage_v41_prefill_ffn_workspace_bytes_for(
      V41ExpertBackend::nvfp4_v1, 32768, 16384);
  assert(native_bytes > old_bytes);
#else
  assert(mirage_v41_prefill_ffn_workspace_bytes_for(
             V41ExpertBackend::nvfp4_v1, 32768, 16384) == 0);
#endif
}

void test_plugin_identity_and_fail_closed_launch() {
  const auto& plugin = mirage::backends::deepseek_v41_ffn::nvfp4_routed_plugin();
  assert(std::strcmp(plugin.plugin_id, "mirage.deepseek_v41.nvfp4.routed.v1") == 0);
  assert(plugin.kernel_count == 1);
  assert(std::strcmp(plugin.kernel_ids[0], "deepseek_v41.nvfp4_routed_expert.v1") == 0);
  std::array<mirage::TensorViewDescriptor, 12> views{};
  constexpr const char* roles[] = {
      "w1_weight_fp4", "w1_scale_e4m3", "w1_weight_scale_2", "w1_input_scale",
      "w2_weight_fp4", "w2_scale_e4m3", "w2_weight_scale_2", "w2_input_scale",
      "w3_weight_fp4", "w3_scale_e4m3", "w3_weight_scale_2", "w3_input_scale"};
  for (std::size_t i = 0; i < views.size(); ++i) {
    const auto kind = i % 4;
    views[i].role = roles[i];
    views[i].offset = (i / 4) * 6'635'528 +
                      (kind == 0 ? 0 : kind == 1 ? 5'898'240 :
                       kind == 2 ? 6'635'520 : 6'635'524);
    views[i].bytes = kind == 0 ? 5'898'240 : kind == 1 ? 737'280 : 4;
    views[i].dtype = kind == 0 ? mirage::ScalarType::nvfp4_packed :
                     kind == 1 ? mirage::ScalarType::uint8 : mirage::ScalarType::fp32;
    views[i].rank = kind < 2 ? 2 : 1;
    const bool w2 = i / 4 == 1;
    views[i].shape[0] = kind < 2 ? (w2 ? 5120 : 2304) : 1;
    views[i].shape[1] = kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 0;
    views[i].element_strides[0] = kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 1;
    views[i].element_strides[1] = kind < 2 ? 1 : 0;
  }
  mirage::PackageKernelDescriptor good{
      "deepseek_v41.nvfp4_routed_expert.v1", "sm_121",
      "nvfp4-e2m1-e4m3-group16-w4a4-v1", 19'910'656, 11'149'568,
      views.data(), views.size(), 4096, 2};
  const char* reason = nullptr;
  assert(plugin.validate_package(&good, &reason));
  // Every descriptor field is part of the authenticated physical layout.
  // Mutating one field must close admission before any native code is loaded.
  for (std::size_t i = 0; i < views.size(); ++i) {
    auto mutate = [&](auto fn) {
      auto copy = views;
      fn(copy[i]);
      mirage::PackageKernelDescriptor candidate = good;
      candidate.views = copy.data();
      assert(!plugin.validate_package(&candidate, &reason));
    };
    mutate([](auto& view) { view.dtype = mirage::ScalarType::bf16; });
    mutate([](auto& view) { view.rank = view.rank == 1 ? 2 : 1; });
    mutate([](auto& view) { view.shape[0] += 1; });
    mutate([](auto& view) { view.element_strides[0] += 1; });
    mutate([](auto& view) { view.bytes -= 1; });
    mutate([](auto& view) { view.offset += 1; });
  }
  mirage::PackageKernelDescriptor bad{};
  assert(!plugin.validate_package(&bad, &reason));
  assert(reason != nullptr);
  auto unsupported_capacity_package = good;
  unsupported_capacity_package.workspace_max_tokens = 3;
  assert(!plugin.validate_package(&unsupported_capacity_package, &reason));
  auto overflow_package = good;
  overflow_package.workspace_max_tokens = std::numeric_limits<std::size_t>::max();
  assert(!plugin.validate_package(&overflow_package, &reason));

  mirage::RuntimeTensorDescriptorV1 input{
      "input", 2 * 5120 * 2, mirage::ScalarType::bf16, 2, {2, 5120, 0, 0}, {5120, 1, 0, 0}};
  mirage::RuntimeTensorDescriptorV1 route_ids{
      "route_ids", 2 * 6 * 4, mirage::ScalarType::int32, 2, {2, 6, 0, 0}, {6, 1, 0, 0}};
  mirage::RuntimeTensorDescriptorV1 route_weights{
      "route_weights", 2 * 6 * 4, mirage::ScalarType::fp32, 2, {2, 6, 0, 0}, {6, 1, 0, 0}};
  mirage::RuntimeTensorDescriptorV1 output{
      // The routed node is the TP2 owner partial: FP32 [tokens, hidden].
      // ffn_finish consumes this after the FP32 all-reduce and does the final
      // BF16 shared/residual cast.
      "output", 2 * 5120 * 4, mirage::ScalarType::fp32, 2, {2, 5120, 0, 0}, {5120, 1, 0, 0}};
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs{input, route_ids, route_weights};
  mirage::ResidentNodeDescriptorV1 node{
      "layer.0.experts", "deepseek_v41.nvfp4_routed_expert.v1", "sm_121",
      2 * 11'149'568, 256, inputs.data(), inputs.size(), &output, 1, nullptr, 0, nullptr, 0};
  mirage::RoutedDomainDescriptorV1 domain{0, 0, 384, 6};
  auto* instance = plugin.create(nullptr, &good, &reason);
  assert(instance != nullptr);
  // The package's authenticated workspace_max_tokens is the immutable upper
  // bound.  The boundary itself is accepted; a fully reshaped request above
  // it is rejected before launch.
  assert(plugin.validate_node(instance, &node, &domain, &reason));
  // The lower capacity boundary uses one per-token workspace unit.  A floor
  // sized request for a two-token descriptor is undersized and rejected.
  auto lower_inputs = inputs;
  auto lower_output = output;
  for (auto& tensor : lower_inputs) {
    tensor.shape[0] = 1;
    tensor.bytes /= 2;
  }
  lower_output.shape[0] = 1;
  lower_output.bytes /= 2;
  auto lower_capacity = node;
  lower_capacity.inputs = lower_inputs.data();
  lower_capacity.outputs = &lower_output;
  lower_capacity.workspace_bytes = 11'149'568;
  assert(plugin.validate_node(instance, &lower_capacity, &domain, &reason));
  auto undersized = node;
  undersized.workspace_bytes = 11'149'568;
  assert(!plugin.validate_node(instance, &undersized, &domain, &reason));
  auto over_capacity_inputs = inputs;
  auto over_capacity_output = output;
  for (auto& tensor : over_capacity_inputs) {
    tensor.shape[0] = 3;
    tensor.bytes = tensor.bytes / 2 * 3;
  }
  over_capacity_output.shape[0] = 3;
  over_capacity_output.bytes = over_capacity_output.bytes / 2 * 3;
  auto over_capacity = node;
  over_capacity.inputs = over_capacity_inputs.data();
  over_capacity.outputs = &over_capacity_output;
  assert(!plugin.validate_node(instance, &over_capacity, &domain, &reason));
  auto zero_capacity = node;
  auto zero_inputs = inputs;
  auto zero_output = output;
  zero_inputs[0].shape[0] = 0;
  zero_inputs[0].bytes = 0;
  zero_output.shape[0] = 0;
  zero_output.bytes = 0;
  zero_capacity.inputs = zero_inputs.data();
  zero_capacity.outputs = &zero_output;
  assert(!plugin.validate_node(instance, &zero_capacity, &domain, &reason));
  auto malformed = [&](auto mutate) {
    auto copy = inputs;
    auto out = output;
    auto candidate = node;
    mutate(copy, out);
    candidate.inputs = copy.data();
    candidate.outputs = &out;
    assert(!plugin.validate_node(instance, &candidate, &domain, &reason));
  };
  malformed([](auto& values, auto&) {
    values[1].dtype = mirage::ScalarType::bf16;
  });
  malformed([](auto& values, auto&) { values[2].bytes -= sizeof(float); });
  malformed([](auto& values, auto&) { values[0].rank = 1; });
  malformed([](auto& values, auto&) { values[1].element_strides[1] = 0; });
  malformed([](auto& values, auto&) { values[0].shape[2] = 1; });
  malformed([](auto&, auto& out) { out.dtype = mirage::ScalarType::bf16; });
  malformed([](auto&, auto& out) { out.bytes -= sizeof(float); });
  auto bad_state = node;
  bad_state.mutable_state_count = 1;
  assert(!plugin.validate_node(instance, &bad_state, &domain, &reason));
  auto bad_resident = node;
  bad_resident.resident_operand_count = 1;
  assert(!plugin.validate_node(instance, &bad_resident, &domain, &reason));
  auto bad_layer = domain;
  bad_layer.layer_id = 40;
  assert(!plugin.validate_node(instance, &node, &bad_layer, &reason));
  auto oversized = node;
  oversized.workspace_bytes += 256;
  assert(!plugin.validate_node(instance, &oversized, &domain, &reason));
  // create copies the package capacity into the activation instance.  A
  // caller-side mutation after create cannot shrink the admitted boundary.
  good.workspace_max_tokens = 1;
  assert(plugin.validate_node(instance, &node, &domain, &reason));
  good.workspace_max_tokens = 2;
  mirage::RoutedExpertLaunchV1 request{
      &node, &domain, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
      nullptr, 2 * 11'149'568, 1, 0, 0, nullptr};
  // Task 5 must bind activation, routes, leases, and completion fences before
  // native launch.  This deliberately unbound request is invalid and must
  // never reach native MXFP4/NVFP4 work.
  assert(plugin.launch(instance, &request) ==
         static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch));
  plugin.destroy(instance);
}

void test_native_cuda_gate() {
  int count = 0;
  // Registration-only success is forbidden: a configured NVFP4 CTest must run
  // on an actual GB10 and fail when CUDA is absent or the device is not SM121.
  assert(cudaGetDeviceCount(&count) == cudaSuccess && count > 0);
  cudaDeviceProp properties{};
  assert(cudaGetDeviceProperties(&properties, 0) == cudaSuccess);
  assert(properties.major == 12 && properties.minor == 1);
  constexpr int rows[] = {1, 16, 17, 513, 4096};
  for (const int value : rows) assert(value > 0);

  // A real native launch gate using a tiny zero fixture.  The production
  // FFN splits groups above the projection M<=512 limit; exercise those
  // boundaries as several launches and compare every output row byte-for-byte.
  constexpr int n = 128;
  constexpr int k = 128;
  const auto check_cuda = [](cudaError_t status) { assert(status == cudaSuccess); };
  unsigned char* input{};
  unsigned char* weight{};
  unsigned char* block_scale{};
  float* weight_scale_2{};
  float* input_scale{};
  __nv_bfloat16* output{};
  void* workspace{};
  const std::size_t max_scratch = mirage::backends::deepseek_v41_ffn::
      nvfp4_projection_workspace_bytes(512, n, k);
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&input), 4096ULL * k * sizeof(__nv_bfloat16)));
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&weight), static_cast<std::size_t>(n) * k / 2));
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&block_scale),
                        mirage::backends::deepseek_v41_ffn::nvfp4_scale_bytes(n, k)));
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&weight_scale_2), sizeof(float)));
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&input_scale), sizeof(float)));
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&output),
                        4096ULL * n * sizeof(__nv_bfloat16)));
  check_cuda(cudaMalloc(&workspace, max_scratch));
  std::vector<__nv_bfloat16> host_input(4096ULL * k);
  for (int row = 0; row < 4096; ++row)
    for (int col = 0; col < k; ++col)
      host_input[static_cast<std::size_t>(row) * k + col] =
          __float2bfloat16_rn((col % 11 - 5) * 0.25f);
  std::vector<unsigned char> host_weight(static_cast<std::size_t>(n) * k / 2, 0x21);
  std::vector<unsigned char> host_block_scale(
      mirage::backends::deepseek_v41_ffn::nvfp4_scale_bytes(n, k), 0x38);
  check_cuda(cudaMemcpy(input, host_input.data(), host_input.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  check_cuda(cudaMemcpy(weight, host_weight.data(), host_weight.size(), cudaMemcpyHostToDevice));
  check_cuda(cudaMemcpy(block_scale, host_block_scale.data(), host_block_scale.size(), cudaMemcpyHostToDevice));
  constexpr float weight_scale = .25f;
  constexpr float input_scale_value = 1.f;
  check_cuda(cudaMemcpy(weight_scale_2, &weight_scale, sizeof(weight_scale), cudaMemcpyHostToDevice));
  check_cuda(cudaMemcpy(input_scale, &input_scale_value, sizeof(input_scale_value), cudaMemcpyHostToDevice));
  const mirage::backends::deepseek_v41_ffn::Nvfp4ProjectionView view{
      weight, block_scale, weight_scale_2, input_scale, n, k};
  for (const int total_rows : rows) {
    check_cuda(cudaMemset(output, 0x7f,
                          static_cast<std::size_t>(total_rows) * n * sizeof(__nv_bfloat16)));
    for (int at = 0; at < total_rows;) {
      const int launch_rows = std::min(512, total_rows - at);
      const auto status = mirage::backends::deepseek_v41_ffn::nvfp4_project(
          reinterpret_cast<const __nv_bfloat16*>(input) + at * k, launch_rows, view,
          output + at * n, workspace, max_scratch, nullptr);
      check_cuda(status);
      at += launch_rows;
    }
    check_cuda(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> host(static_cast<std::size_t>(total_rows) * n);
    check_cuda(cudaMemcpy(host.data(), output, host.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost));
    for (const auto value : host) assert(std::isfinite(__bfloat162float(value)));
    for (int row = 1; row < total_rows; ++row)
      assert(std::memcmp(host.data(), host.data() + row * n,
                         static_cast<std::size_t>(n) * sizeof(__nv_bfloat16)) == 0);
    // Reusing scratch and the device error flag must produce identical bytes.
    check_cuda(cudaMemset(output, 0x7f,
                          static_cast<std::size_t>(total_rows) * n * sizeof(__nv_bfloat16)));
    for (int at = 0; at < total_rows;) {
      const int launch_rows = std::min(512, total_rows - at);
      check_cuda(mirage::backends::deepseek_v41_ffn::nvfp4_project(
          reinterpret_cast<const __nv_bfloat16*>(input) + at * k, launch_rows, view,
          output + at * n, workspace, max_scratch, nullptr));
      at += launch_rows;
    }
    check_cuda(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> repeated(static_cast<std::size_t>(total_rows) * n);
    check_cuda(cudaMemcpy(repeated.data(), output, repeated.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    assert(std::memcmp(host.data(), repeated.data(), repeated.size() * sizeof(__nv_bfloat16)) == 0);
  }
  // Non-finite activation sets the native error flag and poisons the output;
  // no finite partial result may be published.
  auto bad_input = host_input;
  bad_input[0] = __float2bfloat16(NAN);
  check_cuda(cudaMemcpy(input, bad_input.data(), k * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  check_cuda(cudaMemset(output, 0x7f, n * sizeof(__nv_bfloat16)));
  check_cuda(mirage::backends::deepseek_v41_ffn::nvfp4_project(
      reinterpret_cast<const __nv_bfloat16*>(input), 1, view,
      output, workspace, max_scratch, nullptr));
  check_cuda(cudaDeviceSynchronize());
  __nv_bfloat16 bad_output{};
  check_cuda(cudaMemcpy(&bad_output, output, sizeof(bad_output), cudaMemcpyDeviceToHost));
  assert(!std::isfinite(__bfloat162float(bad_output)));
  check_cuda(cudaFree(workspace));
  check_cuda(cudaFree(output));
  check_cuda(cudaFree(input_scale));
  check_cuda(cudaFree(weight_scale_2));
  check_cuda(cudaFree(block_scale));
  check_cuda(cudaFree(weight));
  check_cuda(cudaFree(input));
}

}  // namespace

int main() {
  test_workspace_contract();
  test_plugin_identity_and_fail_closed_launch();
  test_native_cuda_gate();
  std::puts("mirage_deepseek_v41_nvfp4_ffn_test: PASS");
  return 0;
}
