#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "nvfp4_projection.cuh"
#include "prefill_ffn_v41.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <limits>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <memory>
#include <cstdlib>
#include <fstream>
#include <exception>

namespace {

// The production switch is cached on first small projection; tests never
// mutate it. Run off/on comparisons in separate processes.
const char* small_mma_prefetch_setting() {
  const char* value=std::getenv("MIRAGE_V41_NVFP4_SMALL_MMA_PREFETCH");
  return !value?"unset":std::strcmp(value,"1")==0?"1":std::strcmp(value,"0")==0?"0":"other";
}

void test_native_routed_equivalence(const mirage::PackageKernelDescriptor& package,
                                   const mirage::ResidentNodeDescriptorV1& node,
                                   const mirage::RoutedDomainDescriptorV1& domain,
                                   void* instance, bool mapped_weights = false);

void test_batched_owner_m1(const mirage::PackageKernelDescriptor& package,
                           const mirage::ResidentNodeDescriptorV1& node,
                           const mirage::RoutedDomainDescriptorV1& domain);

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

mirage::PackageKernelDescriptor owner_package(
    std::array<mirage::TensorViewDescriptor,12>& views,std::size_t capacity) {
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
  return {
      "deepseek_v41.nvfp4_routed_expert.v1", "sm_121",
      "nvfp4-e2m1-e4m3-group16-w4a4-v1", 19'910'656, 11'149'568,
      views.data(), views.size(), 4096, capacity};
}

void test_plugin_identity_and_fail_closed_launch() {
  const auto& plugin = mirage::backends::deepseek_v41_ffn::nvfp4_routed_plugin();
  assert(std::strcmp(plugin.plugin_id, "mirage.deepseek_v41.nvfp4.routed.v1") == 0);
  assert(plugin.kernel_count == 1);
  assert(std::strcmp(plugin.kernel_ids[0], "deepseek_v41.nvfp4_routed_expert.v1") == 0);
  std::array<mirage::TensorViewDescriptor, 12> views{};
  auto good=owner_package(views,2);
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
  const char* stage_env = std::getenv("MIRAGE_V41_NVFP4_STAGE_W2");
  const bool had_stage_env = stage_env != nullptr;
  const std::string saved_stage_env = stage_env == nullptr ? "" : stage_env;
  assert(unsetenv("MIRAGE_V41_NVFP4_STAGE_W2") == 0);
  test_native_routed_equivalence(good, node, domain, instance);
  assert(setenv("MIRAGE_V41_NVFP4_STAGE_W2", "1", 1) == 0);
  test_native_routed_equivalence(good, node, domain, instance, true);
  if (had_stage_env) assert(setenv("MIRAGE_V41_NVFP4_STAGE_W2", saved_stage_env.c_str(), 1) == 0);
  else assert(unsetenv("MIRAGE_V41_NVFP4_STAGE_W2") == 0);
  test_batched_owner_m1(good, node, domain);
  plugin.destroy(instance);
}

struct DeviceBuffer {
  void* allocation{};
  void* data{};
  bool mapped{};
  explicit DeviceBuffer(std::size_t bytes, bool mapped_weights = false) : mapped(mapped_weights) {
    void* alias{};
    if (mapped) {
      assert(cudaHostAlloc(&allocation, bytes + 4095,
          cudaHostAllocMapped | cudaHostAllocWriteCombined) == cudaSuccess);
      assert(cudaHostGetDevicePointer(&alias, allocation, 0) == cudaSuccess);
    } else {
      assert(cudaMalloc(&allocation, bytes + 4095) == cudaSuccess);
      alias = allocation;
    }
    data = reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(alias) + 4095) &
                                   ~std::uintptr_t(4095));
    assert(cudaMemset(data, 0, bytes) == cudaSuccess);
  }
  ~DeviceBuffer() { if (mapped) cudaFreeHost(allocation); else cudaFree(allocation); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  template <class T> T* as() { return static_cast<T*>(data); }
};

// Independent glue reference, including the route-weight placement used by
// the admitted V4.1 FFN. A non-unit weight must precede quantization for W2.
__global__ void reference_weighted_swiglu(const __nv_bfloat16* gate,
                                        const __nv_bfloat16* up,
                                        const float* weight,
                                        __nv_bfloat16* result) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 2304) {
    const float g = fminf(__bfloat162float(gate[i]), 10.0f);
    const float u = fminf(fmaxf(__bfloat162float(up[i]), -10.0f), 10.0f);
    result[i] = __float2bfloat16_rn(
        __fmul_rn(*weight, __fmul_rn(g / (1.0f + expf(-g)), u)));
  }
}

void test_row_weighted_swiglu() {
  namespace nv = mirage::backends::deepseek_v41_ffn;
  const auto check = [](cudaError_t status) { assert(status == cudaSuccess); };
  constexpr int max_rows = 512, columns = 2304;
  const std::size_t count = max_rows * columns;
  DeviceBuffer gate(count * 2), up(count * 2), weights(max_rows * 4),
      reference(count * 2), output(count * 2);
  std::vector<__nv_bfloat16> host_gate(count), host_up(count), expected(count), actual(count);
  std::vector<float> host_weights(max_rows);
  for (int row = 0; row < max_rows; ++row) {
    host_weights[row] = .25f + row / 2048.0f;
    for (int col = 0; col < columns; ++col) {
      host_gate[row * columns + col] = __float2bfloat16_rn((col % 83 - 41) / 2.0f + row / 128.0f);
      host_up[row * columns + col] = __float2bfloat16_rn((col % 79 - 39) / 2.0f - row / 256.0f);
    }
  }
  check(cudaMemcpy(gate.data, host_gate.data(), count * 2, cudaMemcpyHostToDevice));
  check(cudaMemcpy(up.data, host_up.data(), count * 2, cudaMemcpyHostToDevice));
  check(cudaMemcpy(weights.data, host_weights.data(), max_rows * 4, cudaMemcpyHostToDevice));
  // Existing admitted scalar-weight API is the reference for each row,
  // including clipping, two RN multiplies and the final BF16 conversion.
  for (int row = 0; row < max_rows; ++row)
    check(nv::nvfp4_weighted_swiglu(gate.as<__nv_bfloat16>() + row * columns,
        up.as<__nv_bfloat16>() + row * columns, weights.as<float>() + row,
        reference.as<__nv_bfloat16>() + row * columns, columns, nullptr));
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(expected.data(), reference.data, count * 2, cudaMemcpyDeviceToHost));
  for (const int rows : {1, 16, 17, 128, 512}) {
    for (int repeat = 0; repeat < 2; ++repeat) {
      check(cudaMemset(output.data, 0x7f, count * 2));
      check(nv::nvfp4_row_weighted_swiglu(gate.as<__nv_bfloat16>(), up.as<__nv_bfloat16>(),
          weights.as<float>(), output.as<__nv_bfloat16>(), rows, columns, nullptr));
      check(cudaDeviceSynchronize());
      check(cudaMemcpy(actual.data(), output.data, rows * columns * 2, cudaMemcpyDeviceToHost));
      assert(std::memcmp(actual.data(), expected.data(), rows * columns * 2) == 0);
    }
  }
  // A row width crossing a block boundary exercises the row index division,
  // rather than accidentally giving each CUDA block a single route weight.
  constexpr int odd_columns = 73, odd_rows = 17;
  for (int row = 0; row < odd_rows; ++row)
    check(nv::nvfp4_weighted_swiglu(gate.as<__nv_bfloat16>() + row * odd_columns,
        up.as<__nv_bfloat16>() + row * odd_columns, weights.as<float>() + row,
        reference.as<__nv_bfloat16>() + row * odd_columns, odd_columns, nullptr));
  check(nv::nvfp4_row_weighted_swiglu(gate.as<__nv_bfloat16>(), up.as<__nv_bfloat16>(),
      weights.as<float>(), output.as<__nv_bfloat16>(), odd_rows, odd_columns, nullptr));
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(expected.data(), reference.data, odd_rows * odd_columns * 2, cudaMemcpyDeviceToHost));
  check(cudaMemcpy(actual.data(), output.data, odd_rows * odd_columns * 2, cudaMemcpyDeviceToHost));
  assert(std::memcmp(actual.data(), expected.data(), odd_rows * odd_columns * 2) == 0);
  for (const auto shape : {std::array<int, 2>{0, columns}, {513, columns},
                          {1, 0}, {1, 5121}, {512, std::numeric_limits<int>::max()}})
    assert(nv::nvfp4_row_weighted_swiglu(gate.as<__nv_bfloat16>(), up.as<__nv_bfloat16>(),
        weights.as<float>(), output.as<__nv_bfloat16>(), shape[0], shape[1], nullptr) == cudaErrorInvalidValue);
  assert(nv::nvfp4_row_weighted_swiglu(nullptr, up.as<__nv_bfloat16>(), weights.as<float>(),
      output.as<__nv_bfloat16>(), 1, columns, nullptr) == cudaErrorInvalidValue);
  assert(nv::nvfp4_row_weighted_swiglu(gate.as<__nv_bfloat16>(), nullptr, weights.as<float>(),
      output.as<__nv_bfloat16>(), 1, columns, nullptr) == cudaErrorInvalidValue);
  assert(nv::nvfp4_row_weighted_swiglu(gate.as<__nv_bfloat16>(), up.as<__nv_bfloat16>(), nullptr,
      output.as<__nv_bfloat16>(), 1, columns, nullptr) == cudaErrorInvalidValue);
  assert(nv::nvfp4_row_weighted_swiglu(gate.as<__nv_bfloat16>(), up.as<__nv_bfloat16>(), weights.as<float>(),
      nullptr, 1, columns, nullptr) == cudaErrorInvalidValue);
  // Reject nonfinite inputs before fminf/fmaxf could turn them into finite
  // clipping limits. Other rows still use their own independent weights.
  host_gate[17 * columns + 3] = __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN());
  host_up[126 * columns + 4] = __float2bfloat16_rn(std::numeric_limits<float>::infinity());
  host_weights[511] = std::numeric_limits<float>::infinity();
  check(cudaMemcpy(gate.data, host_gate.data(), count * 2, cudaMemcpyHostToDevice));
  check(cudaMemcpy(up.data, host_up.data(), count * 2, cudaMemcpyHostToDevice));
  check(cudaMemcpy(weights.data, host_weights.data(), max_rows * 4, cudaMemcpyHostToDevice));
  check(nv::nvfp4_row_weighted_swiglu(gate.as<__nv_bfloat16>(), up.as<__nv_bfloat16>(),
      weights.as<float>(), output.as<__nv_bfloat16>(), max_rows, columns, nullptr));
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(actual.data(), output.data, count * 2, cudaMemcpyDeviceToHost));
  assert(std::isnan(__bfloat162float(actual[17 * columns + 3])));
  assert(std::isnan(__bfloat162float(actual[126 * columns + 4])));
  for (int col = 0; col < columns; ++col)
    assert(std::isnan(__bfloat162float(actual[511 * columns + col])));
  assert(std::isfinite(__bfloat162float(actual[18 * columns + 3])));
}

void test_native_routed_equivalence(const mirage::PackageKernelDescriptor& package,
                                   const mirage::ResidentNodeDescriptorV1& node,
                                   const mirage::RoutedDomainDescriptorV1& domain,
                                   void* instance, bool mapped_weights) {
  namespace nv = mirage::backends::deepseek_v41_ffn;
  const auto check = [](cudaError_t status) { assert(status == cudaSuccess); };
  constexpr int rows = 2, hidden = 5120, intermediate = 2304;
  constexpr std::size_t span = 6'635'528;
  std::vector<unsigned char> host_block(package.slot_bytes, 0);
  for (int projection = 0; projection < 3; ++projection) {
    auto* base = host_block.data() + projection * span;
    std::fill(base, base + 5'898'240, 0x22);
    if (projection == 1) {
      // Only the second half of each logical W2 row contributes. Using the
      // packed width 1152 as K would read a different matrix and truncate h.
      for (int row = 0; row < hidden; ++row)
        std::fill(base + row * (intermediate / 2),
                  base + row * (intermediate / 2) + intermediate / 4, 0);
    }
    std::fill(base + 5'898'240, base + 6'635'520, 0x38); // E4M3 scale 1
    const float scale = projection == 2 ? 1.0f / 8192 : 1.0f / 4096;
    const float input_scale = projection == 2 ? 1.0f / 128 : 1.0f / 256;
    std::memcpy(base + 6'635'520, &scale, sizeof(float));
    std::memcpy(base + 6'635'524, &input_scale, sizeof(float));
  }
  DeviceBuffer block(package.slot_bytes, mapped_weights), x(rows * hidden * 2), weights(rows * 6 * 4),
      ids(rows * 6 * 4), partial(rows * hidden * 4), workspace(node.workspace_bytes),
      gate(intermediate * 2), up(intermediate * 2), activation(intermediate * 2),
      down(hidden * 2), projection_workspace(package.workspace_bytes_per_token);
  check(cudaMemcpy(block.data, host_block.data(), host_block.size(), cudaMemcpyDefault));
  std::vector<__nv_bfloat16> host_x(rows * hidden);
  for (int row = 0; row < rows; ++row)
    for (int col = 0; col < hidden; ++col)
      host_x[row * hidden + col] = __float2bfloat16_rn((col % 5 + 1) * (row + 1) / 16.0f);
  const std::array<float, rows * 6> host_weights{
      .375f, .125f, .125f, .125f, .125f, .125f,
      .6875f, .0625f, .0625f, .0625f, .0625f, .0625f};
  const std::array<std::int32_t, rows * 6> host_ids{
      0, 192, 193, 194, 195, 196, 0, 192, 193, 194, 195, 196};
  check(cudaMemcpy(x.data, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice));
  check(cudaMemcpy(weights.data, host_weights.data(), sizeof(host_weights), cudaMemcpyHostToDevice));
  check(cudaMemcpy(ids.data, host_ids.data(), sizeof(host_ids), cudaMemcpyHostToDevice));
  cudaStream_t stream{};
  check(cudaStreamCreate(&stream));
  auto view = [&](int projection) {
    const auto* base = block.as<unsigned char>() + projection * span;
    return nv::Nvfp4ProjectionView{base, base + 5'898'240,
        reinterpret_cast<const float*>(base + 6'635'520),
        reinterpret_cast<const float*>(base + 6'635'524),
        projection == 1 ? hidden : intermediate,
        projection == 1 ? intermediate : hidden};
  };
  std::vector<float> expected(rows * hidden);
  for (int row = 0; row < rows; ++row) {
    check(nv::nvfp4_project(x.as<__nv_bfloat16>() + row * hidden, 1, view(0),
                            gate.as<__nv_bfloat16>(), projection_workspace.data,
                            package.workspace_bytes_per_token, stream));
    check(nv::nvfp4_project(x.as<__nv_bfloat16>() + row * hidden, 1, view(2),
                            up.as<__nv_bfloat16>(), projection_workspace.data,
                            package.workspace_bytes_per_token, stream));
    reference_weighted_swiglu<<<9, 256, 0, stream>>>(gate.as<__nv_bfloat16>(),
        up.as<__nv_bfloat16>(), weights.as<float>() + row * 6, activation.as<__nv_bfloat16>());
    check(cudaGetLastError());
    check(nv::nvfp4_project(activation.as<__nv_bfloat16>(), 1, view(1),
                            down.as<__nv_bfloat16>(), projection_workspace.data,
                            package.workspace_bytes_per_token, stream));
    check(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> reference(hidden);
    check(cudaMemcpy(reference.data(), down.data, hidden * 2, cudaMemcpyDeviceToHost));
    for (int col = 0; col < hidden; ++col) {
      expected[row * hidden + col] = __bfloat162float(reference[col]);
      assert(std::isfinite(expected[row * hidden + col]) && expected[row * hidden + col] > 0);
    }
  }
  const std::array<mirage::RoutedExpertBindingV1, rows> routes{{
      {0, 0, 0, 1, block.data, package.slot_bytes},
      {0, 0, 0, 1, block.data, package.slot_bytes}}};
  const std::array<std::uint32_t, rows> ordinals{0, 6}, expert_ids{0, 0};
  nv::RoutedOwnerSubsetLaunch request{&node, &domain, routes.data(), ordinals.data(),
      expert_ids.data(), rows, rows, 0, x.data, weights.data, partial.data,
      workspace.data, node.workspace_bytes, stream};
  for (int repeat = 0; repeat < 2; ++repeat) {
    assert(nv::launch_nvfp4_owner_subset(instance, request) == mirage::KernelStatusV1::success);
    check(cudaStreamSynchronize(stream));
    std::vector<float> actual(expected.size());
    check(cudaMemcpy(actual.data(), partial.data, actual.size() * 4, cudaMemcpyDeviceToHost));
    if (std::memcmp(actual.data(), expected.data(), actual.size() * 4) != 0) {
      std::fprintf(stderr, "NVFP4 routed reference mismatch: got %.9g expected %.9g\n",
                   actual.front(), expected.front());
      assert(false);
    }
  }
  // Exercise the actual prefill route/arrival/partial pipeline with the same
  // expert and non-unit weights, not just the projection primitive.
  const auto prefill_bytes = mirage_v41_prefill_ffn_workspace_bytes_for(
      V41ExpertBackend::nvfp4_v1, rows, 1024);
  DeviceBuffer prefill_workspace(prefill_bytes), branch(rows * hidden * 2), shared_weight(hidden * intermediate),
      shared_scale((hidden / 32) * (intermediate / 32));
  check(cudaMemset(shared_scale.data, 127, (hidden / 32) * (intermediate / 32)));
  MirageV41PrefillFfnWeights shared{};
  shared.shared_w1 = shared.shared_w2 = shared.shared_w3 = shared_weight.data;
  shared.shared_w1_scale = shared.shared_w2_scale = shared.shared_w3_scale = shared_scale.data;
  MirageV41PrefillFfn* ffn{};
  check(mirage_v41_prefill_ffn_create_for(V41ExpertBackend::nvfp4_v1, rows, 1024,
      1024, 0, prefill_workspace.data, prefill_bytes, &ffn));
  for (int repeat = 0; repeat < 2; ++repeat) {
    const MirageV41RowInterval interval{0, rows};
    std::array<std::uint32_t, 192> counts{};
    check(mirage_v41_prefill_ffn_route_with(ffn, &shared, x.data, &interval, 1,
        ids.as<std::int32_t>(), weights.as<float>(), counts.data(), stream));
    assert(counts[0] == rows);
    check(mirage_v41_prefill_ffn_expert(ffn, 0, block.data, stream));
    float* y{};
    std::size_t count{};
    check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream));
    check(cudaStreamSynchronize(stream));
    assert(count == expected.size());
    std::vector<float> actual(count);
    check(cudaMemcpy(actual.data(), y, count * 4, cudaMemcpyDeviceToHost));
    assert(std::memcmp(actual.data(), expected.data(), count * 4) == 0);
    check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream));
    check(cudaStreamSynchronize(stream));
  }
  // Three terms whose FP32 sum depends on order: +large, -large, tiny.
  // Top-k ordinals deliberately name experts [0,2,1], while canonical combine
  // orders [0,1,2]. Reverse arrival must not change either owner's partial.
  DeviceBuffer positive(package.slot_bytes), negative(package.slot_bytes), tiny(package.slot_bytes);
  for (int which = 0; which < 3; ++which) {
    auto payload = host_block;
    const float scale = which == 2 ? 1.0f / 67108864 : 4.0f;
    std::memcpy(payload.data() + span + 6'635'520, &scale, sizeof(scale));
    if (which == 1)
      for (std::size_t i = span; i < span + 5'898'240; ++i)
        if (payload[i] != 0) payload[i] = 0xaa; // E2M1 -1 in both nibbles
    auto* target = which == 0 ? positive.data : which == 1 ? negative.data : tiny.data;
    check(cudaMemcpy(target, payload.data(), payload.size(), cudaMemcpyHostToDevice));
  }
  const std::array<std::int32_t, rows * 6> shuffled_ids{
      0, 2, 1, 192, 193, 194, 192, 193, 194, 195, 196, 197};
  const std::array<float, rows * 6> shuffled_weights{
      .375f, .375f, .375f, 0, 0, 0, .25f, .25f, .125f, .125f, .125f, .125f};
  check(cudaMemcpy(ids.data, shuffled_ids.data(), sizeof(shuffled_ids), cudaMemcpyHostToDevice));
  check(cudaMemcpy(weights.data, shuffled_weights.data(), sizeof(shuffled_weights), cudaMemcpyHostToDevice));
  const std::array<mirage::RoutedExpertBindingV1, 3> shuffled_routes{{
      {0, 0, 0, 1, positive.data, package.slot_bytes},
      {0, 2, 2, 1, tiny.data, package.slot_bytes},
      {0, 1, 1, 1, negative.data, package.slot_bytes}}};
  const std::array<std::uint32_t, 3> shuffled_ordinals{0, 1, 2}, shuffled_experts{0, 2, 1};
  auto ordered_request = request;
  ordered_request.routes = shuffled_routes.data();
  ordered_request.ordinals = shuffled_ordinals.data();
  ordered_request.expected_expert_ids = shuffled_experts.data();
  ordered_request.route_count = 3;
  std::vector<float> ordered_expected(rows * hidden, 0);
  for (int col = 0; col < hidden; ++col) ordered_expected[col] = expected[col] / 16384.0f;
  assert(nv::launch_nvfp4_owner_subset(instance, ordered_request) == mirage::KernelStatusV1::success);
  std::vector<float> ordered_actual(rows * hidden);
  check(cudaMemcpy(ordered_actual.data(), partial.data, ordered_actual.size() * 4, cudaMemcpyDeviceToHost));
  assert(std::memcmp(ordered_actual.data(), ordered_expected.data(), ordered_actual.size() * 4) == 0);
  for (const auto arrival : {std::array<int, 3>{2, 1, 0}, std::array<int, 3>{0, 1, 2}}) {
    const MirageV41RowInterval interval{0, rows};
    std::array<std::uint32_t, 192> counts{};
    check(mirage_v41_prefill_ffn_route_with(ffn, &shared, x.data, &interval, 1,
        ids.as<std::int32_t>(), weights.as<float>(), counts.data(), stream));
    for (const auto expert : arrival)
      check(mirage_v41_prefill_ffn_expert(ffn, expert,
          expert == 0 ? positive.data : expert == 1 ? negative.data : tiny.data, stream));
    float* y{};
    std::size_t count{};
    check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(ordered_actual.data(), y, ordered_actual.size() * 4, cudaMemcpyDeviceToHost));
    assert(std::memcmp(ordered_actual.data(), ordered_expected.data(), ordered_actual.size() * 4) == 0);
    check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream));
    check(cudaStreamSynchronize(stream));
  }
  std::uint64_t small_staged_calls{};
  check(mirage_v41_prefill_ffn_debug_staged_w2(ffn, &small_staged_calls));
  assert(small_staged_calls == 0); // Two-row chunks retain the original path even with flag1.
  check(cudaMemcpy(ids.data, host_ids.data(), sizeof(host_ids), cudaMemcpyHostToDevice));
  check(cudaMemcpy(weights.data, host_weights.data(), sizeof(host_weights), cudaMemcpyHostToDevice));

  // A hot expert larger than the output ring forces side-stream combine and
  // reuse. Alternating source rows also detect a stale/device row-map read.
  constexpr int ring_rows = 1025;
  const auto ring_bytes = mirage_v41_prefill_ffn_workspace_bytes_for(
      V41ExpertBackend::nvfp4_v1, ring_rows, 1024);
  DeviceBuffer ring_workspace(ring_bytes), ring_x(ring_rows * hidden * 2),
      ring_ids(ring_rows * 6 * 4), ring_weights(ring_rows * 6 * 4), ring_branch(ring_rows * hidden * 2);
  std::vector<__nv_bfloat16> ring_host_x(ring_rows * hidden);
  std::vector<std::int32_t> ring_host_ids(ring_rows * 6);
  std::vector<float> ring_host_weights(ring_rows * 6), ring_expected(ring_rows * hidden);
  for (int row = 0; row < ring_rows; ++row) {
    // The last pair overwrites ring slot zero: give it a different result
    // from the old occupant so premature reuse cannot be hidden by equality.
    const int reference_row = row == ring_rows - 1 ? 1 : row % 2;
    std::copy_n(host_x.data() + reference_row * hidden, hidden, ring_host_x.data() + row * hidden);
    std::copy_n(host_ids.data() + reference_row * 6, 6, ring_host_ids.data() + row * 6);
    std::copy_n(host_weights.data() + reference_row * 6, 6, ring_host_weights.data() + row * 6);
    std::copy_n(expected.data() + reference_row * hidden, hidden, ring_expected.data() + row * hidden);
  }
  assert(std::memcmp(ring_expected.data(), ring_expected.data() + (ring_rows - 1) * hidden,
                     hidden * sizeof(float)) != 0);
  check(cudaMemcpy(ring_x.data, ring_host_x.data(), ring_host_x.size() * 2, cudaMemcpyHostToDevice));
  check(cudaMemcpy(ring_ids.data, ring_host_ids.data(), ring_host_ids.size() * 4, cudaMemcpyHostToDevice));
  check(cudaMemcpy(ring_weights.data, ring_host_weights.data(), ring_host_weights.size() * 4, cudaMemcpyHostToDevice));
  MirageV41PrefillFfn* ring_ffn{};
  check(mirage_v41_prefill_ffn_create_for(V41ExpertBackend::nvfp4_v1, ring_rows, 1024,
      1024, 0, ring_workspace.data, ring_bytes, &ring_ffn));
  for (const int routed_rows : {16, 17, 512, 513, ring_rows}) {
    for (int repeat = 0; repeat < 2; ++repeat) {
      const MirageV41RowInterval interval{0, routed_rows};
      std::array<std::uint32_t, 192> counts{};
      check(mirage_v41_prefill_ffn_route_with(ring_ffn, &shared, ring_x.data, &interval, 1,
          ring_ids.as<std::int32_t>(), ring_weights.as<float>(), counts.data(), stream));
      assert(counts[0] == static_cast<std::uint32_t>(routed_rows));
      check(mirage_v41_prefill_ffn_expert(ring_ffn, 0, block.data, stream));
      float* y{};
      std::size_t count{};
      check(mirage_v41_prefill_ffn_partial(ring_ffn, &y, &count, stream));
      check(cudaStreamSynchronize(stream));
      assert(count == static_cast<std::size_t>(routed_rows) * hidden);
      std::vector<float> actual(count);
      check(cudaMemcpy(actual.data(), y, count * 4, cudaMemcpyDeviceToHost));
      assert(std::memcmp(actual.data(), ring_expected.data(), count * 4) == 0);
      check(mirage_v41_prefill_ffn_finish(ring_ffn, nullptr, ring_branch.data, stream));
      check(cudaStreamSynchronize(stream));
    }
  }
  // Two 513-pair experts start at different ring offsets. Expert 1 must
  // split at slot 1024 (511 rows then 2), while expert 0 splits at M512.
  // Top-k order varies by row; reversed expert arrival must still combine
  // exactly like the admitted scalar owner entry in canonical expert order.
  const std::array<mirage::RoutedExpertBindingV1, 4> dual_routes{{
      {0, 0, 0, 1, block.data, package.slot_bytes},
      {0, 1, 1, 1, block.data, package.slot_bytes},
      {0, 1, 1, 1, block.data, package.slot_bytes},
      {0, 0, 0, 1, block.data, package.slot_bytes}}};
  const std::array<std::uint32_t, 4> dual_ordinals{0, 1, 6, 7}, dual_experts{0, 1, 1, 0};
  auto dual_request = request;
  dual_request.routes = dual_routes.data();
  dual_request.ordinals = dual_ordinals.data();
  dual_request.expected_expert_ids = dual_experts.data();
  dual_request.route_count = dual_routes.size();
  assert(nv::launch_nvfp4_owner_subset(instance, dual_request) == mirage::KernelStatusV1::success);
  check(cudaStreamSynchronize(stream));
  std::vector<float> dual_expected(rows * hidden);
  check(cudaMemcpy(dual_expected.data(), partial.data, dual_expected.size() * 4, cudaMemcpyDeviceToHost));
  for (int row = 0; row < ring_rows; ++row) {
    const int reference_row = row == ring_rows - 1 ? 1 : row % 2;
    ring_host_ids[row * 6] = reference_row == 0 ? 0 : 1;
    ring_host_ids[row * 6 + 1] = reference_row == 0 ? 1 : 0;
    for (int route = 2; route < 6; ++route) ring_host_ids[row * 6 + route] = 190 + route;
    std::copy_n(dual_expected.data() + reference_row * hidden, hidden, ring_expected.data() + row * hidden);
  }
  check(cudaMemcpy(ring_ids.data, ring_host_ids.data(), ring_host_ids.size() * 4, cudaMemcpyHostToDevice));
  for (const auto arrival : {std::array<int, 2>{1, 0}, std::array<int, 2>{0, 1}}) {
    const MirageV41RowInterval interval{0, 513};
    std::array<std::uint32_t, 192> counts{};
    check(mirage_v41_prefill_ffn_route_with(ring_ffn, &shared, ring_x.data, &interval, 1,
        ring_ids.as<std::int32_t>(), ring_weights.as<float>(), counts.data(), stream));
    assert(counts[0] == 513 && counts[1] == 513);
    for (const int expert : arrival)
      check(mirage_v41_prefill_ffn_expert(ring_ffn, expert, block.data, stream));
    float* y{};
    std::size_t count{};
    check(mirage_v41_prefill_ffn_partial(ring_ffn, &y, &count, stream));
    check(cudaStreamSynchronize(stream));
    assert(count == 513ULL * hidden);
    std::vector<float> actual(count);
    check(cudaMemcpy(actual.data(), y, count * 4, cudaMemcpyDeviceToHost));
    assert(std::memcmp(actual.data(), ring_expected.data(), count * 4) == 0);
    check(mirage_v41_prefill_ffn_finish(ring_ffn, nullptr, ring_branch.data, stream));
    check(cudaStreamSynchronize(stream));
  }
  std::uint64_t ring_staged_calls{};
  check(mirage_v41_prefill_ffn_debug_staged_w2(ring_ffn, &ring_staged_calls));
  const char* stage_setting = std::getenv("MIRAGE_V41_NVFP4_STAGE_W2");
  const bool stage_enabled = stage_setting != nullptr && std::strcmp(stage_setting, "1") == 0;
  assert(stage_enabled ? ring_staged_calls > 0 : ring_staged_calls == 0);
  // M17 uses the collective projection path. A bad gathered input or a bad
  // weight on its last row must fail admission before any partial is exposed.
  for (const float bad : {std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity()}) {
    for (const bool bad_weight : {false, true}) {
      std::vector<__nv_bfloat16> bad_x(ring_host_x.begin(), ring_host_x.begin() + 17 * hidden);
      std::vector<float> bad_weights(ring_host_weights.begin(), ring_host_weights.begin() + 17 * 6);
      if (bad_weight) bad_weights[16 * 6] = bad;
      else bad_x[16 * hidden] = __float2bfloat16_rn(bad);
      check(cudaMemcpy(ring_x.data, bad_x.data(), bad_x.size() * 2, cudaMemcpyHostToDevice));
      check(cudaMemcpy(ring_weights.data, bad_weights.data(), bad_weights.size() * 4, cudaMemcpyHostToDevice));
      const MirageV41RowInterval interval{0, 17};
      std::array<std::uint32_t, 192> counts{};
      check(mirage_v41_prefill_ffn_route_with(ring_ffn, &shared, ring_x.data, &interval, 1,
          ring_ids.as<std::int32_t>(), ring_weights.as<float>(), counts.data(), stream));
      check(mirage_v41_prefill_ffn_expert(ring_ffn, 0, block.data, stream));
      check(mirage_v41_prefill_ffn_expert(ring_ffn, 1, block.data, stream));
      float* y{};
      std::size_t count{};
      assert(mirage_v41_prefill_ffn_partial(ring_ffn, &y, &count, stream) != cudaSuccess);
      assert(y == nullptr && count == 0);
    }
  }
  check(cudaDeviceSynchronize());
  mirage_v41_prefill_ffn_destroy(ring_ffn);

  // Projection errors must survive SwiGLU clipping and be rejected before
  // partial()/finish() can publish a layer. fminf(NaN, limit) is finite.
  for (const auto bad : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
    host_x[0] = __float2bfloat16_rn(bad);
    check(cudaMemcpy(x.data, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice));
    assert(nv::launch_nvfp4_owner_subset(instance, request) == mirage::KernelStatusV1::launch_failure);
    const MirageV41RowInterval interval{0, rows};
    std::array<std::uint32_t, 192> counts{};
    check(mirage_v41_prefill_ffn_route_with(ffn, &shared, x.data, &interval, 1,
        ids.as<std::int32_t>(), weights.as<float>(), counts.data(), stream));
    check(mirage_v41_prefill_ffn_expert(ffn, 0, block.data, stream));
    float* y{};
    std::size_t count{};
    assert(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream) != cudaSuccess);
    assert(y == nullptr && count == 0);
  }
  check(cudaDeviceSynchronize());
  mirage_v41_prefill_ffn_destroy(ffn);
  check(cudaStreamDestroy(stream));
}

void test_batched_owner_m1(const mirage::PackageKernelDescriptor& package,
                           const mirage::ResidentNodeDescriptorV1& original_node,
                           const mirage::RoutedDomainDescriptorV1& domain) {
  namespace nv = mirage::backends::deepseek_v41_ffn;
  const auto check = [](cudaError_t status) { assert(status == cudaSuccess); };
  constexpr std::size_t hidden=5120, intermediate=2304, span=6'635'528;
  constexpr std::size_t batch_bytes=5'563'648, guard_bytes=256;
  const auto& plugin=nv::nvfp4_routed_plugin();
  std::array<std::unique_ptr<DeviceBuffer>,6> blocks;
  std::array<std::array<float,3>,6> input_scales{}, weight_scales{};
  for (int r=0;r<6;++r) {
    std::vector<unsigned char> payload(package.slot_bytes,0);
    for (int p=0;p<3;++p) {
      auto* base=payload.data()+p*span;
      std::fill(base,base+5'898'240,(p==1 && r==1)?0xaa:0x22);
      std::fill(base+5'898'240,base+6'635'520,0x38);
      // Routes 0/1 have opposite large down terms, route 2 a tiny term.
      // Later routes vary both calibrated scales, independently per projection.
      weight_scales[r][p]=p==1?(r<2?4.f:r==2?1.f/67108864:std::ldexp(1.f,-12-r)):
          std::ldexp(1.f,-12-(p==2?1:0)-(r>=3?r-2:0));
      input_scales[r][p]=std::ldexp(1.f,-8+(p==2?1:0)+(r>=3?r-2:0));
      std::memcpy(base+6'635'520,&weight_scales[r][p],4);
      std::memcpy(base+6'635'524,&input_scales[r][p],4);
    }
    blocks[r]=std::make_unique<DeviceBuffer>(package.slot_bytes);
    check(cudaMemcpy(blocks[r]->data,payload.data(),payload.size(),cudaMemcpyHostToDevice));
  }
  DeviceBuffer x(hidden*2), weights(6*4), partial(hidden*4+2*guard_bytes);
  std::vector<__nv_bfloat16> host_x(hidden);
  for (std::size_t i=0;i<hidden;++i) host_x[i]=__float2bfloat16_rn((int(i%13)-3)/32.f);
  const std::array<float,6> host_weights{-.25f,.125f,.375f,1.25f,.375f,.375f};
  check(cudaMemcpy(x.data,host_x.data(),hidden*2,cudaMemcpyHostToDevice));
  check(cudaMemcpy(weights.data,host_weights.data(),sizeof(host_weights),cudaMemcpyHostToDevice));
  cudaStream_t stream{};check(cudaStreamCreate(&stream));
  auto* output=partial.as<unsigned char>()+guard_bytes;
  const auto check_guard=[&](const void* address){
    std::array<unsigned char,guard_bytes> bytes{};
    check(cudaMemcpy(bytes.data(),address,bytes.size(),cudaMemcpyDeviceToHost));
    for (auto value:bytes) assert(value==0x5a);
  };
  const char* old=std::getenv("MIRAGE_V41_NVFP4_BATCHED_OWNER");
  const bool had_old=old!=nullptr;const std::string saved=old?old:"";
  for (const std::size_t capacity:{1U,2U,16U}) {
    auto local_package=package;local_package.workspace_max_tokens=capacity;
    std::array<mirage::RuntimeTensorDescriptorV1,3> inputs{};
    for (std::size_t i=0;i<inputs.size();++i) {
      inputs[i]=original_node.inputs[i];
      inputs[i].bytes=inputs[i].bytes/static_cast<std::size_t>(inputs[i].shape[0])*capacity;
      inputs[i].shape[0]=capacity;
    }
    auto tensor=original_node.outputs[0];
    tensor.bytes=capacity*hidden*4;tensor.shape[0]=capacity;
    auto node=original_node;node.inputs=inputs.data();node.outputs=&tensor;
    node.workspace_bytes=capacity*package.workspace_bytes_per_token;
    DeviceBuffer scratch(node.workspace_bytes+2*guard_bytes);
    auto* workspace=scratch.as<unsigned char>()+guard_bytes;
    const char* reason=nullptr;
    assert(setenv("MIRAGE_V41_NVFP4_BATCHED_OWNER","0",1)==0);
    auto* serial=plugin.create(nullptr,&local_package,&reason);assert(serial);
    assert(setenv("MIRAGE_V41_NVFP4_BATCHED_OWNER","1",1)==0);
    auto* batch=plugin.create(nullptr,&local_package,&reason);assert(batch);
    // Deferred finite check (production default): launches succeed and the
    // sticky flag reports the nonfinite partial at step completion instead.
    assert(setenv("MIRAGE_V41_NVFP4_SYNC_FINITE","0",1)==0);
    auto* deferred=plugin.create(nullptr,&local_package,&reason);assert(deferred);
    assert(setenv("MIRAGE_V41_NVFP4_SYNC_FINITE","1",1)==0);
    assert(plugin.validate_node(batch,&node,&domain,&reason));
    std::array<mirage::RoutedExpertBindingV1,6> routes{};
    std::array<std::uint32_t,6> ordinals{}, experts{};
    constexpr std::array<unsigned,6> arrival{2,0,1,5,4,3}, ordinal{5,2,4,0,3,1};
    nv::RoutedOwnerSubsetLaunch request{&node,&domain,routes.data(),ordinals.data(),experts.data(),
        0,1,0,x.data,weights.data,output,workspace,node.workspace_bytes,stream};
    const auto run=[&](void* instance,mirage::KernelStatusV1 expected){
      check(cudaMemset(scratch.data,0x5a,node.workspace_bytes+2*guard_bytes));
      check(cudaMemset(workspace,0xa5,node.workspace_bytes));
      check(cudaMemset(partial.data,0x5a,hidden*4+2*guard_bytes));
      assert(nv::launch_nvfp4_owner_subset(instance,request)==expected);
      check(cudaStreamSynchronize(stream));
      check_guard(scratch.data);check_guard(workspace+node.workspace_bytes);
      check_guard(partial.data);check_guard(output+hidden*4);
    };
    for (unsigned owner=0;owner<2;++owner) {
      request.owner=owner;
      for (unsigned i=0;i<6;++i) {
        const unsigned r=arrival[i];experts[i]=owner*192+r;ordinals[i]=ordinal[r];
        routes[i]={domain.layer_id,experts[i],r,1,blocks[r]->data,package.slot_bytes};
      }
      for (std::size_t count=0;count<=6;++count) {
        request.route_count=count;
        std::vector<float> expected(hidden),actual(hidden);
        run(serial,mirage::KernelStatusV1::success);
        check(cudaMemcpy(expected.data(),output,hidden*4,cudaMemcpyDeviceToHost));
        for (int reuse=0;reuse<2;++reuse) {
          run(batch,mirage::KernelStatusV1::success);
          check(cudaMemcpy(actual.data(),output,hidden*4,cudaMemcpyDeviceToHost));
          assert(std::memcmp(expected.data(),actual.data(),hidden*4)==0);
        }
        if (count==0) for (float value:actual) assert(value==0.f);
        if (count==3) for (float value:actual) assert(std::isfinite(value)&&value>0.f);
      }
    }
    if (capacity==1) {
      // Compare every packed/SFA slice with the scalar quantizer, including
      // its untouched physical padding. Route order is expert order, not arrival.
      constexpr std::size_t gate_a=256,gate_s=3'932'416,down_a=4'423'936;
      constexpr std::size_t down_s=5'308'672,activation=5'474'560;
      DeviceBuffer codes(128*hidden/2), scales(nv::nvfp4_scale_bytes(128,hidden)), error(256);
      for (unsigned r=0;r<6;++r) for (unsigned p=0;p<3;++p) {
        const int k=p==1?intermediate:hidden;
        const std::size_t a_bytes=128*k/2,s_bytes=nv::nvfp4_scale_bytes(128,k);
        const unsigned z=p==1?r:2*r+(p==2?1:0);
        const auto* input=p==1?reinterpret_cast<const __nv_bfloat16*>(workspace+activation)+r*intermediate:
                                  x.as<__nv_bfloat16>();
        const auto* scale=reinterpret_cast<const float*>(blocks[r]->as<unsigned char>()+p*span+6'635'524);
        check(cudaMemset(codes.data,0xa5,a_bytes));check(cudaMemset(scales.data,0xa5,s_bytes));
        check(cudaMemset(error.data,0,256));
        check(nv::nvfp4_quantize(input,1,k,scale,codes.data,scales.data,error.as<int>(),stream));
        check(cudaStreamSynchronize(stream));
        std::vector<unsigned char> expected(a_bytes),actual(a_bytes);
        check(cudaMemcpy(expected.data(),codes.data,a_bytes,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual.data(),workspace+(p==1?down_a:gate_a)+z*a_bytes,a_bytes,cudaMemcpyDeviceToHost));
        assert(expected==actual);
        expected.resize(s_bytes);actual.resize(s_bytes);
        check(cudaMemcpy(expected.data(),scales.data,s_bytes,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual.data(),workspace+(p==1?down_s:gate_s)+z*s_bytes,s_bytes,cudaMemcpyDeviceToHost));
        assert(expected==actual);
      }
      nv::Nvfp4OwnerBatchM1 native{};native.count=6;
      for (unsigned r=0;r<6;++r) {native.blocks[r]=blocks[r]->data;native.ordinals[r]=ordinal[r];}
      assert(nv::nvfp4_owner_batch_m1(x.as<__nv_bfloat16>(),weights.as<float>(),native,
          reinterpret_cast<float*>(output),workspace,batch_bytes+255,stream)==cudaErrorInvalidValue);
    }
    // Rejection and recovery use full subsets at both workspace boundaries.
    if (capacity==1 || capacity==16) {
      for (const float bad:{std::numeric_limits<float>::quiet_NaN(),
                           std::numeric_limits<float>::infinity()}) {
        host_x[0]=__float2bfloat16_rn(bad);
        check(cudaMemcpy(x.data,host_x.data(),hidden*2,cudaMemcpyHostToDevice));
        run(serial,mirage::KernelStatusV1::launch_failure);
        run(batch,mirage::KernelStatusV1::launch_failure);
        run(deferred,mirage::KernelStatusV1::success);
        assert(nv::nvfp4_owner_nonfinite(deferred) && !nv::nvfp4_owner_nonfinite(deferred));
        host_x[0]=__float2bfloat16_rn(-3/32.f);
        check(cudaMemcpy(x.data,host_x.data(),hidden*2,cudaMemcpyHostToDevice));
        run(deferred,mirage::KernelStatusV1::success);
        assert(!nv::nvfp4_owner_nonfinite(deferred));
        for (int p=0;p<3;++p) for (int which=0;which<2;++which) {
          auto* scale=blocks[5]->as<unsigned char>()+p*span+6'635'520+which*4;
          check(cudaMemcpy(scale,&bad,4,cudaMemcpyHostToDevice));
          run(serial,mirage::KernelStatusV1::launch_failure);
          run(batch,mirage::KernelStatusV1::launch_failure);
          const float good=which==0?weight_scales[5][p]:input_scales[5][p];
          check(cudaMemcpy(scale,&good,4,cudaMemcpyHostToDevice));
          run(batch,mirage::KernelStatusV1::success);
        }
        check(cudaMemcpy(weights.as<float>()+ordinal[5],&bad,4,cudaMemcpyHostToDevice));
        run(serial,mirage::KernelStatusV1::launch_failure);
        run(batch,mirage::KernelStatusV1::launch_failure);
        check(cudaMemcpy(weights.data,host_weights.data(),sizeof(host_weights),cudaMemcpyHostToDevice));
        run(batch,mirage::KernelStatusV1::success);
      }
      const auto good_generation=routes[0].expected_generation;routes[0].expected_generation=0;
      run(serial,mirage::KernelStatusV1::invalid_launch);run(batch,mirage::KernelStatusV1::invalid_launch);
      routes[0].expected_generation=good_generation;
      const auto good_ordinal=ordinals[0];ordinals[0]=6;
      run(serial,mirage::KernelStatusV1::invalid_launch);run(batch,mirage::KernelStatusV1::invalid_launch);
      ordinals[0]=good_ordinal;
      run(batch,mirage::KernelStatusV1::success);
      // Unused scratch between the compact batch and final finite flag stays untouched.
      std::array<unsigned char,guard_bytes> unused{};
      check(cudaMemcpy(unused.data(),workspace+batch_bytes,unused.size(),cudaMemcpyDeviceToHost));
      for (auto value:unused) assert(value==0xa5);
    }
    plugin.destroy(batch);plugin.destroy(serial);plugin.destroy(deferred);
  }
  if (had_old) assert(setenv("MIRAGE_V41_NVFP4_BATCHED_OWNER",saved.c_str(),1)==0);
  else assert(unsetenv("MIRAGE_V41_NVFP4_BATCHED_OWNER")==0);
  check(cudaStreamDestroy(stream));
}

void test_packed_projection_alignment() {
  namespace nv = mirage::backends::deepseek_v41_ffn;
  const auto check = [](cudaError_t status) { assert(status == cudaSuccess); };
  constexpr int max_rows = 512, n = 128, k = 256;
  const std::size_t weight_bytes = n * k / 2;
  const std::size_t scale_bytes = nv::nvfp4_scale_bytes(n, k);
  const std::size_t scratch_bytes = nv::nvfp4_projection_workspace_bytes(max_rows, n, k);
  DeviceBuffer input(max_rows * k * 2), aligned_weight(weight_bytes), aligned_scale(scale_bytes),
      packed_weight(weight_bytes + 8), packed_scale(scale_bytes + 8), weight_scale(4), input_scale(4),
      indices(max_rows * 4), reference(max_rows * n * 2), output(max_rows * n * 2), scratch(scratch_bytes);
  auto* weight8 = packed_weight.as<unsigned char>() + 8;
  auto* scale8 = packed_scale.as<unsigned char>() + 8;
  assert(reinterpret_cast<std::uintptr_t>(weight8) % 16 == 8);
  assert(reinterpret_cast<std::uintptr_t>(scale8) % 16 == 8);
  std::vector<__nv_bfloat16> host_input(max_rows * k), scalar_reference(max_rows * n),
      expected(max_rows * n), actual(max_rows * n);
  std::vector<unsigned char> host_weight(weight_bytes), host_scale(scale_bytes, 0);
  std::vector<int> host_indices(max_rows);
  for (int row = 0; row < max_rows; ++row) {
    host_indices[row] = max_rows - 1 - row;
    for (int col = 0; col < k; ++col)
      host_input[row * k + col] = __float2bfloat16_rn(
          ((col % 17) - 8) / 16.0f * (1.0f + (row % 31) / 16.0f) + (row / 31 + 1) / 128.0f);
    host_input[row * k] = __float2bfloat16_rn((row % 128 + 1) / 128.0f);
    host_input[row * k + 1] = __float2bfloat16_rn((row / 128 + 1) / 16.0f);
  }
  for (int row = 0; row < n; ++row) {
    for (int packed = 0; packed < k / 2; ++packed)
      host_weight[row * (k / 2) + packed] = (row + packed) % 3 == 0 ? 0x21 : 0x32;
    for (int group = 0; group < k / 16; ++group)
      host_scale[nv::nvfp4_scale_offset(row, group, n, k)] = 0x30 + ((row + group) % 3) * 8;
  }
  check(cudaMemcpy(input.data, host_input.data(), host_input.size() * 2, cudaMemcpyHostToDevice));
  check(cudaMemcpy(indices.data, host_indices.data(), host_indices.size() * 4, cudaMemcpyHostToDevice));
  check(cudaMemcpy(aligned_weight.data, host_weight.data(), weight_bytes, cudaMemcpyHostToDevice));
  check(cudaMemcpy(weight8, host_weight.data(), weight_bytes, cudaMemcpyHostToDevice));
  check(cudaMemcpy(aligned_scale.data, host_scale.data(), scale_bytes, cudaMemcpyHostToDevice));
  check(cudaMemcpy(scale8, host_scale.data(), scale_bytes, cudaMemcpyHostToDevice));
  constexpr float weight_scale_value = .25f, input_scale_value = .5f;
  check(cudaMemcpy(weight_scale.data, &weight_scale_value, 4, cudaMemcpyHostToDevice));
  check(cudaMemcpy(input_scale.data, &input_scale_value, 4, cudaMemcpyHostToDevice));
  const nv::Nvfp4ProjectionView aligned{aligned_weight.data, aligned_scale.data,
      weight_scale.as<float>(), input_scale.as<float>(), n, k};
  auto weight_misaligned = aligned, scale_misaligned = aligned, both_misaligned = aligned;
  weight_misaligned.weight = both_misaligned.weight = weight8;
  scale_misaligned.block_scale = both_misaligned.block_scale = scale8;
  // Admitted M1 native atom, with identical bytes/scales to every legal
  // packed view. Distinct activation/scales expose wrong tile row coordinates.
  for (int row = 0; row < max_rows; ++row)
    check(nv::nvfp4_project(input.as<__nv_bfloat16>() + row * k, 1, aligned,
        reference.as<__nv_bfloat16>() + row * n, scratch.data, scratch_bytes, nullptr));
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(scalar_reference.data(), reference.data, scalar_reference.size() * 2, cudaMemcpyDeviceToHost));
  for (const bool gathered : {false, true}) {
    for (int row = 0; row < max_rows; ++row)
      std::copy_n(scalar_reference.data() + (gathered ? host_indices[row] : row) * n,
                  n, expected.data() + row * n);
    for (const int rows : {1, 2, 8, 15, 16, 17, 128, 512}) {
      for (const auto view : {aligned, weight_misaligned, scale_misaligned, both_misaligned}) {
        for (int repeat = 0; repeat < 2; ++repeat) {
          check(cudaMemset(output.data, 0x7f, max_rows * n * 2));
          check(nv::nvfp4_project_gathered(input.as<__nv_bfloat16>(), max_rows,
              gathered ? indices.as<int>() : nullptr, rows, view, output.as<__nv_bfloat16>(),
              scratch.data, scratch_bytes, nullptr));
          check(cudaDeviceSynchronize());
          check(cudaMemcpy(actual.data(), output.data, rows * n * 2, cudaMemcpyDeviceToHost));
          assert(std::memcmp(actual.data(), expected.data(), rows * n * 2) == 0);
        }
      }
    }
  }
  for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    host_input[16 * k] = __float2bfloat16_rn(bad);
    check(cudaMemcpy(input.data, host_input.data(), host_input.size() * 2, cudaMemcpyHostToDevice));
    check(nv::nvfp4_project(input.as<__nv_bfloat16>(), 17, both_misaligned,
        output.as<__nv_bfloat16>(), scratch.data, scratch_bytes, nullptr));
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(actual.data(), output.data, 17 * n * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 17 * n; ++i) assert(std::isnan(__bfloat162float(actual[i])));
  }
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

// Optional synthetic one-expert route/expert/partial benchmark. Allocations,
// scalar reference, downloads, comparison and finish are outside the timers.
// Keep this separate from the default correctness gate and its run time.
struct PrefillBenchmarkFailure {
  const char* stage;
  int cuda_status;
};

void benchmark_cuda(cudaError_t status, const char* stage) {
  if (status != cudaSuccess) throw PrefillBenchmarkFailure{stage, static_cast<int>(status)};
}

struct PrefillBenchmarkResources {
  std::vector<void*> allocations;
  cudaStream_t stream{};
  cudaEvent_t start{}, stop{};
  MirageV41PrefillFfn* ffn{};
  void* allocate(std::size_t bytes) {
    void* allocation{};
    benchmark_cuda(cudaMalloc(&allocation, bytes + 4095), "allocate");
    allocations.push_back(allocation);
    auto* aligned = reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(allocation) + 4095) &
                                           ~std::uintptr_t(4095));
    benchmark_cuda(cudaMemset(aligned, 0, bytes), "initialize_allocation");
    return aligned;
  }
  ~PrefillBenchmarkResources() {
    cudaDeviceSynchronize();
    mirage_v41_prefill_ffn_destroy(ffn);
    if (stop) cudaEventDestroy(stop);
    if (start) cudaEventDestroy(start);
    if (stream) cudaStreamDestroy(stream);
    for (void* allocation : allocations) cudaFree(allocation);
  }
};

std::uint64_t benchmark_hash(const void* data, std::size_t bytes) {
  const auto* values = static_cast<const unsigned char*>(data);
  std::uint64_t result = 14695981039346656037ULL;
  for (std::size_t i = 0; i < bytes; ++i) result = (result ^ values[i]) * 1099511628211ULL;
  return result;
}

bool benchmark_prefill_case(int rows) {
  namespace nv = mirage::backends::deepseek_v41_ffn;
  constexpr int hidden = 5120, intermediate = 2304, ring = 1024;
  constexpr std::size_t span = 6'635'528, slot_bytes = 19'910'656;
  // repeat -2 is setup/reference, -1 is the single fixed priming operation.
  int repeat = -2;
  std::printf("{\"benchmark\":\"nvfp4_prefill_one_expert_v1\",\"kind\":\"case_begin\","
              "\"rows\":%d,\"prime_runs\":1,\"measured_runs\":3}\n", rows);
  std::fflush(stdout);
  try {
    PrefillBenchmarkResources resources;
    benchmark_cuda(cudaStreamCreate(&resources.stream), "create_stream");
    benchmark_cuda(cudaEventCreate(&resources.start), "create_start_event");
    benchmark_cuda(cudaEventCreate(&resources.stop), "create_stop_event");
    const auto stream = resources.stream;
    std::vector<unsigned char> host_block(slot_bytes, 0);
    for (int projection = 0; projection < 3; ++projection) {
      auto* base = host_block.data() + projection * span;
      std::fill(base, base + 5'898'240, 0x22);
      if (projection == 1) {
        // Retain the admitted fixture's second-half W2 K regression coverage.
        for (int row = 0; row < hidden; ++row)
          std::fill(base + row * (intermediate / 2),
                    base + row * (intermediate / 2) + intermediate / 4, 0);
      }
      std::fill(base + 5'898'240, base + 6'635'520, 0x38);
      const float scale = projection == 2 ? 1.0f / 8192 : 1.0f / 4096;
      const float input_scale = projection == 2 ? 1.0f / 128 : 1.0f / 256;
      std::memcpy(base + 6'635'520, &scale, sizeof(float));
      std::memcpy(base + 6'635'524, &input_scale, sizeof(float));
    }
    std::vector<__nv_bfloat16> host_x(static_cast<std::size_t>(rows) * hidden);
    std::vector<std::int32_t> host_ids(rows * 6);
    std::vector<float> host_weights(rows * 6);
    for (int row = 0; row < rows; ++row) {
      for (int col = 0; col < hidden; ++col)
        host_x[row * hidden + col] = __float2bfloat16_rn(
            (col % 7 + 1 + row % 11) / 64.0f + (row / 11) / 256.0f);
      // Two exact BF16 integer codes make every input row distinct, even
      // where rounding of the main pattern happens to coincide.
      host_x[row * hidden] = __float2bfloat16_rn((row % 128 + 1) / 128.0f);
      host_x[row * hidden + 1] = __float2bfloat16_rn((row / 128 + 1) / 16.0f);
      const float weight = .25f + row / 2048.0f;
      for (int route = 0; route < 6; ++route) {
        host_ids[row * 6 + route] = route == 0 ? 0 : 191 + route;
        host_weights[row * 6 + route] = route == 0 ? weight : (1.0f - weight) / 5.0f;
      }
    }
    auto* block = static_cast<unsigned char*>(resources.allocate(slot_bytes));
    auto* x = static_cast<__nv_bfloat16*>(resources.allocate(host_x.size() * 2));
    auto* ids = static_cast<std::int32_t*>(resources.allocate(host_ids.size() * 4));
    auto* weights = static_cast<float*>(resources.allocate(host_weights.size() * 4));
    auto* gate = static_cast<__nv_bfloat16*>(resources.allocate(intermediate * 2));
    auto* up = static_cast<__nv_bfloat16*>(resources.allocate(intermediate * 2));
    auto* activation = static_cast<__nv_bfloat16*>(resources.allocate(intermediate * 2));
    auto* reference = static_cast<__nv_bfloat16*>(resources.allocate(host_x.size() * 2));
    const auto scratch_bytes = std::max(nv::nvfp4_projection_workspace_bytes(1, intermediate, hidden),
                                      nv::nvfp4_projection_workspace_bytes(1, hidden, intermediate));
    void* scratch = resources.allocate(scratch_bytes);
    benchmark_cuda(cudaMemcpy(block, host_block.data(), slot_bytes, cudaMemcpyHostToDevice), "copy_expert");
    benchmark_cuda(cudaMemcpy(x, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice), "copy_input");
    benchmark_cuda(cudaMemcpy(ids, host_ids.data(), host_ids.size() * 4, cudaMemcpyHostToDevice), "copy_routes");
    benchmark_cuda(cudaMemcpy(weights, host_weights.data(), host_weights.size() * 4,
                              cudaMemcpyHostToDevice), "copy_weights");
    auto view = [&](int projection) {
      const auto* base = block + projection * span;
      return nv::Nvfp4ProjectionView{base, base + 5'898'240,
          reinterpret_cast<const float*>(base + 6'635'520),
          reinterpret_cast<const float*>(base + 6'635'524),
          projection == 1 ? hidden : intermediate,
          projection == 1 ? intermediate : hidden};
    };
    // Admitted M=1 projections plus the existing independent glue reference;
    // do not derive expected bytes from the production prefill dispatcher.
    for (int row = 0; row < rows; ++row) {
      benchmark_cuda(nv::nvfp4_project(x + row * hidden, 1, view(0), gate,
                      scratch, scratch_bytes, stream), "reference_w1");
      benchmark_cuda(nv::nvfp4_project(x + row * hidden, 1, view(2), up,
                      scratch, scratch_bytes, stream), "reference_w3");
      reference_weighted_swiglu<<<9, 256, 0, stream>>>(gate, up, weights + row * 6, activation);
      benchmark_cuda(cudaGetLastError(), "reference_swiglu");
      benchmark_cuda(nv::nvfp4_project(activation, 1, view(1), reference + row * hidden,
                      scratch, scratch_bytes, stream), "reference_w2");
    }
    benchmark_cuda(cudaStreamSynchronize(stream), "reference_sync");
    std::vector<__nv_bfloat16> host_reference(host_x.size());
    benchmark_cuda(cudaMemcpy(host_reference.data(), reference, host_reference.size() * 2,
                              cudaMemcpyDeviceToHost), "copy_reference");
    std::vector<float> expected(host_reference.size()), actual(host_reference.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      expected[i] = __bfloat162float(host_reference[i]);
      if (!std::isfinite(expected[i]) || expected[i] <= 0)
        throw PrefillBenchmarkFailure{"reference_nonpositive_or_nonfinite", 0};
    }
    if (rows > ring && std::memcmp(expected.data(), expected.data() + ring * hidden,
                                  hidden * sizeof(float)) == 0)
      throw PrefillBenchmarkFailure{"ring_tail_fixture_not_distinct", 0};
    const auto workspace_bytes = mirage_v41_prefill_ffn_workspace_bytes_for(
        V41ExpertBackend::nvfp4_v1, rows, ring);
    if (workspace_bytes == 0) throw PrefillBenchmarkFailure{"workspace_size", 0};
    void* workspace = resources.allocate(workspace_bytes);
    void* branch = resources.allocate(host_x.size() * 2);
    void* shared_weight = resources.allocate(hidden * intermediate);
    void* shared_scale = resources.allocate((hidden / 32) * (intermediate / 32));
    benchmark_cuda(cudaMemset(shared_scale, 127, (hidden / 32) * (intermediate / 32)), "shared_scale");
    MirageV41PrefillFfnWeights shared{};
    shared.shared_w1 = shared.shared_w2 = shared.shared_w3 = shared_weight;
    shared.shared_w1_scale = shared.shared_w2_scale = shared.shared_w3_scale = shared_scale;
    benchmark_cuda(mirage_v41_prefill_ffn_create_for(V41ExpertBackend::nvfp4_v1, rows, ring,
        ring, 0, workspace, workspace_bytes, &resources.ffn), "create_prefill");
    std::printf("{\"benchmark\":\"nvfp4_prefill_one_expert_v1\",\"kind\":\"fixture\","
                "\"rows\":%d,\"hidden\":5120,\"intermediate\":2304,\"owner\":0,\"expert\":0,"
                "\"owned_pairs\":%d,\"ring_pairs\":1024,\"wave_target_pairs\":1024,"
                "\"small_path\":1,\"workspace_bytes\":%zu,\"hash\":\"fnv1a64\","
                "\"input_hash\":\"%016llx\",\"ids_hash\":\"%016llx\","
                "\"weights_hash\":\"%016llx\",\"expert_hash\":\"%016llx\","
                "\"expected_hash\":\"%016llx\"}\n", rows, rows, workspace_bytes,
                static_cast<unsigned long long>(benchmark_hash(host_x.data(), host_x.size() * 2)),
                static_cast<unsigned long long>(benchmark_hash(host_ids.data(), host_ids.size() * 4)),
                static_cast<unsigned long long>(benchmark_hash(host_weights.data(), host_weights.size() * 4)),
                static_cast<unsigned long long>(benchmark_hash(host_block.data(), host_block.size())),
                static_cast<unsigned long long>(benchmark_hash(expected.data(), expected.size() * 4)));
    std::fflush(stdout);
    bool all_samples_pass = true;
    for (repeat = -1; repeat < 3; ++repeat) {
      benchmark_cuda(cudaDeviceSynchronize(), "before_operation_sync");
      const auto wall_start = std::chrono::steady_clock::now();
      benchmark_cuda(cudaEventRecord(resources.start, stream), "start_event");
      const MirageV41RowInterval interval{0, rows};
      std::array<std::uint32_t, 192> counts{};
      benchmark_cuda(mirage_v41_prefill_ffn_route_with(resources.ffn, &shared, x, &interval, 1,
          ids, weights, counts.data(), stream), "route_with");
      if (counts[0] != static_cast<std::uint32_t>(rows) ||
          std::any_of(counts.begin() + 1, counts.end(), [](auto count) { return count != 0; }))
        throw PrefillBenchmarkFailure{"route_counts", 0};
      benchmark_cuda(mirage_v41_prefill_ffn_expert(resources.ffn, 0, block, stream), "expert");
      float* y{};
      std::size_t count{};
      benchmark_cuda(mirage_v41_prefill_ffn_partial(resources.ffn, &y, &count, stream), "partial");
      benchmark_cuda(cudaEventRecord(resources.stop, stream), "stop_event");
      benchmark_cuda(cudaDeviceSynchronize(), "operation_device_sync");
      const double wall_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - wall_start).count();
      float event_ms{};
      benchmark_cuda(cudaEventElapsedTime(&event_ms, resources.start, resources.stop), "event_elapsed");
      if (y == nullptr || count != expected.size()) throw PrefillBenchmarkFailure{"partial_geometry", 0};
      benchmark_cuda(cudaMemcpy(actual.data(), y, count * 4, cudaMemcpyDeviceToHost), "copy_partial");
      std::size_t mismatches = 0, first_mismatch = count;
      for (std::size_t i = 0; i < count; ++i) {
        if (std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
          if (first_mismatch == count) first_mismatch = i;
          ++mismatches;
        }
      }
      std::uint64_t staged_w2_calls{};
      benchmark_cuda(mirage_v41_prefill_ffn_debug_staged_w2(resources.ffn, &staged_w2_calls), "staged_w2_count");
      MirageV41PrefillFfnDebug debug{};
      benchmark_cuda(mirage_v41_prefill_ffn_debug(resources.ffn, &debug), "debug");
      std::printf("{\"benchmark\":\"nvfp4_prefill_one_expert_v1\",\"kind\":\"sample\","
                  "\"rows\":%d,\"repeat\":%d,\"priming\":%s,\"status\":\"%s\","
                  "\"event_scope\":\"caller_stream_route_with_expert_partial\","
                  "\"wall_scope\":\"route_with_expert_partial_device_complete\","
                  "\"event_ms\":%.6f,\"wall_ms\":%.6f,\"waves\":%d,\"one_stream\":%d,\"staged_w2_calls\":%llu,"
                  "\"mismatches\":%zu,\"first_mismatch\":%lld,\"actual_hash\":\"%016llx\"}\n",
                  rows, repeat, repeat < 0 ? "true" : "false", mismatches ? "FAIL" : "PASS",
                  event_ms, wall_ms, debug.waves, debug.one_stream,
                  static_cast<unsigned long long>(staged_w2_calls), mismatches,
                  first_mismatch == count ? -1LL : static_cast<long long>(first_mismatch),
                  static_cast<unsigned long long>(benchmark_hash(actual.data(), count * 4)));
      std::fflush(stdout);
      // Retain every measured byte-comparison failure; finish still drains the
      // layer so all three repetitions use the same lifecycle and fixture.
      benchmark_cuda(mirage_v41_prefill_ffn_finish(resources.ffn, nullptr, branch, stream), "finish");
      benchmark_cuda(cudaDeviceSynchronize(), "finish_sync");
      if (mismatches) all_samples_pass = false;
    }
    return all_samples_pass;
  } catch (const PrefillBenchmarkFailure& failure) {
    std::printf("{\"benchmark\":\"nvfp4_prefill_one_expert_v1\",\"kind\":\"failure\","
                "\"rows\":%d,\"repeat\":%d,\"status\":\"FAIL\",\"stage\":\"%s\","
                "\"cuda_status\":%d}\n", rows, repeat, failure.stage, failure.cuda_status);
    std::fflush(stdout);
    return false;
  }
}

int benchmark_prefill(int selected_rows) {
  int device_count{};
  cudaDeviceProp properties{};
  try {
    benchmark_cuda(cudaGetDeviceCount(&device_count), "get_device_count");
    if (device_count == 0) throw PrefillBenchmarkFailure{"no_cuda_device", 0};
    benchmark_cuda(cudaGetDeviceProperties(&properties, 0), "get_device_properties");
    if (properties.major != 12 || properties.minor != 1)
      throw PrefillBenchmarkFailure{"requires_sm121", 0};
  } catch (const PrefillBenchmarkFailure& failure) {
    std::printf("{\"benchmark\":\"nvfp4_prefill_one_expert_v1\",\"kind\":\"failure\","
                "\"status\":\"FAIL\",\"stage\":\"%s\",\"cuda_status\":%d}\n",
                failure.stage, failure.cuda_status);
    return 1;
  }
  int driver{}, runtime{};
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  std::printf("{\"benchmark\":\"nvfp4_prefill_one_expert_v1\",\"kind\":\"environment\","
              "\"sm\":121,\"driver_version\":%d,\"runtime_version\":%d,"
              "\"small_mma_prefetch_setting\":\"%s\","
              "\"shared_weights\":\"zero_legacy_mxfp4\",\"router\":\"precomputed\","
              "\"shared_completion_in_wall\":true,\"finish_timed\":false}\n", driver, runtime,
              small_mma_prefetch_setting());
  bool passed = true;
  for (const int rows : {1, 16, 128, 256, 512, 1025})
    if (selected_rows == 0 || selected_rows == rows)
      if (!benchmark_prefill_case(rows)) passed = false;
  return passed ? 0 : 1;
}

// Volatile loads/stores make the >2xL2 eviction working set observable.
__global__ void owner_placement_evict(volatile unsigned* words,std::size_t count,unsigned seed) {
  for (std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x)
    words[i]=words[i]^(seed+static_cast<unsigned>(i));
}

struct OwnerPlacementResources : PrefillBenchmarkResources {
  void* mapped_host{};
  void* instance{};
  ~OwnerPlacementResources() {
    cudaDeviceSynchronize();
    mirage::backends::deepseek_v41_ffn::nvfp4_routed_plugin().destroy(instance);
    if (mapped_host) cudaFreeHost(mapped_host);
  }
};

int benchmark_owner_placement(const char* path,const char* reference_path) {
  namespace nv=mirage::backends::deepseek_v41_ffn;
  constexpr std::size_t slot_bytes=19'910'656,payload_bytes=3*slot_bytes;
  constexpr std::size_t hidden=5120,workspace_bytes=11'149'568;
  constexpr int warmups=2,samples=6;
  int native_status=0;
  try {
    std::ifstream input(path,std::ios::binary|std::ios::ate);
    if (!input || input.tellg()!=static_cast<std::streamoff>(payload_bytes))
      throw PrefillBenchmarkFailure{"payload_open_or_exact_size",0};
    std::vector<unsigned char> payload(payload_bytes),verified(payload_bytes);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(payload.data()),payload.size()))
      throw PrefillBenchmarkFailure{"payload_read",0};
    cudaDeviceProp properties{};int device{},driver{},runtime{};
    benchmark_cuda(cudaGetDevice(&device),"get_device");
    benchmark_cuda(cudaGetDeviceProperties(&properties,device),"get_properties");
    if (properties.major!=12 || properties.minor!=1 || !properties.canMapHostMemory || properties.l2CacheSize<=0)
      throw PrefillBenchmarkFailure{"requires_sm121_mapped_memory_and_l2",0};
    benchmark_cuda(cudaDriverGetVersion(&driver),"driver_version");
    benchmark_cuda(cudaRuntimeGetVersion(&runtime),"runtime_version");
    const std::size_t eviction_bytes=4*static_cast<std::size_t>(properties.l2CacheSize);
    OwnerPlacementResources resources;
    benchmark_cuda(cudaStreamCreate(&resources.stream),"create_stream");
    benchmark_cuda(cudaEventCreate(&resources.start),"create_start");
    benchmark_cuda(cudaEventCreate(&resources.stop),"create_stop");
    benchmark_cuda(cudaHostAlloc(&resources.mapped_host,payload_bytes+4095,
        cudaHostAllocMapped|cudaHostAllocWriteCombined),"allocate_mapped_write_combined");
    const auto host_address=reinterpret_cast<std::uintptr_t>(resources.mapped_host);
    const auto aligned_address=(host_address+4095)&~std::uintptr_t(4095);
    auto* mapped_host=reinterpret_cast<void*>(aligned_address);
    void* alias{};
    benchmark_cuda(cudaHostGetDevicePointer(&alias,resources.mapped_host,0),"mapped_device_alias");
    auto* mapped=static_cast<unsigned char*>(alias)+(aligned_address-host_address);
    auto* device_blocks=static_cast<unsigned char*>(resources.allocate(payload_bytes));
    if (reinterpret_cast<std::uintptr_t>(mapped)%4096 || reinterpret_cast<std::uintptr_t>(device_blocks)%4096)
      throw PrefillBenchmarkFailure{"expert_alignment",0};
    std::memcpy(mapped_host,payload.data(),payload_bytes);
    benchmark_cuda(cudaMemcpy(device_blocks,payload.data(),payload_bytes,cudaMemcpyHostToDevice),"copy_device_experts");
    for (auto* address:{mapped,device_blocks}) {
      benchmark_cuda(cudaMemcpy(verified.data(),address,payload_bytes,cudaMemcpyDefault),"verify_expert_copy");
      if (verified!=payload) throw PrefillBenchmarkFailure{"expert_copy_mismatch",0};
    }
    cudaPointerAttributes mapped_attributes{},device_attributes{};
    benchmark_cuda(cudaPointerGetAttributes(&mapped_attributes,mapped),"mapped_attributes");
    benchmark_cuda(cudaPointerGetAttributes(&device_attributes,device_blocks),"device_attributes");
    if (mapped_attributes.type!=cudaMemoryTypeHost || device_attributes.type!=cudaMemoryTypeDevice)
      throw PrefillBenchmarkFailure{"placement_type_mismatch",0};
    auto* x=static_cast<__nv_bfloat16*>(resources.allocate(hidden*2));
    auto* weights=static_cast<float*>(resources.allocate(6*4));
    auto* partial=static_cast<float*>(resources.allocate(hidden*4));
    void* workspace=resources.allocate(workspace_bytes);
    auto* eviction=static_cast<unsigned*>(resources.allocate(eviction_bytes));
    std::vector<__nv_bfloat16> host_x(hidden);
    for (std::size_t i=0;i<hidden;++i) host_x[i]=__float2bfloat16_rn((int(i%29)-14)/32.f);
    constexpr std::array<float,6> host_weights{.125f,.25f,.0625f,.1875f,.125f,.25f};
    benchmark_cuda(cudaMemcpy(x,host_x.data(),hidden*2,cudaMemcpyHostToDevice),"copy_input");
    benchmark_cuda(cudaMemcpy(weights,host_weights.data(),sizeof(host_weights),cudaMemcpyHostToDevice),"copy_route_weights");
    std::array<mirage::TensorViewDescriptor,12> views{};
    auto package=owner_package(views,1);
    std::array<mirage::RuntimeTensorDescriptorV1,3> tensors{{
      {"input",hidden*2,mirage::ScalarType::bf16,2,{1,5120,0,0},{5120,1,0,0}},
      {"route_ids",6*4,mirage::ScalarType::int32,2,{1,6,0,0},{6,1,0,0}},
      {"route_weights",6*4,mirage::ScalarType::fp32,2,{1,6,0,0},{6,1,0,0}}}};
    mirage::RuntimeTensorDescriptorV1 output{"output",hidden*4,mirage::ScalarType::fp32,
      2,{1,5120,0,0},{5120,1,0,0}};
    mirage::ResidentNodeDescriptorV1 node{"layer.0.experts",package.kernel_id,"sm_121",
      workspace_bytes,256,tensors.data(),3,&output,1,nullptr,0,nullptr,0};
    mirage::RoutedDomainDescriptorV1 domain{0,0,384,6};
    if (setenv("MIRAGE_V41_NVFP4_BATCHED_OWNER","0",1)!=0)
      throw PrefillBenchmarkFailure{"force_serial_owner",0};
    const char* reason=nullptr;
    const auto& plugin=nv::nvfp4_routed_plugin();
    resources.instance=plugin.create(nullptr,&package,&reason);
    if (!resources.instance || !plugin.validate_node(resources.instance,&node,&domain,&reason))
      throw PrefillBenchmarkFailure{"owner_descriptor",0};
    std::array<mirage::RoutedExpertBindingV1,3> routes{};
    constexpr std::array<std::uint32_t,3> ordinals{5,1,3},experts{0,1,2};
    nv::RoutedOwnerSubsetLaunch request{&node,&domain,routes.data(),ordinals.data(),experts.data(),
      3,1,0,x,weights,partial,workspace,workspace_bytes,resources.stream};
    std::vector<float> expected(hidden),actual(hidden);bool has_reference=false;
    const auto operation=[&](int placement){
      auto* blocks=placement==0?mapped:device_blocks;
      for (unsigned r=0;r<3;++r) routes[r]={0,r,r,1,blocks+r*slot_bytes,slot_bytes};
      benchmark_cuda(cudaEventRecord(resources.start,resources.stream),"start_event");
      const auto begin=std::chrono::steady_clock::now();
      native_status=static_cast<int>(nv::launch_nvfp4_owner_subset(resources.instance,request));
      const auto end=std::chrono::steady_clock::now();
      if (native_status!=static_cast<int>(mirage::KernelStatusV1::success))
        throw PrefillBenchmarkFailure{"owner_launch_failure",0};
      benchmark_cuda(cudaEventRecord(resources.stop,resources.stream),"post_return_stop_event");
      benchmark_cuda(cudaEventSynchronize(resources.stop),"post_return_event_sync");
      float event_ms{};
      benchmark_cuda(cudaEventElapsedTime(&event_ms,resources.start,resources.stop),"event_elapsed");
      benchmark_cuda(cudaMemcpy(actual.data(),partial,hidden*4,cudaMemcpyDeviceToHost),"copy_partial");
      for (float value:actual) if (!std::isfinite(value))
        throw PrefillBenchmarkFailure{"nonfinite_partial",0};
      if (!has_reference) {expected=actual;has_reference=true;}
      else if (std::memcmp(expected.data(),actual.data(),hidden*4)!=0)
        throw PrefillBenchmarkFailure{"placement_output_mismatch",0};
      return std::array<double,2>{std::chrono::duration<double,std::milli>(end-begin).count(),event_ms};
    };
    operation(1); // Device-allocation serial reference; setup is outside samples.
    const char* profile=std::getenv("MIRAGE_V41_NVFP4_PROFILE");
    const char* profile_setting=!profile?"unset":std::strcmp(profile,"1")==0?"1":std::strcmp(profile,"0")==0?"0":"other";
    std::printf("{\"benchmark\":\"nvfp4_owner_placement_v1\",\"kind\":\"environment\","
      "\"sm\":121,\"driver_version\":%d,\"runtime_version\":%d,\"l2_bytes\":%d,"
      "\"eviction_bytes\":%zu,\"payload_bytes\":%zu,\"payload_fnv1a64\":\"%016llx\","
      "\"mapped_pointer_type\":%d,\"device_pointer_type\":%d,\"owner_profile_enabled\":%s,"
      "\"owner_profile_setting\":\"%s\",\"batched_owner\":false,\"tokens\":1,\"route_count\":3,\"ordinals\":[5,1,3],"
      "\"small_mma_prefetch_setting\":\"%s\","
      "\"warmups_per_placement\":%d,\"samples_per_condition\":%d,"
      "\"output_bytes\":%zu,\"output_fnv1a64\":\"%016llx\","
      "\"wall_scope\":\"complete_serial_owner_call\","
      "\"event_scope\":\"external_events_including_owner_sync_flag_copy_and_host_tail\"}\n",
      driver,runtime,properties.l2CacheSize,eviction_bytes,payload_bytes,
      static_cast<unsigned long long>(benchmark_hash(payload.data(),payload_bytes)),
      static_cast<int>(mapped_attributes.type),static_cast<int>(device_attributes.type),
      profile&&std::strcmp(profile,"1")==0?"true":"false",profile_setting,small_mma_prefetch_setting(),warmups,samples,hidden*4,
      static_cast<unsigned long long>(benchmark_hash(expected.data(),hidden*4)));
    std::fflush(stdout);
    for (int repeat=0;repeat<warmups;++repeat) for (int p=0;p<2;++p) operation(p);
    struct Totals {double wall{},event{};unsigned count{};};
    std::array<std::array<Totals,2>,2> totals{};unsigned eviction_seed=0;
    for (int cold=0;cold<2;++cold) for (int repeat=0;repeat<samples;++repeat) for (int order=0;order<2;++order) {
      const int placement=(repeat+order)%2;
      if (cold) {
        owner_placement_evict<<<4096,256,0,resources.stream>>>(eviction,eviction_bytes/4,++eviction_seed);
        benchmark_cuda(cudaGetLastError(),"l2_eviction_launch");
        benchmark_cuda(cudaStreamSynchronize(resources.stream),"l2_eviction_complete_untimed");
      }
      const auto elapsed=operation(placement);
      auto& t=totals[cold][placement];t.wall+=elapsed[0];t.event+=elapsed[1];++t.count;
      std::printf("{\"benchmark\":\"nvfp4_owner_placement_v1\",\"kind\":\"sample\","
        "\"placement\":\"%s\",\"cache_mode\":\"%s\",\"repeat\":%d,\"order\":%d,"
        "\"wall_ms\":%.6f,\"event_ms\":%.6f,\"output_equal\":true,\"finite\":true,\"failures\":0}\n",
        placement==0?"mapped_write_combined":"cuda_malloc",cold?"l2_evicted_control":"warm_reused",
        repeat,order,elapsed[0],elapsed[1]);
    }
    for (int cold=0;cold<2;++cold) for (int placement=0;placement<2;++placement) {
      const auto& t=totals[cold][placement];
      std::printf("{\"benchmark\":\"nvfp4_owner_placement_v1\",\"kind\":\"summary\","
        "\"placement\":\"%s\",\"cache_mode\":\"%s\",\"samples\":%u,"
        "\"wall_mean_ms\":%.6f,\"event_mean_ms\":%.6f,\"output_equal\":true,\"failures\":0}\n",
        placement==0?"mapped_write_combined":"cuda_malloc",cold?"l2_evicted_control":"warm_reused",
        t.count,t.wall/t.count,t.event/t.count);
    }
    if (reference_path) {
      // Every measured partial matched this complete reference. Export only
      // after success, outside timing, for bytewise cross-process flag0/1 checks.
      std::ofstream reference(reference_path,std::ios::binary|std::ios::trunc);
      if (!reference || !reference.write(reinterpret_cast<const char*>(expected.data()),hidden*4))
        throw PrefillBenchmarkFailure{"reference_output_write",0};
      reference.close();
      if (!reference) throw PrefillBenchmarkFailure{"reference_output_close",0};
      std::printf("{\"benchmark\":\"nvfp4_owner_placement_v1\",\"kind\":\"reference_output\",\"bytes\":%zu}\n",hidden*4);
    }
    std::fflush(stdout);return 0;
  } catch (const PrefillBenchmarkFailure& failure) {
    std::printf("{\"benchmark\":\"nvfp4_owner_placement_v1\",\"kind\":\"failure\",\"failures\":1,"
      "\"stage\":\"%s\",\"cuda_status\":%d,\"native_status\":%d}\n",failure.stage,failure.cuda_status,native_status);
  } catch (const std::exception&) {
    std::fputs("{\"benchmark\":\"nvfp4_owner_placement_v1\",\"kind\":\"failure\",\"failures\":1,"
      "\"stage\":\"host_exception\"}\n",stdout);
  }
  std::fflush(stdout);return 1;
}

}  // namespace

int main(int argc, char** argv) {
  // Existing cases assert immediate rejection; the deferred mode has its own case.
  assert(setenv("MIRAGE_V41_NVFP4_SYNC_FINITE","1",1)==0);
  if (argc>=2 && std::strcmp(argv[1],"--benchmark-owner-placement")==0) {
    if (argc!=3 && argc!=4) {
      std::fputs("usage: v41_nvfp4_ffn_test --benchmark-owner-placement PATH [REFERENCE_OUTPUT]\n",stderr);
      return 2;
    }
    return benchmark_owner_placement(argv[2],argc==4?argv[3]:nullptr);
  }
  if (argc >= 2 && std::strcmp(argv[1], "--benchmark-prefill") == 0) {
    int selected_rows = 0;
    if (argc == 3) {
      for (const int rows : {1, 16, 128, 256, 512, 1025})
        if (std::strcmp(argv[2], std::to_string(rows).c_str()) == 0) selected_rows = rows;
    }
    if (argc > 3 || (argc == 3 && selected_rows == 0)) {
      std::fputs("usage: v41_nvfp4_ffn_test --benchmark-prefill [1|16|128|256|512|1025]\n", stderr);
      return 2;
    }
    return benchmark_prefill(selected_rows);
  }
  if (argc != 1) {
    std::fputs("usage: v41_nvfp4_ffn_test [--benchmark-prefill [1|16|128|256|512|1025] | --benchmark-owner-placement PATH [REFERENCE_OUTPUT]]\n", stderr);
    return 2;
  }
  test_workspace_contract();
  test_plugin_identity_and_fail_closed_launch();
  test_native_cuda_gate();
  test_packed_projection_alignment();
  test_row_weighted_swiglu();
  std::printf("mirage_deepseek_v41_nvfp4_ffn_test: PASS small_mma_prefetch_setting=%s\n",
              small_mma_prefetch_setting());
  return 0;
}
