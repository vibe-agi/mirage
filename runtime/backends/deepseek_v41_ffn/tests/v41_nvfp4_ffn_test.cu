#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "nvfp4_projection.cuh"
#include "prefill_ffn_v41.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <string>
#include <limits>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <memory>
#include <mutex>
#include <cstdlib>
#include <fstream>
#include <exception>
#include <thread>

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

// ---- Column split (colsplit2) ---------------------------------------------
// Bit-exact gate: both ranks' column halves, combined, must reproduce today's
// EP2 result (each owner subset through the production owner entry, then the
// two-rank FP32 sum) byte for byte, including the error and NaN paths.
namespace cs = mirage::backends::deepseek_v41_ffn::colsplit;
constexpr std::size_t kColsplitFullSlot = 19'910'656, kColsplitFullSpan = 6'635'528;
constexpr std::size_t kColsplitNodeWorkspace = 11'149'568;
constexpr char kColsplitEpKernel[] = "deepseek_v41.nvfp4_routed_expert.v1";

std::uint64_t colsplit_mix(std::uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

// A full EP2 block whose packed weights and block scales vary per output row,
// so a half cut from the wrong rows or tiles cannot reproduce the reference.
std::vector<unsigned char> colsplit_full_block(unsigned seed) {
  std::vector<unsigned char> block(kColsplitFullSlot, 0);
  std::uint64_t state = 0x5eed0000ULL + seed * 0x10000ULL;
  for (int p = 0; p < 3; ++p) {
    auto* base = block.data() + p * kColsplitFullSpan;
    for (std::size_t i = 0; i < 5'898'240; i += 8) {
      const auto word = colsplit_mix(state++);
      std::memcpy(base + i, &word, 8);
    }
    for (std::size_t i = 0; i < 737'280; ++i)  // E4M3 0.5 .. 1.875
      base[5'898'240 + i] = static_cast<unsigned char>(0x30 + colsplit_mix(state++) % 16);
    const float weight_scale = std::ldexp(1.f, -9 - p - static_cast<int>(seed % 3));
    const float input_scale = std::ldexp(1.f, (p == 1 ? -6 : -4) + static_cast<int>(seed % 2));
    std::memcpy(base + 6'635'520, &weight_scale, 4);
    std::memcpy(base + 6'635'524, &input_scale, 4);
  }
  return block;
}

// Rank r's colsplit2 block cut from a full block (nvfp4_colsplit.hpp pieces).
void colsplit_cut(const void* full, void* half, unsigned rank) {
  const auto* in = static_cast<const unsigned char*>(full);
  auto* out = static_cast<unsigned char*>(half);
  assert(cudaMemset(half, 0, cs::slot_bytes) == cudaSuccess);
  for (std::size_t p = 0; p < 3; ++p)
    for (const auto piece : {cs::weight_piece(p, rank), cs::scale_piece(p, rank), cs::scalars_piece(p)})
      assert(cudaMemcpy(out + piece.destination, in + piece.source, piece.bytes,
                        cudaMemcpyDeviceToDevice) == cudaSuccess);
}

struct ColsplitNode {
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs{};
  mirage::RuntimeTensorDescriptorV1 output{};
  mirage::ResidentNodeDescriptorV1 node{};
  ColsplitNode(const char* kernel_id, std::size_t capacity) {
    const auto rows = static_cast<std::int64_t>(capacity);
    inputs[0] = {"input", capacity * 5120 * 2, mirage::ScalarType::bf16, 2, {rows, 5120, 0, 0}, {5120, 1, 0, 0}};
    inputs[1] = {"route_ids", capacity * 6 * 4, mirage::ScalarType::int32, 2, {rows, 6, 0, 0}, {6, 1, 0, 0}};
    inputs[2] = {"route_weights", capacity * 6 * 4, mirage::ScalarType::fp32, 2, {rows, 6, 0, 0}, {6, 1, 0, 0}};
    output = {"output", capacity * 5120 * 4, mirage::ScalarType::fp32, 2, {rows, 5120, 0, 0}, {5120, 1, 0, 0}};
    node = {"layer.0.experts", kernel_id, "sm_121", capacity * kColsplitNodeWorkspace, 256,
            inputs.data(), inputs.size(), &output, 1, nullptr, 0, nullptr, 0};
  }
  ColsplitNode(const ColsplitNode&) = delete;
  ColsplitNode& operator=(const ColsplitNode&) = delete;
};

struct ColsplitEnv {
  std::string name, saved;
  bool had{};
  ColsplitEnv(const char* key, const char* value) : name(key) {
    const char* old = std::getenv(key);
    had = old != nullptr;
    if (had) saved = old;
    assert(setenv(key, value, 1) == 0);
  }
  ~ColsplitEnv() {
    if (had) setenv(name.c_str(), saved.c_str(), 1);
    else unsetenv(name.c_str());
  }
  ColsplitEnv(const ColsplitEnv&) = delete;
  ColsplitEnv& operator=(const ColsplitEnv&) = delete;
};

// In-process stand-in for the TP2 all_gather_fp32: each rank's launch runs on
// its own host thread; the hook drains its stream, meets the peer, copies the
// peer's part into its own buffer (in place, as NCCL), and meets again so no
// rank reuses its buffer while the peer still reads it.
struct ColsplitLoopback {
  std::mutex mutex;
  std::condition_variable changed;
  int arrived{}, generation{};
  std::array<void*, 2> outputs{};
  std::array<std::size_t, 2> counts{};
  std::size_t calls{};
  bool meet() {
    std::unique_lock lock(mutex);
    const int current = generation;
    if (++arrived == 2) {
      arrived = 0;
      ++generation;
      changed.notify_all();
      return true;
    }
    // A peer that never arrives fails the gather rather than hanging the test.
    return changed.wait_for(lock, std::chrono::seconds(60), [&] { return generation != current; });
  }
};
struct ColsplitPeer {
  ColsplitLoopback* loopback{};
  unsigned rank{};
};
bool colsplit_loopback_gather(void* opaque, const void* input, void* output, std::size_t count,
                              void* stream) noexcept {
  try {
    auto* peer = static_cast<ColsplitPeer*>(opaque);
    auto& loop = *peer->loopback;
    if (input != static_cast<const float*>(output) + peer->rank * count ||
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess)
      return false;
    {
      const std::lock_guard lock(loop.mutex);
      loop.outputs[peer->rank] = output;
      loop.counts[peer->rank] = count;
      ++loop.calls;
    }
    if (!loop.meet()) return false;
    const unsigned other = 1 - peer->rank;
    const bool copied = loop.counts[other] == count &&
        cudaMemcpy(static_cast<float*>(output) + other * count,
                   static_cast<const float*>(loop.outputs[other]) + other * count,
                   count * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess;
    return loop.meet() && copied;
  } catch (...) {
    return false;
  }
}
bool colsplit_refusing_gather(void* opaque, const void*, void*, std::size_t, void*) noexcept {
  ++*static_cast<std::size_t*>(opaque);
  return false;
}

void test_colsplit_contract() {
  namespace nv = mirage::backends::deepseek_v41_ffn;
  const auto check = [](cudaError_t status) { assert(status == cudaSuccess); };
  const auto& plugin = nv::nvfp4_colsplit_routed_plugin();
  const auto& full_plugin = nv::nvfp4_routed_plugin();
  // Its own registry id and kernel id; launch is non-null (it fails closed).
  assert(std::strcmp(plugin.plugin_id, "mirage.deepseek_v41.nvfp4.colsplit.v1") == 0 &&
         std::strcmp(plugin.plugin_id, full_plugin.plugin_id) != 0 && plugin.launch != nullptr);
  assert(plugin.kernel_count == 1 && std::strcmp(plugin.kernel_ids[0], cs::kernel_id) == 0);
  const char* reason = nullptr;
  for (const std::size_t capacity : {1U, 2U, 16U}) {
    const auto package = nv::nvfp4_colsplit_package_descriptor(capacity);
    assert(plugin.validate_package(&package, &reason));
    // Neither plugin admits the other's package.
    assert(!full_plugin.validate_package(&package, &reason));
  }
  std::array<mirage::TensorViewDescriptor, 12> full_views{};
  const auto full_package = owner_package(full_views, 2);
  assert(!plugin.validate_package(&full_package, &reason));
  const auto good = nv::nvfp4_colsplit_package_descriptor(2);
  for (std::size_t i = 0; i < 12; ++i) {
    const auto& view = good.views[i];
    const auto projection = i / 4, kind = i % 4;
    // The full view's role, dtype and strides; N halved; colsplit offsets.
    assert(std::strcmp(view.role, full_views[i].role) == 0 && view.dtype == full_views[i].dtype &&
           view.rank == full_views[i].rank &&
           view.element_strides[0] == full_views[i].element_strides[0] &&
           view.shape[1] == full_views[i].shape[1]);
    assert(view.offset == cs::projection_offset(projection) +
                              (kind == 0 ? 0 : kind == 1 ? cs::scale_offset :
                               kind == 2 ? cs::weight_scale_2_offset : cs::input_scale_offset));
    assert(kind >= 2 ? view.bytes == 4 && view.shape[0] == 1 :
           view.shape[0] * 2 == full_views[i].shape[0] && view.bytes * 2 == full_views[i].bytes);
  }
  std::array<mirage::TensorViewDescriptor, 12> views{};
  std::copy_n(good.views, views.size(), views.begin());
  auto copied = good;
  copied.views = views.data();
  assert(plugin.validate_package(&copied, &reason));
  for (std::size_t i = 0; i < views.size(); ++i) {
    auto mutate = [&](auto fn) {
      auto copy = views;
      fn(copy[i]);
      auto candidate = good;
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
  for (const auto change : {0, 1, 2, 3}) {
    auto candidate = good;
    if (change == 0) candidate.slot_bytes = kColsplitFullSlot;
    if (change == 1) candidate.workspace_max_tokens = 3;
    if (change == 2) candidate.workspace_max_tokens = std::numeric_limits<std::size_t>::max();
    if (change == 3) candidate.kernel_id = kColsplitEpKernel;
    assert(!plugin.validate_package(&candidate, &reason));
  }

  // create() needs this rank's TP2 identity and gather hook.
  std::size_t refused = 0;
  nv::ActivationInput activation{};
  activation.tensor_parallel_world = 2;
  activation.tensor_parallel_rank = 1;
  activation.tensor_parallel_opaque = &refused;
  activation.all_gather_fp32 = &colsplit_refusing_gather;
  reason = nullptr;
  assert(plugin.create(nullptr, &good, &reason) == nullptr && reason != nullptr);
  for (const auto change : {0, 1, 2}) {
    auto bad = activation;
    if (change == 0) bad.tensor_parallel_world = 1;
    if (change == 1) bad.tensor_parallel_rank = 2;
    if (change == 2) bad.all_gather_fp32 = nullptr;
    reason = nullptr;
    assert(plugin.create(&bad, &good, &reason) == nullptr && reason != nullptr);
  }
  auto* instance = plugin.create(&activation, &good, &reason);
  assert(instance != nullptr);
  auto* full_instance = full_plugin.create(nullptr, &full_package, &reason);
  assert(full_instance != nullptr);
  const mirage::RoutedDomainDescriptorV1 domain{3, 0, 384, 6};
  ColsplitNode node(cs::kernel_id, 2), full_node(kColsplitEpKernel, 2);
  assert(plugin.validate_node(instance, &node.node, &domain, &reason));
  assert(!plugin.validate_node(instance, &full_node.node, &domain, &reason));
  assert(!plugin.validate_node(full_instance, &node.node, &domain, &reason));
  assert(!full_plugin.validate_node(instance, &full_node.node, &domain, &reason));
  assert(full_plugin.validate_node(full_instance, &full_node.node, &domain, &reason));
  // A generic routed launch would leave the peer's columns ungathered.
  mirage::RoutedExpertLaunchV1 generic{&node.node, &domain, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
      nullptr, 2 * kColsplitNodeWorkspace, 1, 0, 0, nullptr};
  assert(plugin.launch(instance, &generic) ==
         static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch));

  // Every malformed launch is rejected before any work or gather.
  std::array<std::unique_ptr<DeviceBuffer>, 6> blocks;
  for (auto& block : blocks) block = std::make_unique<DeviceBuffer>(cs::slot_bytes);
  DeviceBuffer x(2 * 5120 * 2), weights(2 * 6 * 4), partial(2 * 5120 * 4),
      workspace(2 * kColsplitNodeWorkspace);
  cudaStream_t stream{};
  check(cudaStreamCreate(&stream));
  std::array<mirage::RoutedExpertBindingV1, 12> routes{};
  std::array<std::uint32_t, 12> ordinals{};
  for (unsigned i = 0; i < 12; ++i) {
    routes[i] = {3, 10 + 30 * i, i, 1, blocks[i % 6]->data, cs::slot_bytes};
    ordinals[i] = 11 - i;
  }
  const nv::RoutedColsplitLaunch request{&node.node, &domain, routes.data(), ordinals.data(), 12, 2,
      x.data, weights.data, partial.data, workspace.data, 2 * kColsplitNodeWorkspace, stream};
  const auto rejected = [&](auto mutate) {
    auto routes_copy = routes;
    auto ordinals_copy = ordinals;
    auto candidate = request;
    candidate.routes = routes_copy.data();
    candidate.ordinals = ordinals_copy.data();
    mutate(candidate, routes_copy, ordinals_copy);
    assert(nv::launch_nvfp4_colsplit(instance, candidate) == mirage::KernelStatusV1::invalid_launch);
  };
  rejected([](auto& r, auto&, auto&) { r.route_count = 11; });
  rejected([](auto& r, auto&, auto&) { r.tokens = 0; });
  rejected([](auto& r, auto&, auto&) { r.workspace_bytes -= 256; });
  rejected([](auto& r, auto&, auto&) { r.partial = nullptr; });
  rejected([](auto&, auto& b, auto&) { b[4].block_bytes = kColsplitFullSlot; });
  rejected([](auto&, auto& b, auto&) { b[4].expert_id = 384; });
  rejected([](auto&, auto& b, auto&) { b[4].expected_generation = 0; });
  rejected([](auto&, auto& b, auto&) { b[4].layer_id = 4; });
  rejected([&](auto&, auto& b, auto&) {
    b[4].device_block = static_cast<const unsigned char*>(blocks[0]->data) + 256;
  });
  rejected([](auto&, auto&, auto& o) { o[4] = o[5]; });   // a token with 7 routes
  rejected([](auto&, auto&, auto& o) { o[4] = 12; });     // outside [tokens, 6]
  assert(nv::launch_nvfp4_colsplit(full_instance, request) == mirage::KernelStatusV1::invalid_launch);
  assert(refused == 0);
  // A well-formed launch whose gather fails reports a launch failure.
  assert(nv::launch_nvfp4_colsplit(instance, request) == mirage::KernelStatusV1::launch_failure);
  assert(refused == 1);
  check(cudaStreamSynchronize(stream));
  // The full owner entry refuses a colsplit instance.
  const std::array<std::uint32_t, 1> one_ordinal{0}, one_expert{10};
  const nv::RoutedOwnerSubsetLaunch owner_request{&full_node.node, &domain, routes.data(), one_ordinal.data(),
      one_expert.data(), 1, 1, 0, x.data, weights.data, partial.data, workspace.data,
      2 * kColsplitNodeWorkspace, stream};
  assert(nv::launch_nvfp4_owner_subset(instance, owner_request) == mirage::KernelStatusV1::invalid_launch);
  check(cudaStreamDestroy(stream));
  plugin.destroy(instance);
  full_plugin.destroy(full_instance);
}

void test_colsplit_m1() {
  namespace nv = mirage::backends::deepseek_v41_ffn;
  const auto check = [](cudaError_t status) { assert(status == cudaSuccess); };
  constexpr std::size_t hidden = 5120, node_ws = kColsplitNodeWorkspace;
  const mirage::RoutedDomainDescriptorV1 domain{0, 0, 384, 6};
  // Six routed experts: route ordinal o of a token runs full block o.
  std::array<std::vector<unsigned char>, 6> host_blocks;
  std::array<std::unique_ptr<DeviceBuffer>, 6> full;
  std::array<std::array<std::unique_ptr<DeviceBuffer>, 6>, 2> half;
  for (unsigned o = 0; o < 6; ++o) {
    host_blocks[o] = colsplit_full_block(o);
    full[o] = std::make_unique<DeviceBuffer>(kColsplitFullSlot);
    for (unsigned rank = 0; rank < 2; ++rank) half[rank][o] = std::make_unique<DeviceBuffer>(cs::slot_bytes);
  }
  const auto upload = [&](unsigned o) {
    check(cudaMemcpy(full[o]->data, host_blocks[o].data(), kColsplitFullSlot, cudaMemcpyHostToDevice));
    for (unsigned rank = 0; rank < 2; ++rank) colsplit_cut(full[o]->data, half[rank][o]->data, rank);
  };
  for (unsigned o = 0; o < 6; ++o) upload(o);
  {
    // The cut is the documented piece copy, and the two halves differ.
    std::vector<unsigned char> h0(cs::slot_bytes), h1(cs::slot_bytes);
    check(cudaMemcpy(h0.data(), half[0][2]->data, cs::slot_bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(h1.data(), half[1][2]->data, cs::slot_bytes, cudaMemcpyDeviceToHost));
    for (unsigned rank = 0; rank < 2; ++rank)
      for (std::size_t p = 0; p < 3; ++p)
        for (const auto piece : {cs::weight_piece(p, rank), cs::scale_piece(p, rank), cs::scalars_piece(p)})
          assert(std::memcmp((rank == 0 ? h0 : h1).data() + piece.destination,
                             host_blocks[2].data() + piece.source, piece.bytes) == 0);
    assert(std::memcmp(h0.data(), h1.data(), cs::weight_bytes) != 0);
    for (std::size_t i = cs::payload_bytes; i < cs::slot_bytes; ++i) assert(h0[i] == 0 && h1[i] == 0);
  }

  // Today's EP2 reference: production owner entry per subset (batched M1,
  // deferred finite flag), then the two-rank FP32 sum NCCL performs.
  std::array<mirage::TensorViewDescriptor, 12> ep_views{};
  const auto ep_package = owner_package(ep_views, 1);
  ColsplitNode ep_node(kColsplitEpKernel, 1);
  void* ep{};
  {
    ColsplitEnv batched("MIRAGE_V41_NVFP4_BATCHED_OWNER", "1"), deferred("MIRAGE_V41_NVFP4_SYNC_FINITE", "0");
    const char* reason = nullptr;
    ep = nv::nvfp4_routed_plugin().create(nullptr, &ep_package, &reason);
    assert(ep != nullptr);
  }
  DeviceBuffer x(2 * hidden * 2), weights(2 * 6 * 4), ep_partial(2 * hidden * 4), ep_ws(node_ws),
      ws0(node_ws), ws1(node_ws), part0(hidden * 4), part1(hidden * 4), flags(256);
  cudaStream_t stream{};
  check(cudaStreamCreate(&stream));
  const auto reference = [&](std::size_t token, const std::array<std::uint32_t, 6>& experts,
                             bool& nonfinite) {
    float* partials[2] = {ep_partial.as<float>(), ep_partial.as<float>() + hidden};
    for (unsigned owner = 0; owner < 2; ++owner) {
      std::array<mirage::RoutedExpertBindingV1, 6> routes{};
      std::array<std::uint32_t, 6> ordinals{}, ids{};
      std::size_t count = 0;
      for (unsigned o = 0; o < 6; ++o) {
        if (experts[o] / 192 != owner) continue;
        routes[count] = {0, experts[o], o, 1, full[o]->data, kColsplitFullSlot};
        ordinals[count] = o;
        ids[count] = experts[o];
        ++count;
      }
      const nv::RoutedOwnerSubsetLaunch request{&ep_node.node, &domain, routes.data(), ordinals.data(),
          ids.data(), count, 1, owner, x.as<__nv_bfloat16>() + token * hidden,
          weights.as<float>() + token * 6, partials[owner], ep_ws.data, node_ws, stream};
      assert(nv::launch_nvfp4_owner_subset(ep, request) == mirage::KernelStatusV1::success);
    }
    check(nv::nvfp4_add_fp32(partials[1], partials[0], static_cast<int>(hidden), stream));
    check(cudaStreamSynchronize(stream));
    nonfinite = nv::nvfp4_owner_nonfinite(ep);
    std::vector<float> result(hidden);
    check(cudaMemcpy(result.data(), partials[0], hidden * 4, cudaMemcpyDeviceToHost));
    return result;
  };
  // Each rank's half must stay inside its 2560 columns.
  const auto untouched = [](const float* values, std::size_t count) {
    std::vector<unsigned char> bytes(count * 4);
    std::memcpy(bytes.data(), values, bytes.size());
    return std::all_of(bytes.begin(), bytes.end(), [](unsigned char value) { return value == 0x5a; });
  };
  // Both ranks through the two phases, the gather as an in-place loopback copy.
  const auto colsplit = [&](std::size_t token, const std::array<std::uint32_t, 6>& experts,
                            bool& nonfinite) {
    std::array<unsigned, 6> order{0, 1, 2, 3, 4, 5};
    std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
      return experts[a] != experts[b] ? experts[a] < experts[b] : a < b;
    });
    DeviceBuffer* ws[2] = {&ws0, &ws1};
    DeviceBuffer* parts[2] = {&part0, &part1};
    std::array<nv::Nvfp4ColsplitBatchM1, 2> batch{};
    check(cudaMemset(flags.data, 0, 256));
    for (unsigned rank = 0; rank < 2; ++rank) {
      check(cudaMemset(parts[rank]->data, 0x5a, hidden * 4));
      batch[rank].count = 6;
      batch[rank].rank = rank;
      batch[rank].world = 2;
      std::array<unsigned, 6> sorted{};
      for (unsigned i = 0; i < 6; ++i) {
        batch[rank].blocks[i] = half[rank][order[i]]->data;
        batch[rank].ordinals[i] = order[i];
        sorted[i] = experts[order[i]];
      }
      nv::nvfp4_colsplit_set_groups(batch[rank], sorted.data());
      // World 2: group 0 is today's A (experts < 192), group 1 is B.
      assert(batch[rank].group_end[0] == unsigned(std::count_if(sorted.begin(), sorted.end(),
                 [](unsigned e) { return e < cs::split_expert; })) && batch[rank].group_end[1] == 6);
      check(nv::nvfp4_colsplit_m1_up(x.as<__nv_bfloat16>() + token * hidden,
          weights.as<float>() + token * 6, batch[rank], ws[rank]->data, node_ws, stream));
    }
    const std::size_t part_bytes = 6 * cs::up_rows * sizeof(std::uint16_t);
    auto* s0 = static_cast<unsigned char*>(nv::nvfp4_colsplit_m1_staging(ws0.data, 2));
    auto* s1 = static_cast<unsigned char*>(nv::nvfp4_colsplit_m1_staging(ws1.data, 2));
    assert(s0 != nullptr && s1 != nullptr);
    check(cudaMemcpyAsync(s1, s0, part_bytes, cudaMemcpyDeviceToDevice, stream));
    check(cudaMemcpyAsync(s0 + part_bytes, s1 + part_bytes, part_bytes, cudaMemcpyDeviceToDevice, stream));
    for (unsigned rank = 0; rank < 2; ++rank)
      check(nv::nvfp4_colsplit_m1_down(batch[rank], parts[rank]->as<float>(), flags.as<int>() + rank,
          ws[rank]->data, node_ws, stream));
    check(cudaStreamSynchronize(stream));
    std::vector<float> host0(hidden), host1(hidden), result(hidden);
    check(cudaMemcpy(host0.data(), part0.data, hidden * 4, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(host1.data(), part1.data, hidden * 4, cudaMemcpyDeviceToHost));
    assert(untouched(host0.data() + cs::down_rows, cs::down_rows) && untouched(host1.data(), cs::down_rows));
    std::copy_n(host0.data(), cs::down_rows, result.data());
    std::copy_n(host1.data() + cs::down_rows, cs::down_rows, result.data() + cs::down_rows);
    std::array<int, 2> host_flags{};
    check(cudaMemcpy(host_flags.data(), flags.data, sizeof(host_flags), cudaMemcpyDeviceToHost));
    nonfinite = host_flags[0] != 0 || host_flags[1] != 0;
    return result;
  };
  const auto same_bits = [](const std::vector<float>& actual, const std::vector<float>& expected,
                            const char* what) {
    if (std::memcmp(actual.data(), expected.data(), expected.size() * 4) == 0) return;
    for (std::size_t i = 0; i < expected.size(); ++i)
      if (std::memcmp(&actual[i], &expected[i], 4) != 0) {
        std::fprintf(stderr, "colsplit mismatch (%s) at column %zu: colsplit %.9g reference %.9g\n",
                     what, i, actual[i], expected[i]);
        break;
      }
    assert(false);
  };

  // Routed experts per ordinal: `split` of them below 192, in a top-k order
  // that differs from expert order.
  const std::array<std::uint32_t, 6> lo{7, 33, 64, 101, 150, 191}, hi{192, 205, 256, 300, 351, 383};
  constexpr std::array<unsigned, 6> shuffle{3, 0, 5, 1, 4, 2};
  const auto experts_for = [&](unsigned split, unsigned twist) {
    std::array<std::uint32_t, 6> chosen{}, by_ordinal{};
    for (unsigned i = 0; i < 6; ++i) chosen[i] = i < split ? lo[(i + twist) % 6] : hi[(i + twist) % 6];
    for (unsigned o = 0; o < 6; ++o) by_ordinal[o] = chosen[shuffle[(o + twist) % 6]];
    return by_ordinal;
  };
  std::vector<__nv_bfloat16> host_x(2 * hidden);
  std::array<float, 12> host_weights{};
  std::uint64_t state = 0xc015917ULL;
  const auto uniform = [&](float low, float high) {
    return low + (high - low) * static_cast<float>(colsplit_mix(state++) >> 40) / 16777216.f;
  };
  enum Input { random_x, zero_x, subnormal_x, nan_x, inf_x, nan_weight, positive_x };
  const auto set_inputs = [&](Input kind) {
    for (std::size_t i = 0; i < host_x.size(); ++i) {
      float value = kind == positive_x ? uniform(.5f, 2.f) : uniform(-2.f, 2.f);
      if (kind == zero_x) value = 0.f;
      if (kind == subnormal_x) value = (i % 2 ? -1.f : 1.f) * 1e-39f * static_cast<float>(1 + i % 5);
      host_x[i] = __float2bfloat16_rn(value);
    }
    for (auto& value : host_weights) value = uniform(.05f, .4f);
    if (kind == nan_x) host_x[17] = __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN());
    if (kind == inf_x) host_x[4096] = __float2bfloat16_rn(std::numeric_limits<float>::infinity());
    if (kind == nan_weight) host_weights[2] = std::numeric_limits<float>::quiet_NaN();
    check(cudaMemcpy(x.data, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(weights.data, host_weights.data(), sizeof(host_weights), cudaMemcpyHostToDevice));
  };
  const auto compare = [&](std::size_t token, const std::array<std::uint32_t, 6>& experts,
                           const char* what) {
    bool ep_nonfinite = false, split_nonfinite = false;
    const auto expected = reference(token, experts, ep_nonfinite);
    const auto actual = colsplit(token, experts, split_nonfinite);
    same_bits(actual, expected, what);
    assert(ep_nonfinite == split_nonfinite);
    return expected;
  };

  // MX up is a fixed top6 API. Exercise both ranks and multiple token counts
  // against the established span-up staging bytes, then reject every other k
  // without touching staging, scratch, hidden inputs or route weights.
  {
    set_inputs(random_x);
    constexpr std::size_t span_bytes = 2 * node_ws;
    DeviceBuffer sequential(span_bytes), mx(span_bytes);
    std::array<nv::Nvfp4ColsplitBatchM1, 2> batches{};
    std::array<int, 12> ids{};
    std::array<void*, 2> seq_staging{}, mx_staging{};
    for (unsigned rank = 0; rank < 2; ++rank) {
      for (int t = 0; t < 2; ++t) {
        batches[t].count = 6; batches[t].rank = rank; batches[t].world = 2;
        batches[t].group_end[0] = 3; batches[t].group_end[1] = 6;
        for (int r = 0; r < 6; ++r) {
          const int ordinal = (r + t) % 6;
          batches[t].blocks[r] = half[rank][ordinal]->data;
          batches[t].ordinals[r] = unsigned(ordinal);
          ids[t * 6 + r] = ordinal;
        }
        seq_staging[t] = nv::nvfp4_colsplit_m1_staging(sequential.data, 2, unsigned(t));
        mx_staging[t] = nv::nvfp4_colsplit_m1_staging(mx.data, 2, unsigned(t));
      }
      for (int tokens : {1, 2}) {
        check(cudaMemset(sequential.data, 0x5a, span_bytes));
        check(cudaMemset(mx.data, 0x5a, span_bytes));
        check(nv::nvfp4_colsplit_span_up(x.as<__nv_bfloat16>(), int(hidden), weights.as<float>(), 6,
            batches.data(), tokens, sequential.data, span_bytes, stream, seq_staging.data()));
        check(nv::nvfp4_colsplit_span_up_mx(x.as<__nv_bfloat16>(), int(hidden), weights.as<float>(), 6,
            batches.data(), tokens, ids.data(), 6, mx.data, span_bytes, stream, mx_staging.data()));
        check(cudaStreamSynchronize(stream));
        const auto staging_bytes = std::size_t(tokens) * nv::nvfp4_colsplit_m1_staging_stride(2);
        std::vector<unsigned char> expected(staging_bytes), actual(staging_bytes);
        check(cudaMemcpy(expected.data(), seq_staging[0], staging_bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual.data(), mx_staging[0], staging_bytes, cudaMemcpyDeviceToHost));
        assert(actual == expected);
      }
      for (int topk : {0, 1, 2, 3, 4, 5, 7}) {
        for (auto& batch : batches) {
          batch.count = unsigned(topk);
          batch.group_end[0] = unsigned(std::min(3, topk));
          batch.group_end[1] = unsigned(topk);
        }
        check(cudaMemset(mx.data, 0xa5, span_bytes));
        std::vector<unsigned char> before(span_bytes), after(span_bytes);
        check(cudaMemcpy(before.data(), mx.data, span_bytes, cudaMemcpyDeviceToHost));
        const auto status = nv::nvfp4_colsplit_span_up_mx(x.as<__nv_bfloat16>(), int(hidden),
            weights.as<float>(), 6, batches.data(), 2, ids.data(), topk, mx.data, span_bytes,
            stream, mx_staging.data());
        if (status != cudaErrorInvalidValue)
          std::fprintf(stderr, "MX up must reject topk=%d rank=%u before enqueue, actual=%d\n", topk, rank, int(status));
        assert(status == cudaErrorInvalidValue);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(after.data(), mx.data, span_bytes, cudaMemcpyDeviceToHost));
        assert(after == before);
      }
    }
    std::vector<__nv_bfloat16> unchanged_x(host_x.size());
    std::array<float, 12> unchanged_weights{};
    check(cudaMemcpy(unchanged_x.data(), x.data, host_x.size() * 2, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(unchanged_weights.data(), weights.data, sizeof(host_weights), cudaMemcpyDeviceToHost));
    assert(std::memcmp(unchanged_x.data(), host_x.data(), host_x.size() * 2) == 0);
    assert(std::memcmp(unchanged_weights.data(), host_weights.data(), sizeof(host_weights)) == 0);
    std::printf("MX up top6 identity and rejected-shape scratch/state checks: PASS\n");
  }
  for (const Input kind : {random_x, zero_x, subnormal_x, nan_x, inf_x, nan_weight}) {
    set_inputs(kind);
    for (unsigned split = 0; split <= 6; ++split)
      for (unsigned twist = 0; twist < 2; ++twist)
        for (std::size_t token = 0; token < 2; ++token) {
          const auto expected = compare(token, experts_for(split, twist), "inputs");
          const bool finite = std::all_of(expected.begin(), expected.end(),
                                          [](float value) { return std::isfinite(value); });
          if (kind == random_x) assert(finite && std::any_of(expected.begin(), expected.end(),
                                                             [](float value) { return value != 0.f; }));
          if (kind == zero_x) assert(std::all_of(expected.begin(), expected.end(),
                                                 [](float value) { return value == 0.f; }));
          // A bad hidden group or route weight (set in token 0's inputs only)
          // NaNs every column of that token, as today; token 1 stays finite.
          if (kind == nan_x || kind == inf_x || kind == nan_weight)
            assert(token == 0 ? std::all_of(expected.begin(), expected.end(),
                                            [](float value) { return std::isnan(value); })
                              : finite);
        }
  }
  // One activation column overflows inside one rank's W1 half (that row's
  // packed weights at E2M1 6, its scales at E4M3 448, a huge weight_scale_2):
  // SwiGLU turns it into NaN, the full-row W2 quantization of both ranks
  // raises route 4's W2 error flag, and all 5120 columns are NaN as today.
  set_inputs(positive_x);
  for (const std::size_t row : {std::size_t{37}, cs::up_rows + 37}) {
    auto& block = host_blocks[4];
    for (std::size_t i = 0; i < 5120 / 2; ++i) block[row * 2560 + i] = 0x77;
    for (int group = 0; group < 320; ++group)
      block[5'898'240 + nv::nvfp4_scale_offset(static_cast<int>(row), group, 2304, 5120)] = 0x7e;
    const float huge = std::ldexp(1.f, 110);
    std::memcpy(block.data() + 6'635'520, &huge, 4);
    upload(4);
    for (const unsigned split : {0U, 3U, 6U}) {
      const auto expected = compare(0, experts_for(split, 1), "activation overflow");
      assert(std::all_of(expected.begin(), expected.end(), [](float value) { return std::isnan(value); }));
    }
    block = colsplit_full_block(4);
    upload(4);
  }

  // ---- the plugin entry: two ranks on two host threads, two tokens -------
  ColsplitLoopback loopback;
  std::array<ColsplitPeer, 2> peers{{{&loopback, 0}, {&loopback, 1}}};
  std::array<nv::ActivationInput, 2> activations{};
  for (unsigned rank = 0; rank < 2; ++rank) {
    activations[rank].tensor_parallel_world = 2;
    activations[rank].tensor_parallel_rank = rank;
    activations[rank].tensor_parallel_opaque = &peers[rank];
    activations[rank].all_gather_fp32 = &colsplit_loopback_gather;
  }
  const auto& plugin = nv::nvfp4_colsplit_routed_plugin();
  const auto package = nv::nvfp4_colsplit_package_descriptor(2);
  ColsplitNode node(cs::kernel_id, 2);
  std::array<void*, 2> synchronous{}, deferred{};
  for (unsigned rank = 0; rank < 2; ++rank) {
    const char* reason = nullptr;
    synchronous[rank] = plugin.create(&activations[rank], &package, &reason);  // main(): SYNC_FINITE=1
    assert(synchronous[rank] != nullptr);
    ColsplitEnv sticky("MIRAGE_V41_NVFP4_SYNC_FINITE", "0");
    deferred[rank] = plugin.create(&activations[rank], &package, &reason);
    assert(deferred[rank] != nullptr && plugin.validate_node(deferred[rank], &node.node, &domain, &reason));
  }
  DeviceBuffer pws0(2 * node_ws), pws1(2 * node_ws), pout0(2 * hidden * 4), pout1(2 * hidden * 4);
  std::array<cudaStream_t, 2> streams{};
  for (auto& value : streams) check(cudaStreamCreate(&value));
  const auto run_plugin = [&](const std::array<void*, 2>& instances,
                              const std::array<std::array<std::uint32_t, 6>, 2>& experts,
                              std::array<mirage::KernelStatusV1, 2>& status) {
    // Bindings in scrambled order: the launch restores expert order per token.
    constexpr std::array<unsigned, 12> scramble{7, 2, 11, 0, 5, 9, 1, 10, 4, 6, 3, 8};
    std::array<std::array<mirage::RoutedExpertBindingV1, 12>, 2> routes{};
    std::array<std::array<std::uint32_t, 12>, 2> ordinals{};
    for (unsigned rank = 0; rank < 2; ++rank)
      for (unsigned i = 0; i < 12; ++i) {
        const unsigned ordinal = scramble[i], token = ordinal / 6, slot = ordinal % 6;
        routes[rank][i] = {0, experts[token][slot], ordinal, 1, half[rank][slot]->data, cs::slot_bytes};
        ordinals[rank][i] = ordinal;
      }
    DeviceBuffer* outs[2] = {&pout0, &pout1};
    DeviceBuffer* wss[2] = {&pws0, &pws1};
    const auto launch_rank = [&](unsigned rank) {
      check(cudaMemset(outs[rank]->data, 0x5a, 2 * hidden * 4));
      const nv::RoutedColsplitLaunch request{&node.node, &domain, routes[rank].data(), ordinals[rank].data(),
          12, 2, x.data, weights.data, outs[rank]->data, wss[rank]->data, 2 * node_ws, streams[rank]};
      status[rank] = nv::launch_nvfp4_colsplit(instances[rank], request);
      check(cudaStreamSynchronize(streams[rank]));
    };
    std::thread peer([&] { launch_rank(1); });
    launch_rank(0);
    peer.join();
  };
  const auto plugin_result = [&](std::size_t token) {
    std::vector<float> host0(hidden), host1(hidden), result(hidden);
    check(cudaMemcpy(host0.data(), pout0.as<float>() + token * hidden, hidden * 4, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(host1.data(), pout1.as<float>() + token * hidden, hidden * 4, cudaMemcpyDeviceToHost));
    assert(untouched(host0.data() + cs::down_rows, cs::down_rows) && untouched(host1.data(), cs::down_rows));
    std::copy_n(host0.data(), cs::down_rows, result.data());
    std::copy_n(host1.data() + cs::down_rows, cs::down_rows, result.data() + cs::down_rows);
    return result;
  };
  // A bad token 0 must not poison finite token 1 when the launch queues all
  // ups before all downs. Reuse both instances for finite input afterward too.
  for (const Input kind : {random_x, nan_x, random_x}) {
    set_inputs(kind);
    for (const auto splits : {std::array<unsigned, 2>{2, 5}, {6, 0}, {3, 3}}) {
      const std::array<std::array<std::uint32_t, 6>, 2> experts{experts_for(splits[0], 0),
                                                                 experts_for(splits[1], 1)};
      std::array<std::vector<float>, 2> expected;
      bool ep_nonfinite = false;
      for (std::size_t token = 0; token < 2; ++token) {
        bool token_nonfinite = false;
        expected[token] = reference(token, experts[token], token_nonfinite);
        ep_nonfinite = ep_nonfinite || token_nonfinite;
      }
      std::array<mirage::KernelStatusV1, 2> status{};
      const auto calls = loopback.calls;
      run_plugin(synchronous, experts, status);
      assert(loopback.calls == calls + 4);  // one gather per token and rank
      for (std::size_t token = 0; token < 2; ++token) same_bits(plugin_result(token), expected[token], "plugin");
      // Synchronous finite checks reject on every rank whose half is nonfinite;
      // here a bad input NaNs both halves.
      for (const auto value : status)
        assert(value == (ep_nonfinite ? mirage::KernelStatusV1::launch_failure : mirage::KernelStatusV1::success));
      run_plugin(deferred, experts, status);
      for (std::size_t token = 0; token < 2; ++token) same_bits(plugin_result(token), expected[token], "deferred");
      bool split_nonfinite = false;
      for (unsigned rank = 0; rank < 2; ++rank) {
        assert(status[rank] == mirage::KernelStatusV1::success);
        split_nonfinite = nv::nvfp4_owner_nonfinite(deferred[rank]) || split_nonfinite;
      }
      assert(split_nonfinite == ep_nonfinite && !nv::nvfp4_owner_nonfinite(deferred[0]));
    }
  }
  for (auto value : streams) check(cudaStreamDestroy(value));
  for (unsigned rank = 0; rank < 2; ++rank) {
    plugin.destroy(synchronous[rank]);
    plugin.destroy(deferred[rank]);
  }
  nv::nvfp4_routed_plugin().destroy(ep);
  check(cudaStreamDestroy(stream));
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
  test_colsplit_contract();
  test_colsplit_m1();
  test_native_cuda_gate();
  test_packed_projection_alignment();
  test_row_weighted_swiglu();
  std::printf("mirage_deepseek_v41_nvfp4_ffn_test: PASS small_mma_prefetch_setting=%s\n",
              small_mma_prefetch_setting());
  return 0;
}
