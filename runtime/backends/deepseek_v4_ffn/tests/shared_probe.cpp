#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"

#include <cuda.h>
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace native = mirage::backends::deepseek_v4_ffn;
namespace {
void require(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}
void cuda(CUresult status, const char* why) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(why);
}
std::vector<char> read(const fs::path& path, std::size_t bytes) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream && stream.tellg() == static_cast<std::streamoff>(bytes),
          "shared probe artifact extent differs");
  std::vector<char> value(bytes);
  stream.seekg(0);
  require(static_cast<bool>(stream.read(value.data(), value.size())),
          "shared probe artifact read failed");
  return value;
}
std::string sha256(const std::vector<char>& payload) {
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  require(SHA256(reinterpret_cast<const unsigned char*>(payload.data()),
                 payload.size(), digest.data()) != nullptr,
          "shared pack SHA-256 failed");
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  for (auto byte : digest) {
    result += digits[byte >> 4];
    result += digits[byte & 15];
  }
  return result;
}
struct Context {
  CUdevice device{};
  CUcontext value{};
  Context() {
    cuda(cuInit(0), "cuInit");
    cuda(cuDeviceGet(&device, 0), "cuDeviceGet");
    cuda(cuDevicePrimaryCtxRetain(&value, device), "retain CUDA context");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      throw std::runtime_error("push CUDA context failed");
    }
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != value ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
struct Stream {
  CUstream value{};
  Stream() { cuda(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "create stream"); }
  ~Stream() {
    if (cuStreamSynchronize(value) != CUDA_SUCCESS ||
        cuStreamDestroy(value) != CUDA_SUCCESS) std::terminate();
  }
};
struct Buffer {
  CUdeviceptr value{};
  explicit Buffer(std::size_t bytes) { cuda(cuMemAlloc(&value, bytes), "allocate buffer"); }
  ~Buffer() { if (cuMemFree(value) != CUDA_SUCCESS) std::terminate(); }
};
void compare(CUdeviceptr source, const fs::path& expected,
             std::size_t bytes, CUstream stream) {
  cuda(cuStreamSynchronize(stream), "drain shared Plugin");
  const auto wanted = read(expected, bytes);
  std::vector<char> actual(bytes);
  cuda(cuMemcpyDtoH(actual.data(), source, bytes), "read shared Plugin output");
  const auto mismatch = std::mismatch(actual.begin(), actual.end(), wanted.begin());
  if (mismatch.first != actual.end())
    throw std::runtime_error(expected.filename().string() + " differs at byte " +
                             std::to_string(mismatch.first - actual.begin()));
}
constexpr std::size_t weight_bytes = 2048U * 4096U;
constexpr std::size_t scale_bytes = 512;
constexpr std::size_t block_bytes = 3 * (weight_bytes + scale_bytes);
static_assert(block_bytes == 25'167'360);
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3, "usage: shared_probe SHARED_PACKAGE ORACLE");
  const fs::path package(argv[1]), oracle(argv[2]);
  const auto pack = read(package / "shared.pack", block_bytes);
  require(sha256(pack) ==
              "c6ca55bbcd18d49ecb438313436753038dd030255453404673ea82d041e6bea9",
          "shared Package payload identity differs");
  const auto hidden_raw = read(oracle / "input_bf16.bin", 4096 * 2);
  const auto routed_raw = read(oracle / "routed_fp32.bin", 4096 * 4);

  const mirage::RuntimeTensorDescriptorV1 shared_input{
      "hidden", 8192, mirage::ScalarType::bf16, 2,
      {1, 4096, 0, 0}, {4096, 1, 0, 0}};
  const mirage::RuntimeTensorDescriptorV1 shared_output{
      "shared", 8192, mirage::ScalarType::bf16, 2,
      {1, 4096, 0, 0}, {4096, 1, 0, 0}};
  const mirage::RuntimeTensorDescriptorV1 combine_inputs[]{
      {"routed", 16384, mirage::ScalarType::fp32, 2,
       {1, 4096, 0, 0}, {4096, 1, 0, 0}},
      {"shared", 8192, mirage::ScalarType::bf16, 2,
       {1, 4096, 0, 0}, {4096, 1, 0, 0}}};
  const mirage::RuntimeTensorDescriptorV1 final_output{
      "ffn", 8192, mirage::ScalarType::bf16, 2,
      {1, 4096, 0, 0}, {4096, 1, 0, 0}};
  const mirage::ResidentOperandDescriptorV1 operands[]{
      {"shared.w1.weight", 0, weight_bytes, mirage::ScalarType::fp8_e4m3, 2,
       {2048, 4096, 0, 0}, {4096, 1, 0, 0}},
      {"shared.w1.scale", weight_bytes, scale_bytes, mirage::ScalarType::uint8, 2,
       {16, 32, 0, 0}, {32, 1, 0, 0}},
      {"shared.w2.weight", weight_bytes + scale_bytes, weight_bytes,
       mirage::ScalarType::fp8_e4m3, 2,
       {4096, 2048, 0, 0}, {2048, 1, 0, 0}},
      {"shared.w2.scale", 2 * weight_bytes + scale_bytes, scale_bytes,
       mirage::ScalarType::uint8, 2,
       {32, 16, 0, 0}, {16, 1, 0, 0}},
      {"shared.w3.weight", 2 * (weight_bytes + scale_bytes), weight_bytes,
       mirage::ScalarType::fp8_e4m3, 2,
       {2048, 4096, 0, 0}, {4096, 1, 0, 0}},
      {"shared.w3.scale", 3 * weight_bytes + 2 * scale_bytes, scale_bytes,
       mirage::ScalarType::uint8, 2,
       {16, 32, 0, 0}, {32, 1, 0, 0}}};
  const mirage::ResidentNodeDescriptorV1 shared_node{
      "layer.0.shared", "deepseek_v4.fp8_shared_expert.v1", "sm_121",
      18'944, 256, &shared_input, 1, &shared_output, 1,
      nullptr, 0, operands, 6};
  const mirage::ResidentNodeDescriptorV1 combine_node{
      "layer.0.ffn_combine", "deepseek_v4.ffn_combine.v1", "sm_121",
      0, 256, combine_inputs, 2, &final_output, 1,
      nullptr, 0, nullptr, 0};
  const auto& plugin = native::shared_ffn_plugin();
  const char* reason{};
  require(plugin.validate(&shared_node, &reason) &&
              plugin.validate(&combine_node, &reason),
          "V4 shared/finish descriptor rejected");
  auto wrong_shared = shared_node;
  wrong_shared.workspace_bytes = 0;
  require(!plugin.validate(&wrong_shared, &reason),
          "undersized shared workspace admitted");
  auto wrong_roles = std::array{operands[0], operands[1], operands[2],
                                operands[3], operands[4], operands[5]};
  wrong_roles[4].view_id = "shared.w1.weight";
  wrong_shared = shared_node;
  wrong_shared.resident_operands = wrong_roles.data();
  require(!plugin.validate(&wrong_shared, &reason),
          "swapped shared Expert projection admitted");
  wrong_roles[4] = operands[4];
  wrong_roles[0].offset = std::numeric_limits<std::size_t>::max() - 15;
  require(!plugin.validate(&wrong_shared, &reason),
          "overflowing shared Expert offset admitted");

  auto context = std::make_shared<Context>();
  native::ActivationInput activation{context->value, context};
  const mirage::ResidentNodeDescriptorV1* nodes[]{&shared_node, &combine_node};
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
      plugin.create(&activation, nodes, 2, &reason), plugin.destroy);
  require(instance != nullptr, "V4 shared/finish Plugin activation failed");
  Buffer weights(block_bytes), hidden(hidden_raw.size()), routed(routed_raw.size()),
      shared(8192), final(8192), workspace(18'944);
  Stream stream;
  cuda(cuMemcpyHtoD(weights.value, pack.data(), pack.size()), "upload shared Block");
  cuda(cuMemcpyHtoD(hidden.value, hidden_raw.data(), hidden_raw.size()),
       "upload hidden");
  cuda(cuMemcpyHtoD(routed.value, routed_raw.data(), routed_raw.size()),
       "upload routed FP32 result");
  // Pageable uploads may still be in flight; the non-blocking stream must not race them.
  cuda(cuCtxSynchronize(), "drain uploads before Plugin launches");
  const void* shared_inputs[]{reinterpret_cast<const void*>(hidden.value)};
  void* shared_outputs[]{reinterpret_cast<void*>(shared.value)};
  const void* shared_operands[]{
      reinterpret_cast<const void*>(weights.value),
      reinterpret_cast<const void*>(weights.value + weight_bytes),
      reinterpret_cast<const void*>(weights.value + weight_bytes + scale_bytes),
      reinterpret_cast<const void*>(weights.value + 2 * weight_bytes + scale_bytes),
      reinterpret_cast<const void*>(weights.value + 2 * (weight_bytes + scale_bytes)),
      reinterpret_cast<const void*>(weights.value + 3 * weight_bytes + 2 * scale_bytes)};
  const mirage::ResidentLaunchV1 shared_launch{
      &shared_node, shared_inputs, shared_outputs, nullptr, shared_operands,
      reinterpret_cast<void*>(workspace.value), 1, 1, 0, stream.value};
  auto bad_launch = shared_launch;
  bad_launch.workspace = shared_outputs[0];
  require(plugin.launch(instance.get(), &bad_launch) ==
              static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch),
          "shared output/workspace alias admitted");
  for (int repeat = 0; repeat < 2; ++repeat) {
    require(plugin.launch(instance.get(), &shared_launch) ==
                static_cast<std::int32_t>(mirage::KernelStatusV1::success),
            "V4 shared Plugin launch failed");
    compare(shared.value, oracle / "shared_bf16.bin", 8192, stream.value);
  }
  const void* finish_inputs[]{reinterpret_cast<const void*>(routed.value),
                              reinterpret_cast<const void*>(shared.value)};
  void* finish_outputs[]{reinterpret_cast<void*>(final.value)};
  const mirage::ResidentLaunchV1 finish_launch{
      &combine_node, finish_inputs, finish_outputs, nullptr, nullptr, nullptr,
      1, 1, 0, stream.value};
  bad_launch = finish_launch;
  void* bad_finish_outputs[]{reinterpret_cast<void*>(routed.value)};
  bad_launch.outputs = bad_finish_outputs;
  require(plugin.launch(instance.get(), &bad_launch) ==
              static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch),
          "FFN combine input/output alias admitted");
  for (int repeat = 0; repeat < 2; ++repeat) {
    require(plugin.launch(instance.get(), &finish_launch) ==
                static_cast<std::int32_t>(mirage::KernelStatusV1::success),
            "V4 FFN combine Plugin launch failed");
    compare(final.value, oracle / "ffn_bf16.bin", 8192, stream.value);
  }
  instance.reset();
  std::cout << "V4 v1 shared/combine Plugin: BF16 outputs and negative gates passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "V4 shared Plugin probe failed: " << error.what() << '\n';
  return 1;
}
