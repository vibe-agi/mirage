// Bounded numerical/performance probe. Online inference uses no checkpoint or
// PyTorch; this Driver-only probe consumes one already-built Mirage FP4 Block.
#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* detail{};
  static_cast<void>(cuGetErrorString(result, &detail));
  throw std::runtime_error(std::string(operation) + ": " +
                           (detail ? detail : "unknown CUDA error"));
}

std::vector<char> read(const fs::path& path, std::size_t expected) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || stream.tellg() != static_cast<std::streamoff>(expected))
    throw std::runtime_error("artifact size differs: " + path.string());
  std::vector<char> value(expected);
  stream.seekg(0);
  if (!stream.read(value.data(), static_cast<std::streamsize>(expected)))
    throw std::runtime_error("artifact read failed: " + path.string());
  return value;
}

struct Context {
  CUdevice device{};
  CUcontext value{};
  Context() {
    check(cuInit(0), "cuInit");
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    int major{}, minor{};
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                               device), "read GPU major");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                               device), "read GPU minor");
    if (major != 12 || minor != 1)
      throw std::runtime_error("V4 Expert gate requires GB10/sm_121");
    check(cuDevicePrimaryCtxRetain(&value, device), "retain CUDA context");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      throw std::runtime_error("push CUDA context failed");
    }
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != value ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS)
      std::terminate();
  }
};

struct Stream {
  CUstream value{};
  Stream() { check(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "create stream"); }
  ~Stream() { if (cuStreamDestroy(value) != CUDA_SUCCESS) std::terminate(); }
};

struct Buffer {
  CUdeviceptr value{};
  explicit Buffer(std::size_t bytes) { check(cuMemAlloc(&value, bytes), "allocate device buffer"); }
  ~Buffer() { if (cuMemFree(value) != CUDA_SUCCESS) std::terminate(); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

struct Module {
  CUmodule module{};
  CUfunction function{};
  void open(const fs::path& path, const char* entry, int shared_bytes) {
    check(cuModuleLoad(&module, path.c_str()), "load AOT cubin");
    check(cuModuleGetFunction(&function, module, entry), "resolve AOT entry");
    check(cuFuncSetAttribute(function,
                             CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                             shared_bytes), "set AOT shared-memory bound");
    check(cuFuncLoad(function), "preload AOT entry");
  }
  ~Module() { if (module && cuModuleUnload(module) != CUDA_SUCCESS) std::terminate(); }
};

struct Event {
  CUevent value{};
  Event() { check(cuEventCreate(&value, CU_EVENT_DEFAULT), "create event"); }
  ~Event() { if (cuEventDestroy(value) != CUDA_SUCCESS) std::terminate(); }
};

void compare(CUdeviceptr actual, const fs::path& oracle, std::size_t bytes,
             CUstream stream) {
  check(cuStreamSynchronize(stream), "drain numerical stage");
  const auto expected = read(oracle, bytes);
  std::vector<char> observed(bytes);
  check(cuMemcpyDtoH(observed.data(), actual, bytes), "download numerical stage");
  const auto mismatch = std::mismatch(observed.begin(), observed.end(), expected.begin());
  if (mismatch.first != observed.end()) {
    const auto byte = static_cast<std::size_t>(mismatch.first - observed.begin());
    std::size_t differences{};
    for (std::size_t index = 0; index < bytes; ++index)
      differences += observed[index] != expected[index];
    throw std::runtime_error(oracle.filename().string() + " differs at byte " +
                             std::to_string(byte) + " (observed=" +
                             std::to_string(static_cast<unsigned char>(observed[byte])) +
                             ", expected=" +
                             std::to_string(static_cast<unsigned char>(expected[byte])) +
                             ", differing_bytes=" + std::to_string(differences) + ")");
  }
}

constexpr std::size_t w1_bytes = 2048U * 4096U / 2U;
constexpr std::size_t w1_scale_bytes = 2048U * 4096U / 32U;
constexpr std::size_t w2_bytes = 4096U * 2048U / 2U;
constexpr std::size_t w2_scale_bytes = 4096U * 2048U / 32U;
constexpr std::size_t w3_bytes = w1_bytes;
constexpr std::size_t w3_scale_bytes = w1_scale_bytes;
constexpr std::size_t w1_scale_at = w1_bytes;
constexpr std::size_t w2_at = w1_scale_at + w1_scale_bytes;
constexpr std::size_t w2_scale_at = w2_at + w2_bytes;
constexpr std::size_t w3_at = w2_scale_at + w2_scale_bytes;
constexpr std::size_t w3_scale_at = w3_at + w3_bytes;
constexpr std::size_t pack_bytes = w3_scale_at + w3_scale_bytes;
static_assert(pack_bytes == 13'369'344);

int run_shared(const fs::path& aot, const fs::path& package,
               const fs::path& oracle) {
  constexpr int shared_smem = 20608;
  constexpr std::size_t weight_bytes = 2048U * 4096U;
  constexpr std::size_t scale_bytes = (2048U / 128U) * (4096U / 128U);
  constexpr std::size_t shared_w2_at = weight_bytes + scale_bytes;
  constexpr std::size_t shared_w3_at = 2 * (weight_bytes + scale_bytes);
  constexpr std::size_t shared_pack_bytes = 3 * (weight_bytes + scale_bytes);
  static_assert(shared_pack_bytes == 25'167'360);
  const auto pack = read(package / "shared.pack", shared_pack_bytes);
  const auto input = read(oracle / "input_bf16.bin", 4096 * 2);

  Context context;
  Stream stream;
  Module quant_hidden, shared_up, quant_swiglu, shared_down, glue;
  quant_hidden.open(aot / "cubins/quant_hidden.cubin", "act_quant_kernel__kernel", 8192);
  shared_up.open(aot / "cubins/shared_up.cubin", "fp8_gemm_kernel__kernel", shared_smem);
  quant_swiglu.open(aot / "cubins/quant_swiglu.cubin", "act_quant_kernel__kernel", 8192);
  shared_down.open(aot / "cubins/shared_down.cubin", "fp8_gemm_kernel__kernel", shared_smem);
  glue.open(aot / "cubins/glue.cubin", "deepseek_v4_swiglu", 0);
  Buffer weights(shared_pack_bytes), hidden(4096 * 2), hidden_fp8(4096),
      hidden_scale(4096 / 128), gate(2048 * 2), up(2048 * 2),
      activation(2048 * 2), activation_fp8(2048),
      activation_scale(2048 / 128), output(4096 * 2);
  check(cuMemcpyHtoD(weights.value, pack.data(), pack.size()), "upload shared Block");
  check(cuMemcpyHtoD(hidden.value, input.data(), input.size()), "upload shared input");
  int rows = 1;
  const auto launch_chain = [&] {
    std::array<void*, 4> qargs{&hidden_scale.value, &hidden.value,
                              &hidden_fp8.value, &rows};
    check(cuLaunchKernel(quant_hidden.function, 1, 32, 1, 128, 1, 1, 8192,
                         stream.value, qargs.data(), nullptr), "quantize shared input");
    CUdeviceptr w1 = weights.value, s1 = weights.value + weight_bytes;
    CUdeviceptr w2 = weights.value + shared_w2_at;
    CUdeviceptr s2 = w2 + weight_bytes;
    CUdeviceptr w3 = weights.value + shared_w3_at;
    CUdeviceptr s3 = w3 + weight_bytes;
    std::array<void*, 6> gate_args{&hidden_fp8.value, &w1, &gate.value,
                                   &hidden_scale.value, &s1, &rows};
    std::array<void*, 6> up_args{&hidden_fp8.value, &w3, &up.value,
                                 &hidden_scale.value, &s3, &rows};
    check(cuLaunchKernel(shared_up.function, 16, 1, 1, 128, 1, 1, shared_smem,
                         stream.value, gate_args.data(), nullptr), "shared gate");
    check(cuLaunchKernel(shared_up.function, 16, 1, 1, 128, 1, 1, shared_smem,
                         stream.value, up_args.data(), nullptr), "shared up");
    std::array<void*, 3> glue_args{&gate.value, &up.value, &activation.value};
    check(cuLaunchKernel(glue.function, 8, 1, 1, 256, 1, 1, 0,
                         stream.value, glue_args.data(), nullptr), "shared SwiGLU");
    std::array<void*, 4> q2args{&activation_scale.value, &activation.value,
                               &activation_fp8.value, &rows};
    check(cuLaunchKernel(quant_swiglu.function, 1, 16, 1, 128, 1, 1, 8192,
                         stream.value, q2args.data(), nullptr), "quantize shared SwiGLU");
    std::array<void*, 6> down_args{&activation_fp8.value, &w2, &output.value,
                                   &activation_scale.value, &s2, &rows};
    check(cuLaunchKernel(shared_down.function, 32, 1, 1, 128, 1, 1, shared_smem,
                         stream.value, down_args.data(), nullptr), "shared down");
  };
  // The single-change stage-1 AOT must agree on its first two launches; the
  // original stage-4 AOT failed this exact gate even after eight warmups.
  const auto snapshot = [&](CUdeviceptr source, std::size_t bytes) {
    check(cuStreamSynchronize(stream.value), "drain shared snapshot");
    std::vector<char> value(bytes);
    check(cuMemcpyDtoH(value.data(), source, bytes), "download shared snapshot");
    return value;
  };
  launch_chain();
  const std::array before{snapshot(gate.value, 2048 * 2),
                          snapshot(up.value, 2048 * 2),
                          snapshot(activation.value, 2048 * 2),
                          snapshot(output.value, 4096 * 2)};
  launch_chain();
  const std::array after{snapshot(gate.value, 2048 * 2),
                         snapshot(up.value, 2048 * 2),
                         snapshot(activation.value, 2048 * 2),
                         snapshot(output.value, 4096 * 2)};
  constexpr std::array labels{"gate", "up", "activation", "down"};
  for (std::size_t index = 0; index < before.size(); ++index) {
    if (before[index] != after[index])
      throw std::runtime_error(std::string("native shared ") + labels[index] +
                               " changed across identical fixed-buffer launches");
  }
  compare(gate.value, oracle / "shared_gate_bf16.bin", 2048 * 2, stream.value);
  compare(up.value, oracle / "shared_up_bf16.bin", 2048 * 2, stream.value);
  compare(activation.value, oracle / "shared_activation_bf16.bin",
          2048 * 2, stream.value);
  compare(output.value, oracle / "shared_bf16.bin", 4096 * 2, stream.value);
  Event start, end;
  check(cuEventRecord(start.value, stream.value), "start shared timing");
  constexpr int iterations = 100;
  for (int i = 0; i < iterations; ++i) launch_chain();
  check(cuEventRecord(end.value, stream.value), "end shared timing");
  check(cuEventSynchronize(end.value), "finish shared timing");
  float milliseconds{};
  check(cuEventElapsedTime(&milliseconds, start.value, end.value), "read shared timing");
  std::cout << "V4 shared FP8 Driver gate passed: 4 artifacts bit-exact; "
            << "mean_chain_us=" << milliseconds * 1000.0F / iterations << '\n';
  return 0;
}

int run_owner(const fs::path& aot, const fs::path& package,
              const fs::path& oracle, int owner) {
  if (owner != 0 && owner != 1)
    throw std::runtime_error("bounded owner must be 0 or 1");
  constexpr std::array<std::int64_t, 6> expected_ids{147, 78, 30, 248, 217, 179};
  const auto raw_ids = read(oracle / "route_ids_i64.bin", sizeof(expected_ids));
  std::array<std::int64_t, 6> ids{};
  std::memcpy(ids.data(), raw_ids.data(), raw_ids.size());
  if (ids != expected_ids)
    throw std::runtime_error("official layer-0 hash routes changed");
  constexpr std::array node0{30, 78};
  constexpr std::array node1{147, 179, 217, 248};
  const auto count = owner == 0 ? node0.size() : node1.size();
  const auto pack = read(package / "experts.pack", count * pack_bytes);
  const auto input = read(oracle / "input_bf16.bin", 4096 * 2);
  const auto host_route_weights = read(oracle / "route_weights_fp32.bin", 6 * 4);

  Context context;
  Stream stream;
  Module quant_hidden, gemm_up, quant_swiglu, gemm_down, glue;
  quant_hidden.open(aot / "cubins/quant_hidden.cubin", "act_quant_kernel__kernel", 8192);
  gemm_up.open(aot / "cubins/gemm_up.cubin", "fp4_gemm_kernel__kernel", 17360);
  quant_swiglu.open(aot / "cubins/quant_swiglu.cubin", "act_quant_kernel__kernel", 8192);
  gemm_down.open(aot / "cubins/gemm_down.cubin", "fp4_gemm_kernel__kernel", 17360);
  glue.open(aot / "cubins/glue.cubin", "deepseek_v4_swiglu", 0);
  CUfunction weighted{}, accumulate{};
  check(cuModuleGetFunction(&weighted, glue.module,
                            "deepseek_v4_weighted_swiglu_device"),
        "resolve device-weighted SwiGLU");
  check(cuModuleGetFunction(&accumulate, glue.module,
                            "deepseek_v4_accumulate_route"),
        "resolve routed FP32 accumulation");
  check(cuFuncLoad(weighted), "preload device-weighted SwiGLU");
  check(cuFuncLoad(accumulate), "preload routed FP32 accumulation");

  Buffer weights(pack.size()), hidden(4096 * 2), route_weights(6 * 4),
      hidden_fp8(4096), hidden_scale(4096 / 128),
      gate(2048 * 2), up(2048 * 2), activation(2048 * 2),
      activation_fp8(2048), activation_scale(2048 / 128),
      expert_output(4096 * 2), partial(4096 * 4);
  check(cuMemcpyHtoD(weights.value, pack.data(), pack.size()), "upload owner Blocks");
  check(cuMemcpyHtoD(hidden.value, input.data(), input.size()), "upload owner input");
  check(cuMemcpyHtoD(route_weights.value, host_route_weights.data(),
                      host_route_weights.size()), "upload route weights");
  int rows = 1;
  const auto launch = [&](bool diagnostic) {
    check(cuMemsetD8Async(partial.value, 0, 4096 * 4, stream.value),
          "clear owner FP32 partial");
    std::array<void*, 4> qargs{&hidden_scale.value, &hidden.value,
                              &hidden_fp8.value, &rows};
    check(cuLaunchKernel(quant_hidden.function, 1, 32, 1, 128, 1, 1, 8192,
                         stream.value, qargs.data(), nullptr), "quantize owner input");
    for (std::size_t ordinal = 0; ordinal < count; ++ordinal) {
      const int expert_id = owner == 0 ? node0[ordinal] : node1[ordinal];
      const auto found = std::find(ids.begin(), ids.end(), expert_id);
      if (found == ids.end()) throw std::runtime_error("owner route is absent");
      int slot = static_cast<int>(found - ids.begin());
      CUdeviceptr block = weights.value + ordinal * pack_bytes;
      CUdeviceptr w1 = block, s1 = block + w1_scale_at;
      CUdeviceptr w2 = block + w2_at, s2 = block + w2_scale_at;
      CUdeviceptr w3 = block + w3_at, s3 = block + w3_scale_at;
      std::array<void*, 6> gate_args{&hidden_fp8.value, &w1, &gate.value,
                                     &hidden_scale.value, &s1, &rows};
      std::array<void*, 6> up_args{&hidden_fp8.value, &w3, &up.value,
                                   &hidden_scale.value, &s3, &rows};
      check(cuLaunchKernel(gemm_up.function, 16, 1, 1, 128, 1, 1, 17360,
                           stream.value, gate_args.data(), nullptr), "owner gate");
      check(cuLaunchKernel(gemm_up.function, 16, 1, 1, 128, 1, 1, 17360,
                           stream.value, up_args.data(), nullptr), "owner up");
      std::array<void*, 5> glue_args{&gate.value, &up.value,
                                     &route_weights.value, &slot,
                                     &activation.value};
      check(cuLaunchKernel(weighted, 8, 1, 1, 256, 1, 1, 0,
                           stream.value, glue_args.data(), nullptr),
            "owner weighted SwiGLU");
      std::array<void*, 4> q2args{&activation_scale.value, &activation.value,
                                 &activation_fp8.value, &rows};
      check(cuLaunchKernel(quant_swiglu.function, 1, 16, 1, 128, 1, 1, 8192,
                           stream.value, q2args.data(), nullptr),
            "quantize owner activation");
      std::array<void*, 6> down_args{&activation_fp8.value, &w2,
                                     &expert_output.value,
                                     &activation_scale.value, &s2, &rows};
      check(cuLaunchKernel(gemm_down.function, 32, 1, 1, 128, 1, 1, 17360,
                           stream.value, down_args.data(), nullptr),
            "owner down");
      if (diagnostic)
        compare(expert_output.value,
                oracle / ("expert_" + std::to_string(expert_id) + "_bf16.bin"),
                4096 * 2, stream.value);
      std::array<void*, 2> add_args{&expert_output.value, &partial.value};
      check(cuLaunchKernel(accumulate, 16, 1, 1, 256, 1, 1, 0,
                           stream.value, add_args.data(), nullptr),
            "accumulate owner partial");
    }
  };
  launch(true);
  compare(partial.value, oracle / ("owner" + std::to_string(owner) + "_fp32.bin"),
          4096 * 4, stream.value);
  Event start, end;
  check(cuEventRecord(start.value, stream.value), "start owner timing");
  constexpr int iterations = 100;
  for (int i = 0; i < iterations; ++i) launch(false);
  check(cuEventRecord(end.value, stream.value), "end owner timing");
  check(cuEventSynchronize(end.value), "finish owner timing");
  float milliseconds{};
  check(cuEventElapsedTime(&milliseconds, start.value, end.value), "read owner timing");
  compare(partial.value, oracle / ("owner" + std::to_string(owner) + "_fp32.bin"),
          4096 * 4, stream.value);
  std::cout << "V4 layer-0 owner" << owner << " Driver gate passed: "
            << count << " official routes, bit-exact FP32 partial; mean_owner_us="
            << milliseconds * 1000.0F / iterations << '\n';
  return 0;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 5 && std::string(argv[1]) == "--shared")
    return run_shared(argv[2], argv[3], argv[4]);
  if (argc == 6 && std::string(argv[1]) == "--owner")
    return run_owner(argv[2], argv[3], argv[4], std::stoi(argv[5]));
  if (argc != 4 && argc != 5)
    throw std::runtime_error("usage: expert_driver AOT_BUNDLE EXPERT_PACKAGE ORACLE [ROUTE_WEIGHT]");
  const bool weighted = argc == 5;
  float route_weight = weighted ? std::stof(argv[4]) : 1.0F;
  if (!std::isfinite(route_weight) || route_weight < 0)
    throw std::runtime_error("route weight must be finite and nonnegative");
  const fs::path aot(argv[1]), package(argv[2]), oracle(argv[3]);
  const auto pack = read(package / "experts.pack", pack_bytes);
  const auto input = read(oracle / "input_bf16.bin", 4096 * 2);

  Context context;
  Stream stream;
  Module quant_hidden, gemm_up, quant_swiglu, gemm_down, glue;
  quant_hidden.open(aot / "cubins/quant_hidden.cubin", "act_quant_kernel__kernel", 8192);
  gemm_up.open(aot / "cubins/gemm_up.cubin", "fp4_gemm_kernel__kernel", 17360);
  quant_swiglu.open(aot / "cubins/quant_swiglu.cubin", "act_quant_kernel__kernel", 8192);
  gemm_down.open(aot / "cubins/gemm_down.cubin", "fp4_gemm_kernel__kernel", 17360);
  glue.open(aot / "cubins/glue.cubin", "deepseek_v4_swiglu", 0);
  CUfunction weighted_swiglu{};
  if (weighted) {
    check(cuModuleGetFunction(&weighted_swiglu, glue.module,
                              "deepseek_v4_weighted_swiglu"),
          "resolve weighted SwiGLU");
    check(cuFuncLoad(weighted_swiglu), "preload weighted SwiGLU");
  }
  Buffer weights(pack_bytes), hidden(4096 * 2), hidden_fp8(4096),
      hidden_scale(4096 / 128), gate(2048 * 2), up(2048 * 2),
      activation(2048 * 2), activation_fp8(2048),
      activation_scale(2048 / 128), output(4096 * 2);
  check(cuMemcpyHtoD(weights.value, pack.data(), pack.size()), "upload Expert Block");
  check(cuMemcpyHtoD(hidden.value, input.data(), input.size()), "upload input");
  int rows = 1;
  const auto launch_chain = [&] {
    std::array<void*, 4> quant_args{&hidden_scale.value, &hidden.value,
                                   &hidden_fp8.value, &rows};
    check(cuLaunchKernel(quant_hidden.function, 1, 32, 1, 128, 1, 1, 8192,
                         stream.value, quant_args.data(), nullptr), "quantize hidden");
    CUdeviceptr w1 = weights.value, s1 = weights.value + w1_scale_at;
    CUdeviceptr w2 = weights.value + w2_at, s2 = weights.value + w2_scale_at;
    CUdeviceptr w3 = weights.value + w3_at, s3 = weights.value + w3_scale_at;
    std::array<void*, 6> gate_args{&hidden_fp8.value, &w1, &gate.value,
                                   &hidden_scale.value, &s1, &rows};
    std::array<void*, 6> up_args{&hidden_fp8.value, &w3, &up.value,
                                 &hidden_scale.value, &s3, &rows};
    check(cuLaunchKernel(gemm_up.function, 16, 1, 1, 128, 1, 1, 17360,
                         stream.value, gate_args.data(), nullptr), "project gate");
    check(cuLaunchKernel(gemm_up.function, 16, 1, 1, 128, 1, 1, 17360,
                         stream.value, up_args.data(), nullptr), "project up");
    std::array<void*, 4> glue_args{&gate.value, &up.value,
                                  &route_weight, &activation.value};
    if (weighted) {
      check(cuLaunchKernel(weighted_swiglu, 8, 1, 1, 256, 1, 1, 0,
                           stream.value, glue_args.data(), nullptr), "weighted SwiGLU");
    } else {
      std::array<void*, 3> unweighted_args{&gate.value, &up.value,
                                           &activation.value};
      check(cuLaunchKernel(glue.function, 8, 1, 1, 256, 1, 1, 0,
                           stream.value, unweighted_args.data(), nullptr), "SwiGLU");
    }
    std::array<void*, 4> quant_swiglu_args{&activation_scale.value,
                                          &activation.value,
                                          &activation_fp8.value, &rows};
    check(cuLaunchKernel(quant_swiglu.function, 1, 16, 1, 128, 1, 1, 8192,
                         stream.value, quant_swiglu_args.data(), nullptr),
          "quantize SwiGLU");
    std::array<void*, 6> down_args{&activation_fp8.value, &w2, &output.value,
                                   &activation_scale.value, &s2, &rows};
    check(cuLaunchKernel(gemm_down.function, 32, 1, 1, 128, 1, 1, 17360,
                         stream.value, down_args.data(), nullptr), "project down");
  };

  // Compare every intermediate after the first execution, not just final text.
  // The separate staged launches below keep the same stream and operands.
  launch_chain();
  compare(hidden_fp8.value, oracle / "input_fp8.bin", 4096, stream.value);
  compare(hidden_scale.value, oracle / "input_scale_e8m0.bin", 32, stream.value);
  compare(gate.value, oracle / "gate_bf16.bin", 4096, stream.value);
  compare(up.value, oracle / "up_bf16.bin", 4096, stream.value);
  compare(activation.value, oracle / "swiglu_bf16.bin", 4096, stream.value);
  compare(activation_fp8.value, oracle / "swiglu_fp8.bin", 2048, stream.value);
  compare(activation_scale.value, oracle / "swiglu_scale_e8m0.bin", 16, stream.value);
  compare(output.value, oracle / "output_bf16.bin", 8192, stream.value);

  Event start, end;
  check(cuEventRecord(start.value, stream.value), "start timing");
  constexpr int iterations = 100;
  for (int i = 0; i < iterations; ++i) launch_chain();
  check(cuEventRecord(end.value, stream.value), "end timing");
  check(cuEventSynchronize(end.value), "finish timing");
  float milliseconds{};
  check(cuEventElapsedTime(&milliseconds, start.value, end.value), "read timing");
  compare(output.value, oracle / "output_bf16.bin", 8192, stream.value);
  std::cout << "V4 official Expert FP4 Driver gate passed: 8 artifacts bit-exact; "
            << "mean_chain_us=" << milliseconds * 1000.0F / iterations << '\n';
  return 0;
} catch (const std::exception& error) {
  std::cerr << "V4 Expert Driver gate: " << error.what() << '\n';
  return 1;
}
