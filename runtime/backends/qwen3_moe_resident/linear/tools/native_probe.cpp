// Pure CUDA Driver replay through ResidentKernelPluginV1, not a model forward.
// stdin: input BF16, W FP8, W scale I32, expected input FP8, full input scale,
// expected output BF16. Runs 2 instances x 2 allocation modes x 25 iterations.
#include "mirage/backends/qwen3_moe_resident/linear_plugin.hpp"
#include <cuda.h>
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace mirage;
using namespace mirage::backends::qwen3_moe_resident;

namespace {
void require(bool yes, const char* text) { if (!yes) throw std::runtime_error(text); }
void check(CUresult status, const char* label) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(label);
}
std::vector<std::byte> read(std::size_t count) {
  std::vector<std::byte> bytes(count);
  std::cin.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(count));
  require(std::cin.good(), "short native-probe input");
  return bytes;
}
void guard(const std::vector<std::byte>& v, std::size_t begin, std::size_t end) {
  require(std::all_of(v.begin() + begin, v.begin() + end,
                      [](auto b) { return b == std::byte{0xa5}; }), "native writable guard modified");
}
}

int main(int argc, char** argv) {
  try {
    require(argc == 2 || argc == 3, "usage: native_probe qkv|attention_output [TOKENS] < bound-input.raw; TOKENS selects C1024");
    const bool qkv = std::string_view(argv[1]) == "qkv";
    require(qkv || std::string_view(argv[1]) == "attention_output", "unknown projection");
    require(std::endian::native == std::endian::little, "probe requires little-endian host");
    const std::size_t n = qkv ? 5120 : 2048, k = qkv ? 2048 : 4096;
    std::size_t tokens = 1, capacity = argc == 3 ? 1024 : 1;
    if (argc == 3) {
      const std::string_view value(argv[2]);
      const auto parsed = std::from_chars(value.data(), value.data() + value.size(), tokens);
      require(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size() && tokens >= 1 && tokens <= capacity,
              "actual tokens must be in [1,1024]");
    }
    const auto packs = (k / 128 + 3) / 4, sf_bytes = packs * ((tokens + 3) / 4 * 4) * 4;
    const auto sf_offset = capacity * k, work_bytes = sf_offset + packs * ((capacity + 3) / 4 * 4) * 4;
    const auto output_bytes = capacity * n * 2;
    std::array<std::vector<std::byte>, 3> readonly{read(tokens * k * 2), read(n * k), read(n * packs * 4)};
    readonly[0].resize(capacity * k * 2, std::byte{0xcd});
    const auto expected_quant = read(tokens * k), expected_sf = read(sf_bytes), expected_output = read(tokens * n * 2);
    require(std::cin.peek() == std::char_traits<char>::eof(), "trailing native-probe input");
    RuntimeTensorDescriptorV1 input_desc{"in", capacity * k * 2, ScalarType::bf16, 2,
        {static_cast<std::int64_t>(capacity), static_cast<std::int64_t>(k)}, {static_cast<std::int64_t>(k), 1}};
    RuntimeTensorDescriptorV1 output_desc{"out", output_bytes, ScalarType::bf16, 2,
        {static_cast<std::int64_t>(capacity), static_cast<std::int64_t>(n)}, {static_cast<std::int64_t>(n), 1}};
    ResidentOperandDescriptorV1 operands[]{
        {"W", 0, n * k, ScalarType::fp8_e4m3, 2,
         {static_cast<std::int64_t>(n), static_cast<std::int64_t>(k)}, {static_cast<std::int64_t>(k), 1}},
        {"SF", n * k, n * packs * 4, ScalarType::int32, 2,
         {static_cast<std::int64_t>(n), static_cast<std::int64_t>(packs)}, {1, static_cast<std::int64_t>(n)}}};
    ResidentNodeDescriptorV1 descriptor{"bounded.qwen.linear",
        qkv ? "qwen3_moe.fp8_qkv.v1" : "qwen3_moe.fp8_attention_output.v1",
        "sm_121", work_bytes, 256, &input_desc, 1, &output_desc, 1, nullptr, 0, operands, 2};
    const auto& plugin = linear_plugin();
    require(plugin.validate(&descriptor, nullptr), "native descriptor rejected");
    check(cuInit(0), "cuInit");
    CUdevice device{}; CUcontext context{};
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain context");
    bool finished = false;
    auto owner = std::shared_ptr<const void>(context, [&](const void*) noexcept {
      // The outer failure handler quarantines the process with _Exit. Leave the
      // primary-context reference intact on that path, so stack unwinding does
      // not recycle GPU storage before the error can be reported.
      if (finished && cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::_Exit(1);
    });
    check(cuCtxPushCurrent(context), "push context");
    std::array<CUdeviceptr, 3> storage{};
    for (std::size_t i = 0; i < 3; ++i) {
      check(cuMemAlloc(&storage[i], readonly[i].size()), "allocate exact readonly");
      check(cuMemcpyHtoD(storage[i], readonly[i].data(), readonly[i].size()), "upload exact readonly");
    }
    check(cuCtxSynchronize(), "finish readonly uploads");
    CUstream stream{};
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create stream");
    constexpr std::size_t pad = 256;
    std::array<CUdeviceptr, 2> work{}, out{};
    for (std::size_t mode = 0; mode < 2; ++mode) {
      const auto padding = mode == 0 ? 2 * pad : 0;
      check(cuMemAlloc(&work[mode], work_bytes + padding), "allocate exact/guarded workspace");
      check(cuMemAlloc(&out[mode], output_bytes + padding), "allocate exact/guarded output");
    }
    LinearActivationInput activation{context, owner};
    const ResidentNodeDescriptorV1* nodes[]{&descriptor};
    void* instances[]{plugin.create(&activation, nodes, 1, nullptr), plugin.create(&activation, nodes, 1, nullptr)};
    require(instances[0] && instances[1], "native activation failed");
    const void* in_ptr[]{reinterpret_cast<void*>(storage[0])};
    const void* resident[]{reinterpret_cast<void*>(storage[1]), reinterpret_cast<void*>(storage[2])};
    std::vector<std::byte> workspace(work_bytes + 2 * pad), output(output_bytes + 2 * pad);
    std::size_t launches = 0;
    for (std::size_t mode = 0; mode < 2; ++mode) {
      const auto offset = mode == 0 ? pad : 0;
      for (std::size_t instance = 0; instance < 2; ++instance) {
        for (std::size_t repetition = 0; repetition < (argc == 3 ? 2U : 25U); ++repetition) {
          check(cuMemsetD8Async(work[mode], 0xa5, work_bytes + offset * 2, stream), "poison workspace");
          check(cuMemsetD8Async(out[mode], 0xa5, output_bytes + offset * 2, stream), "poison output");
          void* output_ptr[]{reinterpret_cast<void*>(out[mode] + offset)};
          ResidentLaunchV1 request{&descriptor, in_ptr, output_ptr, nullptr, resident,
              reinterpret_cast<void*>(work[mode] + offset), tokens, instance, repetition, stream};
          const auto result = plugin.launch(instances[instance], &request);
          check(cuStreamSynchronize(stream), "drain native projection");
          require(result == 0, "native projection failed");
          check(cuMemcpyDtoH(workspace.data(), work[mode], work_bytes + offset * 2), "read full workspace");
          check(cuMemcpyDtoH(output.data(), out[mode], output_bytes + offset * 2), "read full output");
          guard(workspace, 0, offset); guard(workspace, offset + work_bytes, offset * 2 + work_bytes);
          guard(output, 0, offset); guard(output, offset + output_bytes, offset * 2 + output_bytes);
          guard(workspace, offset + tokens * k, offset + sf_offset);
          guard(workspace, offset + sf_offset + sf_bytes, offset + work_bytes);
          guard(output, offset + tokens * n * 2, offset + output_bytes);
          require(std::equal(expected_quant.begin(), expected_quant.end(), workspace.begin() + offset),
                  "native input FP8 differs from pinned vLLM oracle");
          require(std::equal(expected_sf.begin(), expected_sf.end(), workspace.begin() + offset + sf_offset),
                  "native complete input scale differs from pinned vLLM oracle");
          require(std::equal(expected_output.begin(), expected_output.end(), output.begin() + offset),
                  "native BF16 result differs from pinned vLLM oracle");
          ++launches;
        }
      }
    }
    for (std::size_t i = 0; i < 3; ++i) {
      std::vector<std::byte> actual(readonly[i].size());
      check(cuMemcpyDtoH(actual.data(), storage[i], actual.size()), "verify complete readonly");
      require(actual == readonly[i], "native readonly operand changed");
    }
    for (auto instance : instances) plugin.destroy(instance);
    activation.context_owner.reset();
    for (auto p : work) check(cuMemFree(p), "free workspace");
    for (auto p : out) check(cuMemFree(p), "free output");
    for (auto p : storage) check(cuMemFree(p), "free readonly");
    check(cuStreamDestroy(stream), "destroy drained stream");
    CUcontext popped{}; check(cuCtxPopCurrent(&popped), "pop context");
    require(popped == context, "context stack differs");
    finished = true; owner.reset();
    std::cout << "{\"projection\":\"" << argv[1] << "\",\"launches\":" << launches
              << ",\"tokens\":" << tokens << ",\"capacity\":" << capacity << ",\"workspace_bytes\":" << work_bytes
              << ",\"bit_exact\":true,\"complete_input_scale_bytes\":" << sf_bytes
              << ",\"readonly_unchanged\":true,\"guards_and_exact_allocations\":true,"
                 "\"model_numeric_gate_passed\":false}\n";
    std::cout.flush(); require(std::cout.good(), "cannot write native result");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    std::_Exit(1);
  }
}
