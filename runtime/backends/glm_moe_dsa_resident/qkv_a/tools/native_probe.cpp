// Isolated numerical/memory acceptance, NOT a ModelRuntime forward. stdin is
// raw BF16 norm_output, FP8 weight, then packed I32 weight scales in the measured
// physical layout. stdout is computed workspace + three output rows, emitted
// only after successful drain, readonly checks and complete owner retirement.
// A repetition failure instead emits first/current diagnostic pairs with nonzero
// exit. These bytes are never a successful acceptance result.
#include "mirage/backends/glm_moe_dsa_resident/qkv_a_plugin.hpp"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::ScalarType;
namespace {
constexpr std::size_t guard = 256;
void require(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}
void check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name = nullptr;
  cuGetErrorName(status, &name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void read(std::vector<std::byte>& bytes) {
  std::cin.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  require(std::cin.good(), "short QKV probe input");
}
void unchanged(const std::vector<std::byte>& bytes, std::size_t begin, std::size_t end) {
  require(std::all_of(bytes.begin() + begin, bytes.begin() + end,
                      [](auto value) { return value == std::byte{0xa5}; }),
          "QKV allocation guard or workspace gap was overwritten");
}
mirage::RuntimeTensorDescriptorV1 row(const char* name, std::int64_t width,
                                      std::int64_t tokens) {
  return {name, static_cast<std::size_t>(tokens * width) * 2, ScalarType::bf16, 2,
          {tokens,width,0,0}, {width,1,0,0}};
}
}  // namespace

int main(int argc, char** argv) {
  try {
    int tokens = 1;
    if (argc == 3 && std::string_view(argv[1]) == "--tokens" &&
        (std::string_view(argv[2]) == "1" || std::string_view(argv[2]) == "2")) {
      tokens = argv[2][0] - '0';
    } else {
      require(argc == 1, "usage: native_probe [--tokens 1|2]");
    }
    const std::size_t workspace_bytes = tokens == 1 ? 32768 : 65024;
    require(std::endian::native == std::endian::little, "little-endian probe only");
    std::array<std::vector<std::byte>,3> readonly{
        std::vector<std::byte>(static_cast<std::size_t>(tokens) * 12288),
        std::vector<std::byte>(16121856),
        std::vector<std::byte>(125952)};
    for (auto& bytes : readonly) read(bytes);
    require(std::cin.peek() == std::char_traits<char>::eof(), "trailing QKV probe bytes");
    const auto input = row("input", 6144, tokens);
    const std::array output_descriptors{row("q_c",2048,tokens), row("kv_c",512,tokens),
                                        row("k_pe",64,tokens)};
    const std::array<mirage::ResidentOperandDescriptorV1,2> weights{{
        {"weight",0,16121856,ScalarType::fp8_e4m3,2,{2624,6144,0,0},{6144,1,0,0}},
        {"scale",16121856,125952,ScalarType::int32,2,{2624,12,0,0},{1,2624,0,0}}}};
    const mirage::ResidentNodeDescriptorV1 descriptor{
        "layer.0.qkv_a", "glm_moe_dsa.fp8_qkv_a.v1", "sm_121", workspace_bytes, 256,
        &input,1,output_descriptors.data(),3,nullptr,0,weights.data(),2};
    const auto& plugin = backend::qkv_a_plugin();
    const char* reason = nullptr;
    require(plugin.validate(&descriptor,&reason), reason ? reason : "invalid QKV descriptor");
    check(cuInit(0), "cuInit");
    CUdevice device{}; CUcontext context{};
    check(cuDeviceGet(&device,0), "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context,device), "retain context");
    bool context_released = false;
    std::shared_ptr<const void> owner(context,[&](const void*) {
      context_released = cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
    });
    check(cuCtxPushCurrent(context), "push context");
    CUstream stream{};
    check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING), "create stream");
    std::array<CUdeviceptr,3> readonly_device{}, output_device{};
    for (std::size_t i = 0; i < readonly.size(); ++i) {
      check(cuMemAlloc(&readonly_device[i],readonly[i].size()), "allocate readonly operand");
      check(cuMemcpyHtoD(readonly_device[i],readonly[i].data(),readonly[i].size()), "upload operand");
      check(cuMemAlloc(&output_device[i],output_descriptors[i].bytes + 2*guard), "allocate output");
    }
    check(cuCtxSynchronize(), "complete readonly uploads before nonblocking launches");
    CUdeviceptr workspace_device{};
    check(cuMemAlloc(&workspace_device,workspace_bytes + 2*guard), "allocate workspace");
    backend::QkvAActivationInput activation{context,owner};
    const mirage::ResidentNodeDescriptorV1* selected[]{&descriptor};
    void* first = plugin.create(&activation,selected,1,&reason);
    require(first != nullptr, reason ? reason : "create first QKV instance");
    void* second = plugin.create(&activation,selected,1,&reason);
    require(second != nullptr, reason ? reason : "create second QKV instance");
    const void* inputs[]{reinterpret_cast<const void*>(readonly_device[0])};
    const void* operands[]{reinterpret_cast<const void*>(readonly_device[1]),
                           reinterpret_cast<const void*>(readonly_device[2])};
    void* outputs[]{reinterpret_cast<void*>(output_device[0]+guard),
                    reinterpret_cast<void*>(output_device[1]+guard),
                    reinterpret_cast<void*>(output_device[2]+guard)};
    std::vector<std::byte> workspace(workspace_bytes+2*guard), first_result, current;
    std::array<std::vector<std::byte>,3> guarded_outputs;
    for (std::size_t i = 0; i < guarded_outputs.size(); ++i)
      guarded_outputs[i].resize(output_descriptors[i].bytes + 2*guard);
    current.reserve(workspace_bytes + static_cast<std::size_t>(tokens) * 5248);
    for (std::uint64_t iteration = 0; iteration < 100; ++iteration) {
      check(cuMemsetD8Async(workspace_device,0xa5,workspace.size(),stream), "poison workspace");
      for (std::size_t i = 0; i < output_device.size(); ++i)
        check(cuMemsetD8Async(output_device[i],0xa5,guarded_outputs[i].size(),stream), "poison output");
      const mirage::ResidentLaunchV1 request{
          &descriptor,inputs,outputs,nullptr,operands,reinterpret_cast<void*>(workspace_device+guard),
          static_cast<std::uint32_t>(tokens),iteration%2,iteration,stream};
      require(plugin.launch(iteration%2 ? second : first,&request) == 0, "QKV enqueue failed");
      check(cuStreamSynchronize(stream), "complete QKV");
      check(cuMemcpyDtoH(workspace.data(),workspace_device,workspace.size()), "read workspace");
      unchanged(workspace,0,guard);
      unchanged(workspace,guard+workspace_bytes,workspace.size());
      // Keep physical TMA padding inside its authenticated 192-byte slice;
      // these are only the alignment gaps BETWEEN live workspace slices.
      if (tokens == 1) {
        unchanged(workspace,guard+6336,guard+6400);
        unchanged(workspace,guard+11648,guard+11776);
      } else {
        unchanged(workspace,guard+12480,guard+12544);
      }
      current.assign(workspace.begin()+guard,workspace.end()-guard);
      const std::size_t combined_offset = tokens == 1 ? 6400 : 12544;
      const std::size_t component_offsets[]{0,4096,5120};
      for (std::size_t i = 0; i < guarded_outputs.size(); ++i) {
        auto& bytes = guarded_outputs[i];
        check(cuMemcpyDtoH(bytes.data(),output_device[i],bytes.size()), "read output");
        unchanged(bytes,0,guard); unchanged(bytes,bytes.size()-guard,bytes.size());
        const auto row_bytes = output_descriptors[i].bytes / static_cast<std::size_t>(tokens);
        for (int token = 0; token < tokens; ++token) {
          require(std::equal(
                      bytes.begin()+guard+static_cast<std::size_t>(token)*row_bytes,
                      bytes.begin()+guard+static_cast<std::size_t>(token+1)*row_bytes,
                      workspace.begin()+guard+combined_offset+
                          static_cast<std::size_t>(token)*5248+component_offsets[i]),
                  "QKV split differs from pitched combined output");
        }
        current.insert(current.end(),bytes.begin()+guard,bytes.end()-guard);
      }
      if (iteration == 0) first_result = current;
      else if (current != first_result) {
        const auto mismatch = std::mismatch(current.begin(),current.end(),first_result.begin());
        const auto byte = static_cast<std::size_t>(mismatch.first-current.begin());
        std::cerr << "QKV mismatch iteration=" << iteration << " byte=" << byte
                  << " first=" << std::to_integer<unsigned>(first_result[byte])
                  << " actual=" << std::to_integer<unsigned>(current[byte]) << '\n';
        for (const auto* raw : {&first_result,&current})
          std::cout.write(reinterpret_cast<const char*>(raw->data()),
                          static_cast<std::streamsize>(raw->size()));
        std::cout.flush();
        throw std::runtime_error("interleaved QKV output or intermediate changed");
      }
    }
    std::array<std::byte,65536> chunk{};
    for (std::size_t i = 0; i < readonly.size(); ++i) {
      for (std::size_t offset = 0; offset < readonly[i].size(); offset += chunk.size()) {
        const auto bytes = std::min(chunk.size(),readonly[i].size()-offset);
        check(cuMemcpyDtoH(chunk.data(),readonly_device[i]+offset,bytes), "read readonly operand");
        require(std::equal(chunk.begin(),chunk.begin()+bytes,readonly[i].begin()+offset),
                "QKV readonly operand changed");
      }
    }
    plugin.destroy(first); plugin.destroy(second);
    activation.context_owner.reset();
    check(cuMemFree(workspace_device), "free workspace");
    for (auto pointer : output_device) check(cuMemFree(pointer), "free output");
    for (auto pointer : readonly_device) check(cuMemFree(pointer), "free readonly operand");
    check(cuStreamDestroy(stream), "destroy stream");
    CUcontext popped{};
    check(cuCtxPopCurrent(&popped), "pop context");
    require(popped == context, "QKV context stack changed");
    owner.reset(); require(context_released, "QKV context not released");
    std::cout.write(reinterpret_cast<const char*>(first_result.data()),
                    static_cast<std::streamsize>(first_result.size()));
    require(std::cout.good(), "cannot write QKV results");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    // Isolated acceptance process: never reuse buffers after uncertain CUDA
    // completion. A diagnostic pair still exits nonzero and cannot qualify.
    std::_Exit(1);
  }
}
