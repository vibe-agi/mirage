// Isolated o-projection Plugin acceptance, NOT a ModelRuntime/layer forward.
// stdin: actual BF16 value-BMM output 32768, finalized W 100663296 and SF786432.
// stdout29184: FP8 input16384, complete SF512, BF16 output12288. A repetition
// failure emits two29184-byte snapshots with nonzero exit, never acceptance.
// Two allocation modes (guarded/exact-sized), 50 launches each, two instances.
#include "mirage/backends/glm_moe_dsa_resident/attention_output_plugin.hpp"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#if defined(MIRAGE_ATTENTION_OUTPUT_TRACE)
#include <nvtx3/nvToolsExt.h>
#endif

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::ScalarType;
namespace {
constexpr std::size_t guard = 256, workspace_bytes = 16896;
void require(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
void check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name{}; cuGetErrorName(status,&name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void unchanged(const std::vector<std::byte>& bytes, std::size_t first, std::size_t last) {
  require(std::all_of(bytes.begin()+first,bytes.begin()+last,
                     [](auto value) { return value == std::byte{0xa5}; }),
          "o-projection writable allocation guard changed");
}
}  // namespace

int main() {
  try {
    constexpr std::size_t output_bytes=12288,weight_bytes=100663296,scale_bytes=786432;
    require(std::endian::native == std::endian::little,"little-endian probe only");
    std::array<std::vector<std::byte>,3> readonly{
        std::vector<std::byte>(32768),std::vector<std::byte>(weight_bytes),
        std::vector<std::byte>(scale_bytes)};
    for (auto& bytes : readonly) {
      std::cin.read(reinterpret_cast<char*>(bytes.data()),static_cast<std::streamsize>(bytes.size()));
      require(std::cin.good(),"short o-projection probe input");
    }
    require(std::cin.peek() == std::char_traits<char>::eof(),"trailing o-projection probe input");
    std::vector<std::byte> workspace(workspace_bytes+2*guard), output(output_bytes+2*guard);
    std::vector<std::byte> current(workspace_bytes+output_bytes), first_result(current.size());
    std::array<std::byte,65536> chunk{};
    const mirage::RuntimeTensorDescriptorV1 input_descriptor{
        "attention_value",32768,ScalarType::bf16,3,{1,64,256},{16384,256,1}};
    const mirage::RuntimeTensorDescriptorV1 output_descriptor{
        "attention_output",output_bytes,ScalarType::bf16,2,{1,6144},{6144,1}};
    const std::array<mirage::ResidentOperandDescriptorV1,2> weights{{
        {"weight",0,weight_bytes,ScalarType::fp8_e4m3,2,{6144,16384},{16384,1}},
        {"scale",weight_bytes,scale_bytes,ScalarType::int32,2,{6144,32},{1,6144}}}};
    const mirage::ResidentNodeDescriptorV1 descriptor{
        "layer.0.attention_output","glm_moe_dsa.fp8_attention_output.v1",
        "sm_121",workspace_bytes,256,
        &input_descriptor,1,&output_descriptor,1,nullptr,0,weights.data(),2};
    const auto& plugin = backend::attention_output_plugin();
    const char* reason{};
    require(plugin.validate(&descriptor,&reason),reason ? reason : "invalid o-projection descriptor");
    check(cuInit(0),"init");
    CUdevice device{}; CUcontext context{};
    check(cuDeviceGet(&device,0),"device");
    check(cuDevicePrimaryCtxRetain(&context,device),"retain primary context");
    bool released = false;
    std::shared_ptr<const void> owner(context,[&](const void*) noexcept {
      released = cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
      if (!released) std::terminate();
    });
    check(cuCtxPushCurrent(context),"push owned context");
    std::array<CUdeviceptr,3> readonly_device{};
    for (std::size_t i = 0; i < readonly.size(); ++i) {
      check(cuMemAlloc(&readonly_device[i],readonly[i].size()),"allocate exact readonly");
      check(cuMemcpyHtoD(readonly_device[i],readonly[i].data(),readonly[i].size()),"upload readonly");
    }
    check(cuCtxSynchronize(),"finish pageable uploads before nonblocking launches");
    CUstream stream{};
    check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"create stream");
    std::array<CUdeviceptr,2> workspaces{}, outputs{};
    for (std::size_t mode = 0; mode < 2; ++mode) {
      const auto padding = mode == 0 ? 2*guard : 0;
      check(cuMemAlloc(&workspaces[mode],workspace_bytes+padding),"allocate guarded/exact workspace");
      check(cuMemAlloc(&outputs[mode],output_bytes+padding),"allocate guarded/exact output");
    }
    backend::AttentionOutputActivationInput activation{context,owner};
    const mirage::ResidentNodeDescriptorV1* selected[]{&descriptor};
    void* instances[2]{};
#if defined(MIRAGE_ATTENTION_OUTPUT_TRACE)
    nvtxRangePushA("o_projection.activation");
#endif
    for (auto& instance : instances) {
      instance = plugin.create(&activation,selected,1,&reason);
      require(instance != nullptr,reason ? reason : "create o-projection instance");
    }
#if defined(MIRAGE_ATTENTION_OUTPUT_TRACE)
    nvtxRangePop();
#endif
    const void* inputs[]{reinterpret_cast<const void*>(readonly_device[0])};
    const void* operands[]{reinterpret_cast<const void*>(readonly_device[1]),
                           reinterpret_cast<const void*>(readonly_device[2])};
    const auto readonly_unchanged = [&](bool diagnostic) {
      bool all_unchanged = true;
      for (std::size_t i = 0; i < readonly.size(); ++i) {
        std::size_t changed_bytes = 0, first_changed = readonly[i].size();
        for (std::size_t offset = 0; offset < readonly[i].size(); offset += chunk.size()) {
          const auto bytes = std::min(chunk.size(),readonly[i].size()-offset);
          check(cuMemcpyDtoH(chunk.data(),readonly_device[i]+offset,bytes),"read complete readonly operand");
          for (std::size_t byte = 0; byte < bytes; ++byte) {
            if (chunk[byte] != readonly[i][offset+byte]) {
              ++changed_bytes;
              first_changed = std::min(first_changed,offset+byte);
            }
          }
        }
        all_unchanged = all_unchanged && changed_bytes == 0;
        if (diagnostic)
          std::cerr << "o-projection failure readonly=" << i << " checked_bytes=" << readonly[i].size()
                    << " changed_bytes=" << changed_bytes << " first_changed=" << first_changed << '\n';
      }
      return all_unchanged;
    };
    for (std::size_t mode = 0; mode < 2; ++mode) {
      const auto offset = mode == 0 ? guard : 0;
      const auto workspace_size = workspace_bytes+2*offset, output_size = output_bytes+2*offset;
      void* result_pointer[]{reinterpret_cast<void*>(outputs[mode]+offset)};
      for (std::uint64_t iteration = 0; iteration < 50; ++iteration) {
        check(cuMemsetD8Async(workspaces[mode],0xa5,workspace_size,stream),"poison workspace");
        check(cuMemsetD8Async(outputs[mode],0xa5,output_size,stream),"poison output");
        const mirage::ResidentLaunchV1 request{
            &descriptor,inputs,result_pointer,nullptr,operands,
            reinterpret_cast<void*>(workspaces[mode]+offset),1,iteration%2,0,stream};
#if defined(MIRAGE_ATTENTION_OUTPUT_TRACE)
        nvtxRangePushA("o_projection.online");
#endif
        const auto status = plugin.launch(instances[iteration%2],&request);
#if defined(MIRAGE_ATTENTION_OUTPUT_TRACE)
        nvtxRangePop();
#endif
        require(status == 0,"o-projection enqueue failed");
        check(cuStreamSynchronize(stream),"drain o-projection");
        check(cuMemcpyDtoH(workspace.data(),workspaces[mode],workspace_size),"read complete FP8/SF workspace");
        check(cuMemcpyDtoH(output.data(),outputs[mode],output_size),"read complete Q");
        unchanged(workspace,0,offset); unchanged(workspace,offset+workspace_bytes,workspace_size);
        unchanged(output,0,offset); unchanged(output,offset+output_bytes,output_size);
        for (std::size_t byte = 0; byte < 512; ++byte) {
          if (byte%16 >= 4)
            require(workspace[offset+16384+byte] == std::byte{0},"complete native SF padding must be zero");
        }
        std::copy_n(workspace.begin()+offset,workspace_bytes,current.begin());
        std::copy_n(output.begin()+offset,output_bytes,current.begin()+workspace_bytes);
        if (mode == 0 && iteration == 0) first_result = current;
        else if (current != first_result) {
          const auto mismatch = std::mismatch(current.begin(),current.end(),first_result.begin());
          const auto byte = static_cast<std::size_t>(mismatch.first-current.begin());
          std::cerr << "o-projection mismatch mode=" << mode << " iteration=" << iteration
                    << " byte=" << byte << " first=" << std::to_integer<unsigned>(first_result[byte])
                    << " actual=" << std::to_integer<unsigned>(current[byte]) << '\n';
          // Failure-only diagnostic pair; nonzero exit forbids a success receipt.
          for (const auto* raw : {&first_result,&current})
            std::cout.write(reinterpret_cast<const char*>(raw->data()),
                            static_cast<std::streamsize>(raw->size()));
          std::cout.flush();
          // The stream is already drained. These failure-only static rereads
          // add no launch/reset/allocation and cannot change the failed schedule.
          check(cuMemcpyDtoH(output.data(),outputs[mode]+offset,output_bytes),"reread failed Q");
          const bool q_stable = std::equal(output.begin(),output.begin()+output_bytes,
                                           current.begin()+workspace_bytes);
          std::cerr << "o-projection failure q_reread_stable=" << q_stable << '\n';
          const bool inputs_stable = readonly_unchanged(true);
          std::cerr << "o-projection failure all_readonly_unchanged=" << inputs_stable << '\n';
          throw std::runtime_error("o-projection output/intermediates differ across instances or allocation modes");
        }
      }
    }
    require(readonly_unchanged(false),"o-projection readonly operand changed");
    for (auto instance : instances) plugin.destroy(instance);
    activation.context_owner.reset();
    for (auto pointer : workspaces) check(cuMemFree(pointer),"free workspace");
    for (auto pointer : outputs) check(cuMemFree(pointer),"free output");
    for (auto pointer : readonly_device) check(cuMemFree(pointer),"free readonly operand");
    check(cuStreamDestroy(stream),"destroy stream");
    CUcontext popped{}; check(cuCtxPopCurrent(&popped),"pop owned context");
    require(popped == context,"o-projection context stack changed");
    owner.reset(); require(released,"o-projection primary context was not released");
    std::cout.write(reinterpret_cast<const char*>(first_result.data()),static_cast<std::streamsize>(first_result.size()));
    std::cout.flush(); require(std::cout.good(),"cannot write o-projection results");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    // Never recycle storage or publish success after uncertain GPU completion.
    std::_Exit(1);
  }
}
