// Isolated real Plugin acceptance, not ModelRuntime or an observed-layout replay.
// stdin: capacity full BF16 q/attention rows, actual Package UK, actual Package UV.
// stdout: capacity Q rows (65536 B each), then Value rows (32768 B each), after retirement.
// --tokens 1|2; --capacity 1|2 defaults to tokens. Inactive output rows stay 0xa5.
// Default C1 wire/eight launches are unchanged; each new shape needs qualification.
#include "mirage/backends/glm_moe_dsa_resident/latent_bmm_plugin.hpp"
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

#if defined(MIRAGE_LATENT_BMM_TRACE)
#include <nvtx3/nvToolsExt.h>
#endif

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::ScalarType;
namespace {
constexpr std::size_t guard = 256, workspace_bytes = 33554432;
void require(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
void check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name{}; cuGetErrorName(status,&name);
  std::cerr << operation << ": " << (name ? name : "CUDA failure") << '\n';
  throw std::runtime_error(operation);
}
void unchanged(const std::byte* begin, const std::byte* end,
               const char* reason = "BMM allocation guard changed") {
  require(std::all_of(begin,end,[](auto byte) { return byte == std::byte{0xa5}; }),reason);
}
void finite(const std::byte* data, std::size_t bytes) {
  for (std::size_t i=0; i<bytes; i+=2) {
    const auto bits=std::to_integer<unsigned>(data[i]) | (std::to_integer<unsigned>(data[i+1])<<8);
    require((bits&0x7f80U) != 0x7f80U,"BMM output is nonfinite");
  }
}
struct Node {
  mirage::RuntimeTensorDescriptorV1 input,output;
  mirage::ResidentOperandDescriptorV1 weight;
  mirage::ResidentNodeDescriptorV1 descriptor;
  Node(bool value, std::size_t capacity)
      : input{"input",capacity*(value ? 65536UL : 32768UL),ScalarType::bf16,3,
              {static_cast<std::int64_t>(capacity),64,value ? 512 : 256,0},
              {value ? 32768 : 16384,value ? 512 : 256,1,0}},
        output{"output",capacity*(value ? 32768UL : 65536UL),ScalarType::bf16,3,
               {static_cast<std::int64_t>(capacity),64,value ? 256 : 512,0},
               {value ? 16384 : 32768,value ? 256 : 512,1,0}},
        weight{"actual_package_view",0,value ? 16777216UL : 12582912UL,ScalarType::bf16,3,
               {64,value ? 512 : 192,value ? 256 : 512,0},{value ? 131072 : 98304,value ? 256 : 512,1,0}},
        descriptor{value ? "layer.0.value_latent" : "layer.0.q_latent",
                   value ? "glm_moe_dsa.value_latent_bmm.v1" : "glm_moe_dsa.q_latent_bmm.v1",
                   "sm_121",workspace_bytes,256,&input,1,&output,1,nullptr,0,&weight,1} {}
};
struct Slot { CUstream stream{}; CUdeviceptr workspace{}; std::array<CUdeviceptr,2> outputs{}; };
}  // namespace

int main(int argc, char** argv) {
  try {
    constexpr const char* usage = "usage: native_probe [--tokens 1|2] [--capacity 1|2]";
    std::size_t tokens = 0, capacity = 0;
    for (int argument=1; argument<argc; argument+=2) {
      require(argument+1 < argc,usage);
      const std::string_view option(argv[argument]), value(argv[argument+1]);
      require(value == "1" || value == "2",usage);
      if (option == "--tokens" && tokens == 0) tokens = value[0]-'0';
      else if (option == "--capacity" && capacity == 0) capacity = value[0]-'0';
      else throw std::runtime_error(usage);
    }
    if (tokens == 0) tokens = 1;
    if (capacity == 0) capacity = tokens;
    require(tokens <= capacity,"tokens must not exceed capacity");
    require(std::endian::native == std::endian::little,"little-endian probe only");
    std::array<std::vector<std::byte>,4> readonly{
        std::vector<std::byte>(capacity*32768),std::vector<std::byte>(capacity*65536),
        std::vector<std::byte>(12582912),std::vector<std::byte>(16777216)};
    for (auto& bytes : readonly) {
      std::cin.read(reinterpret_cast<char*>(bytes.data()),static_cast<std::streamsize>(bytes.size()));
      require(std::cin.good(),"short Plugin BMM input");
    }
    require(std::cin.peek() == std::char_traits<char>::eof(),"trailing Plugin BMM input");
    Node q(false,capacity),value(true,capacity);
    const Node* nodes[]{&q,&value};
    const mirage::ResidentNodeDescriptorV1* selected[]{&q.descriptor,&value.descriptor};
    const auto& plugin=backend::latent_bmm_plugin();
    const char* reason{};
    for (auto* node : selected) require(plugin.validate(node,&reason),reason ? reason : "descriptor");
    check(cuInit(0),"init");
    CUdevice device{}; CUcontext context{};
    check(cuDeviceGet(&device,0),"device");
    check(cuDevicePrimaryCtxRetain(&context,device),"retain context");
    bool context_released=false;
    std::shared_ptr<const void> owner(context,[&](const void*) {
      context_released=cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
    });
    check(cuCtxPushCurrent(context),"push context");
    backend::LatentBmmActivationInput activation{context,owner};
    std::array<void*,2> instances{};
    for (auto& instance : instances) {
#if defined(MIRAGE_LATENT_BMM_TRACE)
      nvtxRangePushA("latent_bmm.activation");
#endif
      instance=plugin.create(&activation,selected,2,&reason);
#if defined(MIRAGE_LATENT_BMM_TRACE)
      nvtxRangePop();
#endif
      require(instance != nullptr,reason ? reason : "BMM Plugin create failed");
    }
    std::array<CUdeviceptr,4> inputs{};
    for (std::size_t i=0; i<inputs.size(); ++i) {
      check(cuMemAlloc(&inputs[i],readonly[i].size()),"allocate exact readonly");
      check(cuMemcpyHtoD(inputs[i],readonly[i].data(),readonly[i].size()),"upload readonly");
    }
    check(cuCtxSynchronize(),"complete readonly uploads before nonblocking launches");
    std::array<Slot,2> slots{};
    for (auto& slot : slots) {
      check(cuStreamCreate(&slot.stream,CU_STREAM_NON_BLOCKING),"create stream");
      check(cuMemAlloc(&slot.workspace,workspace_bytes+2*guard),"allocate guarded workspace");
      for (std::size_t i=0; i<2; ++i)
        check(cuMemAlloc(&slot.outputs[i],nodes[i]->output.bytes+2*guard),"allocate guarded output");
    }
    std::vector<std::byte> result(q.output.bytes+value.output.bytes),
        current(q.output.bytes+2*guard),after(16777216);
    std::array<std::byte,2*guard> workspace_guards{};
    for (std::uint64_t round=0; round<2; ++round) {
      for (std::size_t s=0; s<slots.size(); ++s) {
        auto& slot=slots[s];
        check(cuMemsetD8Async(slot.workspace,0xa5,workspace_bytes+2*guard,slot.stream),"poison workspace");
        for (std::size_t n=0; n<2; ++n) {
          check(cuMemsetD8Async(slot.outputs[n],0xa5,nodes[n]->output.bytes+2*guard,slot.stream),"poison output");
          const void* input[]{reinterpret_cast<const void*>(inputs[n])};
          const void* operand[]{reinterpret_cast<const void*>(inputs[n+2])};
          void* output[]{reinterpret_cast<void*>(slot.outputs[n]+guard)};
          const mirage::ResidentLaunchV1 launch{
              selected[n],input,output,nullptr,operand,reinterpret_cast<void*>(slot.workspace+guard),
              tokens,s,round,slot.stream};
#if defined(MIRAGE_LATENT_BMM_TRACE)
          nvtxRangePushA("latent_bmm.online");
#endif
          const auto status=plugin.launch(instances[(s+round)%2],&launch);
#if defined(MIRAGE_LATENT_BMM_TRACE)
          nvtxRangePop();
#endif
          require(status == 0,"BMM Plugin enqueue failed");
        }
      }
      for (std::size_t s=0; s<slots.size(); ++s) {
        auto& slot=slots[s];
        check(cuStreamSynchronize(slot.stream),"drain borrowed stream");
        check(cuMemcpyDtoH(workspace_guards.data(),slot.workspace,guard),"workspace prefix");
        check(cuMemcpyDtoH(workspace_guards.data()+guard,slot.workspace+guard+workspace_bytes,guard),"workspace suffix");
        unchanged(workspace_guards.data(),workspace_guards.data()+workspace_guards.size());
        std::size_t offset=0;
        for (std::size_t n=0; n<2; ++n) {
          const auto bytes=nodes[n]->output.bytes;
          check(cuMemcpyDtoH(current.data(),slot.outputs[n],bytes+2*guard),"read guarded output");
          unchanged(current.data(),current.data()+guard);
          unchanged(current.data()+guard+bytes,current.data()+2*guard+bytes);
          const auto active_bytes = bytes/capacity*tokens;
          finite(current.data()+guard,active_bytes);
          unchanged(current.data()+guard+active_bytes,current.data()+guard+bytes,
                    "BMM inactive output rows changed");
          if (round == 0 && s == 0) std::copy_n(current.data()+guard,bytes,result.data()+offset);
          else require(std::equal(current.data()+guard,current.data()+guard+bytes,result.data()+offset),
                       "BMM results changed across instances/streams/repetitions");
          offset+=bytes;
        }
      }
    }
    for (std::size_t i=0; i<inputs.size(); ++i) {
      check(cuMemcpyDtoH(after.data(),inputs[i],readonly[i].size()),"read complete readonly");
      require(std::equal(readonly[i].begin(),readonly[i].end(),after.begin()),"readonly storage changed");
    }
    CUcontext popped{};
    check(cuCtxPopCurrent(&popped),"pop before destruction"); require(popped == context,"context stack changed");
    for (auto* instance : instances) plugin.destroy(instance);
    CUcontext current_context{};
    check(cuCtxGetCurrent(&current_context),"check destructor context restoration");
    require(current_context == nullptr,"Plugin destructor left its context current");
    check(cuCtxPushCurrent(context),"push to retire harness storage");
    for (const auto& slot : slots) {
      check(cuMemFree(slot.workspace),"free workspace");
      for (auto pointer : slot.outputs) check(cuMemFree(pointer),"free output");
      check(cuStreamDestroy(slot.stream),"destroy stream");
    }
    for (auto pointer : inputs) check(cuMemFree(pointer),"free readonly");
    check(cuCtxPopCurrent(&popped),"final pop"); require(popped == context,"final context stack changed");
    activation.context_owner.reset(); owner.reset();
    require(context_released,"context owner not retired");
    std::cout.write(reinterpret_cast<const char*>(result.data()),static_cast<std::streamsize>(result.size()));
    std::cout.flush(); require(std::cout.good(),"cannot write Plugin BMM results");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    std::_Exit(1);  // isolated process; never reuse storage after uncertain completion
  }
}
