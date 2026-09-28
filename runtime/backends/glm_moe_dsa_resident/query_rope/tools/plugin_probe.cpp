// Actual ResidentKernelPluginV1 lifecycle, not ModelRuntime/full-layer acceptance.
// Default wire matches native_probe.cpp (123208 B in, 311808 B out).
// --capacity 2 --tokens 1|2 --rope-rows 128|2112 is the bounded M2 gate.
// The last 64 bytes of each merged index-weight row become a Plan input; this is
// CPU fixture extraction, not online repack. No expected output is uploaded.
// stdout: instance0/instance1 guarded, then instance0/instance1 exact, each
// capacity * (query BF16 73728 + index FP8 4096 + adjusted F32 128).
// Each case runs twice. Publish bytes only after checks and complete retirement.
#include "mirage/backends/glm_moe_dsa_resident/query_rope_plugin.hpp"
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
#include <span>
#include <stdexcept>
#include <vector>

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::ScalarType;
namespace {
constexpr std::size_t guard=256;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name{}; cuGetErrorName(status,&name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void unchanged(std::span<const std::byte> raw, std::size_t begin, std::size_t end) {
  require(begin <= end && end <= raw.size(),"invalid guard range");
  require(std::all_of(raw.begin()+begin,raw.begin()+end,
                     [](auto byte) { return byte == std::byte{0xa5}; }),
          "Query/RoPE output guard changed");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::size_t capacity=1, tokens=1, rope_rows=128;
    require(argc % 2 == 1,"expected option/value pairs");
    for (int i=1; i<argc; i+=2) {
      const auto small = std::strcmp(argv[i+1],"1") == 0 ? 1u :
                         std::strcmp(argv[i+1],"2") == 0 ? 2u : 0u;
      if (std::strcmp(argv[i],"--capacity") == 0) {
        require(small != 0,"capacity must be 1 or 2"); capacity=small;
      } else if (std::strcmp(argv[i],"--tokens") == 0) {
        require(small != 0,"tokens must be 1 or 2"); tokens=small;
      } else if (std::strcmp(argv[i],"--rope-rows") == 0) {
        require(std::strcmp(argv[i+1],"128") == 0 || std::strcmp(argv[i+1],"2112") == 0,
                "RoPE rows must be 128 or 2112");
        rope_rows=std::strcmp(argv[i+1],"128") == 0 ? 128 : 2112;
      } else throw std::runtime_error("unknown Query/RoPE probe option");
    }
    require(tokens <= capacity,"tokens exceed capacity");
    const std::array<std::size_t,6> input_bytes{
        rope_rows*128,capacity*32768,capacity*65536,capacity*8192,capacity*320,capacity*8};
    const std::array<std::size_t,3> output_bytes{capacity*73728,capacity*4096,capacity*128};
    const auto result_bytes=capacity*77952;
    require(std::endian::native == std::endian::little,"little-endian probe only");
    std::array<std::vector<std::byte>,6> raw;
    for (std::size_t i=0; i<raw.size(); ++i) {
      raw[i].resize(input_bytes[i]);
      std::cin.read(reinterpret_cast<char*>(raw[i].data()),static_cast<std::streamsize>(raw[i].size()));
      require(std::cin.good(),"short Query/RoPE Plugin input");
    }
    require(std::cin.peek() == std::char_traits<char>::eof() && !std::cin.bad(),
            "trailing or unreadable Query/RoPE Plugin input");
    std::int64_t position{};
    std::memcpy(&position,raw[5].data(),sizeof(position));
    require(position >= 0 && static_cast<std::size_t>(position) <= rope_rows-tokens,
            "active positions exceed bounded RoPE");
    for (std::size_t i=0; i<tokens; ++i) {
      std::int64_t actual{};
      std::memcpy(&actual,raw[5].data()+8*i,8);
      require(actual == position+static_cast<std::int64_t>(i),"active positions must be consecutive");
    }
    std::vector<std::byte> weights(capacity*64);
    for (std::size_t i=0; i<capacity; ++i)
      std::copy_n(raw[4].begin()+320*i+256,64,weights.begin()+64*i);
    const std::array<std::span<const std::byte>,6> readonly{
        raw[0],raw[1],raw[2],raw[3],weights,raw[5]};
    std::array<std::vector<std::byte>,3> snapshot;
    for (std::size_t i=0; i<snapshot.size(); ++i) snapshot[i].resize(output_bytes[i]+2*guard);
    std::vector<std::byte> current(result_bytes), results(4*result_bytes);
    std::vector<std::byte> readback(*std::max_element(input_bytes.begin(),input_bytes.end()));
    std::array<mirage::RuntimeTensorDescriptorV1,5> inputs{{
        {"activation.layer.0.q",32768,ScalarType::bf16,3,{1,64,256},{16384,256,1}},
        {"activation.layer.0.q_latent",65536,ScalarType::bf16,3,{1,64,512},{32768,512,1}},
        {"input.positions",8,ScalarType::int64,1,{1},{1}},
        {"activation.layer.0.raw_index_query",8192,ScalarType::bf16,3,{1,32,128},{4096,128,1}},
        {"activation.layer.0.index_weights",64,ScalarType::bf16,2,{1,32},{32,1}}}};
    std::array<mirage::RuntimeTensorDescriptorV1,3> outputs{{
        {"activation.layer.0.mla_query",73728,ScalarType::bf16,3,{1,64,576},{36864,576,1}},
        {"activation.layer.0.index_query_fp8",4096,ScalarType::fp8_e4m3,3,{1,32,128},{4096,128,1}},
        {"activation.layer.0.index_query_weight",128,ScalarType::fp32,2,{1,32},{32,1}}}};
    for (auto& value : inputs) { value.bytes*=capacity; value.shape[0]*=capacity; }
    for (auto& value : outputs) { value.bytes*=capacity; value.shape[0]*=capacity; }
    const mirage::ResidentOperandDescriptorV1 rope{
        "resident.rope.cos_sin_cache",1903165440,rope_rows*128,ScalarType::bf16,2,
        {static_cast<std::int64_t>(rope_rows),64},{64,1}};
    const mirage::ResidentNodeDescriptorV1 descriptor{
        "layer.0.query_rope_quant","glm_moe_dsa.fused_query_rope_quant.v1","sm_121",0,256,
        inputs.data(),inputs.size(),outputs.data(),outputs.size(),nullptr,0,&rope,1};
    const auto& plugin=backend::query_rope_plugin();
    const char* reason{};
    require(plugin.validate(&descriptor,&reason),reason ? reason : "invalid Query/RoPE descriptor");
    check(cuInit(0),"init");
    CUdevice device{}; CUcontext context{};
    check(cuDeviceGet(&device,0),"device");
    check(cuDevicePrimaryCtxRetain(&context,device),"retain primary context");
    bool released=false;
    std::shared_ptr<const void> owner(context,[&](const void*) noexcept {
      released=cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
      if (!released) std::terminate();
    });
    check(cuCtxPushCurrent(context),"push owned context");
    std::array<CUdeviceptr,6> input_device{};
    for (std::size_t i=0; i<readonly.size(); ++i) {
      check(cuMemAlloc(&input_device[i],readonly[i].size()),"allocate exact readonly");
      check(cuMemcpyHtoD(input_device[i],readonly[i].data(),readonly[i].size()),"upload readonly");
    }
    check(cuCtxSynchronize(),"finish pageable uploads before nonblocking launches");
    CUstream streams[2]{};
    for (auto& stream : streams)
      check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"create nonblocking stream");
    std::array<std::array<CUdeviceptr,3>,4> allocations{};
    for (std::size_t mode=0; mode<allocations.size(); ++mode)
      for (std::size_t i=0; i<output_bytes.size(); ++i)
        check(cuMemAlloc(&allocations[mode][i],output_bytes[i]+(mode<2 ? 2*guard : 0)),
              "allocate guarded/exact output");
    backend::QueryRopeActivationInput activation{context,owner};
    const mirage::ResidentNodeDescriptorV1* selected[]{&descriptor};
    void* instances[2]{};
    for (auto& instance : instances) {
      instance=plugin.create(&activation,selected,1,&reason);
      require(instance != nullptr,reason ? reason : "create Query/RoPE instance");
    }
    const void* input_pointers[]{reinterpret_cast<const void*>(input_device[1]),
        reinterpret_cast<const void*>(input_device[2]),reinterpret_cast<const void*>(input_device[5]),
        reinterpret_cast<const void*>(input_device[3]),reinterpret_cast<const void*>(input_device[4])};
    const void* operands[]{reinterpret_cast<const void*>(input_device[0])};
    // No allocation/loading within these loops. Plugin owns the prefix copy
    // and frozen CUDA launch; the harness does not enqueue either operation.
    for (std::size_t mode=0; mode<allocations.size(); ++mode) {
      const auto stream=streams[mode%2];
      const auto offset=mode<2 ? guard : 0;
      void* output_pointers[]{reinterpret_cast<void*>(allocations[mode][0]+offset),
          reinterpret_cast<void*>(allocations[mode][1]+offset),
          reinterpret_cast<void*>(allocations[mode][2]+offset)};
      const mirage::ResidentLaunchV1 request{
          &descriptor,input_pointers,output_pointers,nullptr,operands,nullptr,tokens,mode%2,
          static_cast<std::size_t>(position),stream};
      for (int repetition=0; repetition<2; ++repetition) {
        for (std::size_t i=0; i<output_bytes.size(); ++i)
          check(cuMemsetD8Async(allocations[mode][i],0xa5,output_bytes[i]+2*offset,stream),"poison output");
        require(plugin.launch(instances[mode%2],&request) == 0,"Query/RoPE Plugin enqueue failed");
        check(cuStreamSynchronize(stream),"drain Query/RoPE Plugin");
        std::size_t destination=0;
        for (std::size_t i=0; i<output_bytes.size(); ++i) {
          const auto bytes=output_bytes[i]+2*offset;
          check(cuMemcpyDtoH(snapshot[i].data(),allocations[mode][i],bytes),"read complete output");
          unchanged(snapshot[i],0,offset);
          unchanged(snapshot[i],offset+output_bytes[i],bytes);
          unchanged(snapshot[i],offset+output_bytes[i]/capacity*tokens,offset+output_bytes[i]);
          std::copy_n(snapshot[i].begin()+offset,output_bytes[i],current.begin()+destination);
          destination+=output_bytes[i];
        }
        for (std::size_t i=0; i<readonly.size(); ++i) {
          check(cuMemcpyDtoH(readback.data(),input_device[i],readonly[i].size()),"read complete readonly");
          require(std::equal(readonly[i].begin(),readonly[i].end(),readback.begin()),
                  "Query/RoPE readonly operand changed");
        }
        auto first=results.begin()+mode*result_bytes;
        if (repetition == 0) std::copy(current.begin(),current.end(),first);
        else require(std::equal(current.begin(),current.end(),first),"Query/RoPE repeated output differs");
        require(std::equal(current.begin(),current.end(),results.begin()),
                "Query/RoPE instance/guarded/exact output differs");
      }
    }
    for (auto instance : instances) plugin.destroy(instance);
    activation.context_owner.reset();
    for (const auto& mode : allocations)
      for (auto pointer : mode) check(cuMemFree(pointer),"free output");
    for (auto pointer : input_device) check(cuMemFree(pointer),"free readonly");
    for (auto stream : streams) check(cuStreamDestroy(stream),"destroy stream");
    CUcontext popped{}; check(cuCtxPopCurrent(&popped),"pop owned context");
    require(popped == context,"Query/RoPE context stack changed");
    owner.reset(); require(released,"Query/RoPE primary context was not released");
    std::cout.write(reinterpret_cast<const char*>(results.data()),static_cast<std::streamsize>(results.size()));
    std::cout.flush(); require(std::cout.good(),"cannot write Query/RoPE Plugin results");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    std::_Exit(1);  // Never recycle uncertain GPU storage or publish success.
  }
}
