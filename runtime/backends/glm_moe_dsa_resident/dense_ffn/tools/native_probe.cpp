// Fixed native Plugin probe, not ModelRuntime/full-layer execution.
// stdin: BF16 input12288 + four complete Package W/SF (228274176 total).
// stdout: complete workspace92928 + BF16 output12288. Expected bytes never enter.
#include "mirage/backends/glm_moe_dsa_resident/dense_ffn_plugin.hpp"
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
#include <vector>

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::ScalarType;
namespace {
constexpr std::size_t workspace_bytes=92928, output_bytes=12288, guard=256;
void require(bool value,const char* why) { if(!value)throw std::runtime_error(why); }
void check(CUresult result,const char* why) {
  if(result==CUDA_SUCCESS)return;
  const char* name{};cuGetErrorName(result,&name);
  std::cerr<<why<<": "<<(name?name:"CUDA failure")<<'\n';throw std::runtime_error(why);
}
void untouched(const std::vector<std::byte>& value,std::size_t first,std::size_t last) {
  require(std::all_of(value.begin()+first,value.begin()+last,[](auto x){return x==std::byte{0xa5};}),
          "dense workspace/output padding changed");
}
}
int main() {
  try {
    require(std::endian::native==std::endian::little,"little-endian probe only");
    std::array<std::vector<std::byte>,5> inputs{
      std::vector<std::byte>(12288),std::vector<std::byte>(150994944),std::vector<std::byte>(1179648),
      std::vector<std::byte>(75497472),std::vector<std::byte>(589824)};
    for(auto& value:inputs) {
      std::cin.read(reinterpret_cast<char*>(value.data()),value.size());
      require(std::cin.good(),"short dense probe input");
    }
    require(std::cin.peek()==std::char_traits<char>::eof(),"trailing dense probe input");
    const mirage::RuntimeTensorDescriptorV1 input{"opaque.input",12288,ScalarType::bf16,2,{1,6144},{6144,1}};
    const mirage::RuntimeTensorDescriptorV1 output{"opaque.output",12288,ScalarType::bf16,2,{1,6144},{6144,1}};
    const mirage::ResidentOperandDescriptorV1 operands[]{
      {"W1",0,150994944,ScalarType::fp8_e4m3,2,{24576,6144},{6144,1}},
      {"SF1",150994944,1179648,ScalarType::int32,2,{24576,12},{1,24576}},
      {"W2",152174592,75497472,ScalarType::fp8_e4m3,2,{6144,12288},{12288,1}},
      {"SF2",227672064,589824,ScalarType::int32,2,{6144,24},{1,6144}}};
    const mirage::ResidentNodeDescriptorV1 descriptor{
      "opaque.dense","glm_moe_dsa.fp8_dense_swiglu.v1","sm_121",workspace_bytes,256,
      &input,1,&output,1,nullptr,0,operands,4};
    const auto& plugin=backend::dense_ffn_plugin();
    const char* reason{};require(plugin.validate(&descriptor,&reason),reason?reason:"descriptor");
    check(cuInit(0),"init");CUdevice device{};CUcontext context{};
    check(cuDeviceGet(&device,0),"device");check(cuDevicePrimaryCtxRetain(&context,device),"retain");
    bool released=false;
    std::shared_ptr<const void> owner(context,[&](const void*) noexcept {
      released=cuDevicePrimaryCtxRelease(device)==CUDA_SUCCESS;
      if(!released)std::terminate();
    });
    check(cuCtxPushCurrent(context),"push");
    std::array<CUdeviceptr,5> readonly{};
    for(std::size_t i=0;i<inputs.size();++i) {
      check(cuMemAlloc(&readonly[i],inputs[i].size()),"exact input allocation");
      check(cuMemcpyHtoD(readonly[i],inputs[i].data(),inputs[i].size()),"upload input");
    }
    check(cuCtxSynchronize(),"finish pageable uploads before nonblocking stream");
    CUstream stream{};check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"stream");
    backend::DenseFfnActivationInput activation{context,owner};
    const mirage::ResidentNodeDescriptorV1* nodes[]{&descriptor};
    void* instances[2]{};
    for(auto& instance:instances) {
      instance=plugin.create(&activation,nodes,1,&reason);
      require(instance!=nullptr,reason?reason:"create");
    }
    std::vector<std::byte> scratch(workspace_bytes+2*guard),result(output_bytes+2*guard);
    std::vector<std::byte> first,current(workspace_bytes+output_bytes);
    const void* launch_inputs[]{reinterpret_cast<void*>(readonly[0])};
    const void* launch_operands[]{reinterpret_cast<void*>(readonly[1]),reinterpret_cast<void*>(readonly[2]),
                                reinterpret_cast<void*>(readonly[3]),reinterpret_cast<void*>(readonly[4])};
    for(std::size_t padding:{guard,std::size_t{0}}) {
      CUdeviceptr workspace{},destination{};
      check(cuMemAlloc(&workspace,workspace_bytes+2*padding),"workspace allocate");
      check(cuMemAlloc(&destination,output_bytes+2*padding),"output allocate");
      void* launch_outputs[]{reinterpret_cast<void*>(destination+padding)};
      for(unsigned iteration=0;iteration<50;++iteration) {
        check(cuMemsetD8Async(workspace,0xa5,workspace_bytes+2*padding,stream),"poison workspace");
        check(cuMemsetD8Async(destination,0xa5,output_bytes+2*padding,stream),"poison output");
        const mirage::ResidentLaunchV1 request{&descriptor,launch_inputs,launch_outputs,nullptr,
          launch_operands,reinterpret_cast<void*>(workspace+padding),1,iteration%2,0,stream};
        require(plugin.launch(instances[iteration%2],&request)==0,"dense submission failed");
        check(cuStreamSynchronize(stream),"drain dense chain");
        check(cuMemcpyDtoH(scratch.data(),workspace,workspace_bytes+2*padding),"read workspace");
        check(cuMemcpyDtoH(result.data(),destination,output_bytes+2*padding),"read output");
        untouched(scratch,0,padding);untouched(scratch,padding+workspace_bytes,workspace_bytes+2*padding);
        untouched(result,0,padding);untouched(result,padding+output_bytes,output_bytes+2*padding);
        untouched(scratch,padding+6336,padding+6400);untouched(scratch,padding+92800,padding+92928);
        std::copy_n(scratch.begin()+padding,workspace_bytes,current.begin());
        std::copy_n(result.begin()+padding,output_bytes,current.begin()+workspace_bytes);
        if(first.empty())first=current;
        else if(first!=current) {
          for(const auto* value:{&first,&current})
            std::cout.write(reinterpret_cast<const char*>(value->data()),value->size());
          std::cout.flush();throw std::runtime_error("dense repeated output or intermediate mismatch");
        }
      }
      check(cuMemFree(destination),"free output");check(cuMemFree(workspace),"free workspace");
    }
    std::array<std::byte,65536> chunk{};
    for(std::size_t i=0;i<inputs.size();++i) {
      for(std::size_t offset=0;offset<inputs[i].size();offset+=chunk.size()) {
        const auto bytes=std::min(chunk.size(),inputs[i].size()-offset);
        check(cuMemcpyDtoH(chunk.data(),readonly[i]+offset,bytes),"read entire readonly input");
        require(std::equal(chunk.begin(),chunk.begin()+bytes,inputs[i].begin()+offset),"dense readonly changed");
      }
    }
    for(auto instance:instances)plugin.destroy(instance);
    activation.context_owner.reset();
    for(auto pointer:readonly)check(cuMemFree(pointer),"free readonly");
    check(cuStreamDestroy(stream),"destroy stream");
    CUcontext popped{};check(cuCtxPopCurrent(&popped),"pop");require(popped==context,"context changed");
    owner.reset();require(released,"owner release");
    std::cout.write(reinterpret_cast<const char*>(first.data()),first.size());
    std::cout.flush();require(std::cout.good(),"write result");
    return 0;
  } catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n'<<std::flush;std::_Exit(1);
  }
}
