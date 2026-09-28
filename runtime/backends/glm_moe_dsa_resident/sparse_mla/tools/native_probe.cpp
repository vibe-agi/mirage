// Isolated real v1 Plugin, not a complete layer or ModelRuntime forward.
// Default retains the M1 wire. Optional positional args: capacity tokens position.
// stdin: full-capacity Q, native cache, selected IDs. stdout: defined active
// mid-output splits, full-capacity mid-LSE/output/out-LSE/lengths (inactive a5).
// No expected output is uploaded; guard/exact modes and two instances must agree.
#include "mirage/backends/glm_moe_dsa_resident/sparse_mla_plugin.hpp"
#include <cuda.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
constexpr std::size_t guard=256;
void require(bool ok,const char* label){if(!ok)throw std::runtime_error(label);}
void check(CUresult status,const char* label){
  if(status==CUDA_SUCCESS)return;
  const char* name{};cuGetErrorName(status,&name);
  std::cerr<<label<<": "<<(name?name:"CUDA error")<<'\n';throw std::runtime_error(label);
}
void poison_ok(const std::vector<std::byte>& bytes,std::size_t begin,std::size_t end){
  require(std::all_of(bytes.begin()+begin,bytes.begin()+end,[](auto x){return x==std::byte{0xa5};}),"guard changed");
}
}
int main(int argc,char** argv){
  try{
    std::size_t capacity=1,tokens=1,position=0;
    if(argc!=1){
      require(argc==4,"usage: probe [capacity tokens position]");
      std::size_t* values[]{&capacity,&tokens,&position};
      for(int i=0;i<3;++i){
        const std::string_view text(argv[i+1]);
        const auto parsed=std::from_chars(text.data(),text.data()+text.size(),*values[i]);
        require(parsed.ec==std::errc{} && parsed.ptr==text.data()+text.size(),"invalid unsigned argument");
      }
    }
    require((capacity==1 || capacity==2) && tokens>=1 && tokens<=capacity,"bounded C1/C2 tokens");
    const std::size_t pages=capacity==1?2:33,positions=pages*64;
    require(position<=positions-tokens,"bounded position");
    const std::size_t mid_bytes=capacity*2097152,lse_bytes=capacity*8192;
    const std::size_t out_lse_offset=mid_bytes+lse_bytes,length_offset=out_lse_offset+capacity*256;
    const std::size_t workspace_bytes=length_offset+256,output_bytes=capacity*65536;
    const std::size_t chunks=tokens==1?3:6;
    std::array<std::size_t,2> active_splits{};
    std::size_t defined_mid_bytes=0;
    for(std::size_t row=0;row<tokens;++row){
      const auto valid=std::min(position+row+1,std::size_t{2048});
      active_splits[row]=((valid+63)/64+chunks-1)/chunks;
      defined_mid_bytes+=64*active_splits[row]*1024;
    }
    std::array<std::vector<std::byte>,3> inputs{
      std::vector<std::byte>(capacity*73728),std::vector<std::byte>(pages*41984),std::vector<std::byte>(capacity*8192)};
    for(auto& value:inputs){
      std::cin.read(reinterpret_cast<char*>(value.data()),value.size());
      require(std::cin.good(),"short input");
    }
    require(std::cin.peek()==std::char_traits<char>::eof(),"trailing input");
    check(cuInit(0),"init");CUdevice device{};CUcontext context{};
    check(cuDeviceGet(&device,0),"device");
    check(cuDevicePrimaryCtxRetain(&context,device),"retain");
    bool released=false;
    std::shared_ptr<const void> owner(context,[&](const void*) noexcept {
      released=cuDevicePrimaryCtxRelease(device)==CUDA_SUCCESS;
      if(!released)std::terminate();
    });
    check(cuCtxPushCurrent(context),"push");
    using namespace mirage;
    const RuntimeTensorDescriptorV1 input_descriptors[]{
      {"query",capacity*73728,ScalarType::bf16,3,{static_cast<std::int64_t>(capacity),64,576},{36864,576,1}},
      {"cache",pages*41984,ScalarType::uint8,3,{static_cast<std::int64_t>(pages),64,656},{41984,656,1}},
      {"positions",capacity*8192,ScalarType::int32,2,{static_cast<std::int64_t>(capacity),2048},{2048,1}}};
    const RuntimeTensorDescriptorV1 output_descriptor{
      "attention",output_bytes,ScalarType::bf16,3,{static_cast<std::int64_t>(capacity),64,512},{32768,512,1}};
    const ResidentNodeDescriptorV1 descriptor{"layer.0.sparse_attention",
      "glm_moe_dsa.sparse_mla_attention.v1","sm_121",workspace_bytes,256,
      input_descriptors,3,&output_descriptor,1,nullptr,0,nullptr,0};
    const ResidentNodeDescriptorV1* selected[]{&descriptor};
    auto activation=backends::glm_moe_dsa_resident::SparseMlaActivationInput{context,owner};
    const auto& plugin=backends::glm_moe_dsa_resident::sparse_mla_plugin();
    void* instances[2]{};
    for(auto& instance:instances){
      const char* reason{};instance=plugin.create(&activation,selected,1,&reason);
      require(instance!=nullptr,reason?reason:"create Plugin");
    }
    std::array<CUdeviceptr,3> readonly{};
    for(std::size_t i=0;i<inputs.size();++i){
      check(cuMemAlloc(&readonly[i],inputs[i].size()),"input allocate");
      check(cuMemcpyHtoD(readonly[i],inputs[i].data(),inputs[i].size()),"input upload");
    }
    check(cuCtxSynchronize(),"complete pageable uploads");
    CUstream streams[2]{};
    for(auto& stream:streams)check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"stream");
    std::vector<std::byte> first,current(defined_mid_bytes+lse_bytes+output_bytes+capacity*260),scratch(workspace_bytes+2*guard);
    std::vector<std::byte> output(output_bytes+2*guard);
    for(std::size_t padding:{guard,std::size_t{0}}){
      CUdeviceptr workspace{},result{};
      check(cuMemAlloc(&workspace,workspace_bytes+2*padding),"workspace allocate");
      check(cuMemAlloc(&result,output_bytes+2*padding),"output allocate");
      const void* arguments[]{reinterpret_cast<void*>(readonly[0]),reinterpret_cast<void*>(readonly[1]),
                              reinterpret_cast<void*>(readonly[2])};
      void* results[]{reinterpret_cast<void*>(result+padding)};
      for(std::size_t iteration=0;iteration<100;++iteration){
        const auto stream=streams[iteration%2];
        check(cuMemsetD8Async(workspace,0xa5,workspace_bytes+2*padding,stream),"poison scratch");
        check(cuMemsetD8Async(result,0xa5,output_bytes+2*padding,stream),"poison output");
        const ResidentLaunchV1 request{&descriptor,arguments,results,nullptr,nullptr,
          reinterpret_cast<void*>(workspace+padding),static_cast<std::uint32_t>(tokens),iteration%2,position,stream};
        require(plugin.launch(instances[iteration%2],&request)==0,"Plugin enqueue");
        check(cuStreamSynchronize(stream),"drain");
        check(cuMemcpyDtoH(scratch.data(),workspace,workspace_bytes+2*padding),"read scratch");
        check(cuMemcpyDtoH(output.data(),result,output_bytes+2*padding),"read output");
        poison_ok(scratch,0,padding);poison_ok(scratch,padding+workspace_bytes,workspace_bytes+2*padding);
        poison_ok(scratch,padding+length_offset+tokens*4,padding+workspace_bytes);
        poison_ok(output,0,padding);poison_ok(output,padding+tokens*65536,output_bytes+2*padding);
        poison_ok(scratch,padding+tokens*2097152,padding+mid_bytes);
        poison_ok(scratch,padding+mid_bytes+tokens*8192,padding+out_lse_offset);
        poison_ok(scratch,padding+out_lse_offset+tokens*256,padding+length_offset);
        std::size_t copied=0;
        for(std::size_t row=0;row<tokens;++row){
          for(std::size_t head=0;head<64;++head){
            const auto start=padding+row*2097152+head*32768;
            const auto defined=active_splits[row]*1024;
            std::copy_n(scratch.begin()+start,defined,current.begin()+copied);
            copied+=defined;
            poison_ok(scratch,start+defined,start+32768);
          }
        }
        require(copied==defined_mid_bytes,"defined split extent");
        std::copy_n(scratch.begin()+padding+mid_bytes,lse_bytes,current.begin()+copied);copied+=lse_bytes;
        std::copy_n(output.begin()+padding,output_bytes,current.begin()+copied);copied+=output_bytes;
        std::copy_n(scratch.begin()+padding+out_lse_offset,capacity*260,current.begin()+copied);
        if(first.empty())first=current;
        else require(current==first,"MLA repeated output/intermediate changed");
      }
      check(cuMemFree(result),"free output");
      check(cuMemFree(workspace),"free workspace");
    }
    for(std::size_t i=0;i<inputs.size();++i){
      std::vector<std::byte> after(inputs[i].size());
      check(cuMemcpyDtoH(after.data(),readonly[i],after.size()),"readonly readback");
      require(after==inputs[i],"readonly operand changed");check(cuMemFree(readonly[i]),"free input");
    }
    for(auto* instance:instances)plugin.destroy(instance);
    activation.context_owner.reset();
    for(auto stream:streams)check(cuStreamDestroy(stream),"destroy stream");
    CUcontext popped{};check(cuCtxPopCurrent(&popped),"pop");require(popped==context,"context mismatch");
    owner.reset();require(released,"context owner not released");
    std::cout.write(reinterpret_cast<char*>(first.data()),first.size());
    require(std::cout.good(),"cannot write result");return 0;
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n'<<std::flush;std::_Exit(1);}
}
