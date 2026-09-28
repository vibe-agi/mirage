// Isolated composed selector Plugin, not ModelRuntime. stdin: actual FP8 query,
// adjusted FP32 weights and Plan-shaped cache; never reference logits/indices.
// stdout: full capacity workspace + selected rows, after retirement checks.
#include "mirage/backends/glm_moe_dsa_resident/indexer_select_plugin.hpp"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace backend = mirage::backends::glm_moe_dsa_resident;
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void check(CUresult status, const char* message) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(message);
}
void guard(const std::vector<std::byte>& value, std::size_t padding, std::size_t bytes) {
  for (std::size_t i = 0; i < padding; ++i)
    require(value[i] == std::byte{0xa5} && value[padding + bytes + i] == std::byte{0xa5},
            "selector guard changed");
}
unsigned number(const char* text) {
  const std::string_view value(text);
  unsigned result{};
  const auto parsed=std::from_chars(value.data(),value.data()+value.size(),result);
  require(parsed.ec==std::errc{} && parsed.ptr==value.data()+value.size(),"invalid argument");
  return result;
}
}

int main(int argc,char** argv) {
  try {
    require(std::endian::native == std::endian::little, "little-endian gate required");
    require(argc==1 || argc==4,"expected capacity tokens position");
    const unsigned capacity=argc==1 ? 1 : number(argv[1]);
    const unsigned tokens=argc==1 ? 1 : number(argv[2]);
    const unsigned position=argc==1 ? 0 : number(argv[3]);
    require((capacity==1 || capacity==2) && tokens>0 && tokens<=capacity,"invalid capacity/tokens");
    const unsigned pages=capacity==1 ? 2 : 33;
    require(position<=pages*64-tokens,"invalid position");
    const std::size_t workspace_bytes=capacity==1 ? 4608 : 25344;
    const std::size_t selected_bytes=capacity*8192;
    const std::size_t stride=capacity==1 ? 256 : 2304;
    const std::size_t rowstate=capacity==1 ? 1024 : 18432;
    const std::size_t schedule=capacity==1 ? 4112 : 24608;
    const std::size_t lengths=capacity==1 ? 4504 : 25000;
    const std::size_t end=capacity==1 ? 4516 : 25140;
    std::array<std::vector<std::byte>, 3> inputs{
        std::vector<std::byte>(capacity*4096), std::vector<std::byte>(capacity*128),
        std::vector<std::byte>(pages*8448)};
    for (auto& value : inputs) {
      std::cin.read(reinterpret_cast<char*>(value.data()), value.size());
      require(std::cin.good(), "short selector input");
    }
    require(std::cin.peek() == std::char_traits<char>::eof(), "trailing selector input");
    const std::array<mirage::RuntimeTensorDescriptorV1, 3> tensors{{
        {"query", capacity*4096, mirage::ScalarType::fp8_e4m3, 3, {capacity,32,128,0}, {4096,128,1,0}},
        {"adjusted_weights", capacity*128, mirage::ScalarType::fp32, 2, {capacity,32,0,0}, {32,1,0,0}},
        {"cache", pages*8448, mirage::ScalarType::uint8, 3, {pages,64,132,0}, {8448,132,1,0}},
    }};
    const mirage::RuntimeTensorDescriptorV1 output{
        "selected_positions", selected_bytes, mirage::ScalarType::int32, 2,
        {capacity,2048,0,0}, {2048,1,0,0}};
    const mirage::ResidentNodeDescriptorV1 descriptor{
        "layer.0.indexer_topk", "glm_moe_dsa.sparse_indexer_topk.v1", "sm_121", workspace_bytes,256,
        tensors.data(),3,&output,1,nullptr,0,nullptr,0};
    const auto& plugin = backend::indexer_select_plugin();
    const char* reason{};
    require(plugin.validate(&descriptor,&reason), reason ? reason : "invalid selector descriptor");
    check(cuInit(0),"init"); CUdevice device{}; CUcontext context{};
    check(cuDeviceGet(&device,0),"device");
    check(cuDevicePrimaryCtxRetain(&context,device),"retain");
    bool released=false;
    std::shared_ptr<const void> owner(context,[&](const void*) {
      released=cuDevicePrimaryCtxRelease(device)==CUDA_SUCCESS;
    });
    check(cuCtxPushCurrent(context),"push");
    backend::IndexerSelectActivationInput activation{context,owner};
    const mirage::ResidentNodeDescriptorV1* nodes[]{&descriptor};
    std::array<void*,2> instances{};
    for(auto& instance:instances) {
      instance=plugin.create(&activation,nodes,1,&reason);
      require(instance!=nullptr,reason ? reason : "create selector instance");
    }
    std::array<CUdeviceptr,3> readonly{};
    std::array<const void*,3> pointers{};
    for(std::size_t i=0;i<inputs.size();++i) {
      check(cuMemAlloc(&readonly[i],inputs[i].size()),"readonly allocation");
      check(cuMemcpyHtoD(readonly[i],inputs[i].data(),inputs[i].size()),"upload readonly");
      pointers[i]=reinterpret_cast<const void*>(readonly[i]);
    }
    check(cuCtxSynchronize(),"finish pageable uploads before nondefault stream");
    std::array<CUstream,2> streams{};
    for(auto& stream:streams)check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"stream");
    std::vector<std::byte> first(workspace_bytes+selected_bytes),current(first.size());bool seen=false;
    for(std::size_t padding:{std::size_t{256},std::size_t{0}}) {
      CUdeviceptr scratch{},selected{};
      check(cuMemAlloc(&scratch,workspace_bytes+2*padding),"complete workspace");
      check(cuMemAlloc(&selected,selected_bytes+2*padding),"complete selected output");
      std::vector<std::byte> workspace(workspace_bytes+2*padding),result(selected_bytes+2*padding);
      void* outputs[]{reinterpret_cast<void*>(selected+padding)};
      for(unsigned iteration=0;iteration<100;++iteration) {
        const auto stream=streams[iteration%2];
        check(cuMemsetD8Async(scratch,0xa5,workspace.size(),stream),"poison workspace");
        check(cuMemsetD8Async(selected,0xa5,result.size(),stream),"poison selected");
        const mirage::ResidentLaunchV1 request{
            &descriptor,pointers.data(),outputs,nullptr,nullptr,
            reinterpret_cast<void*>(scratch+padding),tokens,iteration%2,position,stream};
        require(plugin.launch(instances[iteration%2],&request)==0,"selector launch");
        check(cuStreamSynchronize(stream),"drain selector");
        check(cuMemcpyDtoH(workspace.data(),scratch,workspace.size()),"workspace readback");
        check(cuMemcpyDtoH(result.data(),selected,result.size()),"selected readback");
        guard(workspace,padding,workspace_bytes);guard(result,padding,selected_bytes);
        for(std::size_t i=end;i<workspace_bytes;++i)
          require(workspace[padding+i]==std::byte{0xa5},"selector tail padding changed");
        for(unsigned row=tokens;row<capacity;++row) {
          for(auto [start,size]:std::array<std::array<std::size_t,2>,3>{{
              {row*stride*4,stride*4},{rowstate+row*3088,3088},{lengths+row*4,4}}})
            require(std::all_of(workspace.begin()+padding+start,workspace.begin()+padding+start+size,
                    [](std::byte byte){return byte==std::byte{0xa5};}),"inactive workspace row changed");
          require(std::all_of(result.begin()+padding+row*8192,result.begin()+padding+(row+1)*8192,
                  [](std::byte byte){return byte==std::byte{0xa5};}),"inactive selected row changed");
        }
        std::copy_n(workspace.begin()+padding,workspace_bytes,current.begin());
        std::copy_n(result.begin()+padding,selected_bytes,current.begin()+workspace_bytes);
        if(!seen){first=current;seen=true;}
        else {
          for(unsigned row=0;row<tokens;++row) {
            const auto begin=row*stride*4;
            require(std::equal(current.begin()+begin,current.begin()+begin+(position+row+1)*4,
                               first.begin()+begin),"causal logits changed");
          }
          // Active TopK row-state scratch and noncausal logits have no frozen
          // post-call Oracle. Preserve them, but do not invent expected bytes.
          require(std::equal(current.begin()+schedule,current.end(),first.begin()+schedule),
                  "defined selector metadata/output changed");
        }
      }
      check(cuMemFree(selected),"free selected");check(cuMemFree(scratch),"free workspace");
    }
    for(std::size_t i=0;i<inputs.size();++i) {
      std::vector<std::byte> after(inputs[i].size());
      check(cuMemcpyDtoH(after.data(),readonly[i],after.size()),"complete readonly check");
      require(after==inputs[i],"selector input mutated");check(cuMemFree(readonly[i]),"free readonly");
    }
    for(auto stream:streams)check(cuStreamDestroy(stream),"destroy stream");
    CUcontext popped{};check(cuCtxPopCurrent(&popped),"pop");require(popped==context,"context changed");
    for(auto instance:instances)plugin.destroy(instance);
    CUcontext restored{};check(cuCtxGetCurrent(&restored),"restored context");
    require(restored==nullptr,"destructor leaked context");
    activation.context_owner.reset();owner.reset();require(released,"context owner not retired");
    std::cout.write(reinterpret_cast<const char*>(first.data()),first.size());
    std::cout.flush();require(std::cout.good(),"cannot write selector output");return 0;
  } catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n'<<std::flush;std::_Exit(1);
  }
}
