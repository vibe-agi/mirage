#include "mirage/backends/qwen3_moe_resident/gqa_plugin.hpp"
#include <cuda.h>
#include <array>
#include <memory>

namespace q=mirage::backends::qwen3_moe_resident;
namespace {
struct Context {
  CUdevice device{}; CUcontext context{}; bool retained{};
  ~Context(){if(retained) cuDevicePrimaryCtxRelease(device);}
};
struct Handle {
  std::shared_ptr<Context> context;
  void* instance{};
  std::array<mirage::RuntimeTensorDescriptorV1,3> inputs{{
    {"query",8192,mirage::ScalarType::bf16,3,{1,32,128,0},{4096,128,1,0}},
    {"new_k",1024,mirage::ScalarType::bf16,3,{1,4,128,0},{512,128,1,0}},
    {"new_v",1024,mirage::ScalarType::bf16,3,{1,4,128,0},{512,128,1,0}}}};
  mirage::RuntimeTensorDescriptorV1 output{"attention",8192,mirage::ScalarType::bf16,2,{1,4096,0,0},{4096,1,0,0}};
  mirage::RuntimeTensorDescriptorV1 cache{"kv",16777216,mirage::ScalarType::bf16,4,{512,4,16,256},{16384,256,1024,1}};
  mirage::ResidentNodeDescriptorV1 node;
  explicit Handle(std::size_t capacity)
      : node{"gqa-test",capacity==1?"qwen3_moe.gqa_decode.v1":"qwen3_moe.gqa_causal.v1",
             "sm_121",q::gqa_workspace_bytes,256,inputs.data(),3,&output,1,&cache,1,nullptr,0} {
    for(auto& input:inputs) { input.shape[0]=static_cast<std::int64_t>(capacity); input.bytes*=capacity; }
    output.shape[0]=static_cast<std::int64_t>(capacity); output.bytes*=capacity;
  }
  ~Handle(){if(instance) q::gqa_plugin().destroy(instance);}
};
}
extern "C" void* mirage_qwen_gqa_test_create_capacity(std::uint64_t capacity) noexcept {
  if(capacity!=1 && capacity!=1024) return nullptr;
  try {
    auto h=std::make_unique<Handle>(static_cast<std::size_t>(capacity));
    h->context=std::make_shared<Context>();
    if(cuCtxGetDevice(&h->context->device)!=CUDA_SUCCESS ||
       cuDevicePrimaryCtxRetain(&h->context->context,h->context->device)!=CUDA_SUCCESS) return nullptr;
    h->context->retained=true;
    q::GqaActivationInput a{h->context->context,h->context};
    const mirage::ResidentNodeDescriptorV1* nodes[]{&h->node};
    h->instance=q::gqa_plugin().create(&a,nodes,1,nullptr);
    return h->instance?h.release():nullptr;
  } catch(...) {return nullptr;}
}
extern "C" void* mirage_qwen_gqa_test_create() noexcept {return mirage_qwen_gqa_test_create_capacity(1);}
extern "C" void mirage_qwen_gqa_test_destroy(void* p) noexcept {delete static_cast<Handle*>(p);}
extern "C" std::size_t mirage_qwen_gqa_test_workspace() noexcept {return q::gqa_workspace_bytes;}
extern "C" int mirage_qwen_gqa_test_launch_tokens_cursor(void* h,void* query,void* k,void* v,void* kv,void* out,
    void* workspace,std::uint64_t position,std::uint64_t tokens,void* stream,const void* device_position) noexcept {
  if(!h) return 1;
  auto* handle=static_cast<Handle*>(h);
  const void* in[]{query,k,v}; void* outs[]{out}; void* state[]{kv};
  mirage::ResidentLaunchV1 r{&handle->node,in,outs,state,nullptr,workspace,static_cast<std::size_t>(tokens),1,position,stream,device_position};
  return q::gqa_plugin().launch(handle->instance,&r);
}
// Keep both original native entry points ABI-compatible for nullptr/decode and
// prefill regressions. The new entry only supplies caller-owned cursor storage.
extern "C" int mirage_qwen_gqa_test_launch_tokens(void* h,void* query,void* k,void* v,void* kv,void* out,
    void* workspace,std::uint64_t position,std::uint64_t tokens,void* stream) noexcept {
  return mirage_qwen_gqa_test_launch_tokens_cursor(h,query,k,v,kv,out,workspace,position,tokens,stream,nullptr);
}
extern "C" int mirage_qwen_gqa_test_launch(void* h,void* query,void* k,void* v,void* kv,void* out,
    void* workspace,std::uint64_t position,void* stream) noexcept {
  return mirage_qwen_gqa_test_launch_tokens(h,query,k,v,kv,out,workspace,position,1,stream);
}
