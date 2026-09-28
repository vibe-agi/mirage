#include "mirage/backends/qwen3_moe_resident/gqa_plugin.hpp"
#include "dispatch.hpp"
#include <cuda.h>
#include <cstring>
#include <limits>
#include <new>

namespace mirage::backends::qwen3_moe_resident {
namespace {
constexpr const char* ids[]{"qwen3_moe.gqa_decode.v1", "qwen3_moe.gqa_causal.v1"};
bool reject(const char** why, const char* message) noexcept { if(why) *why=message; return false; }
bool same(const char* a,const char* b) noexcept { return a && std::strcmp(a,b)==0; }
struct Layout { std::size_t bytes; std::uint32_t rank; std::int64_t shape[4], strides[4]; };
constexpr Layout query{8192,3,{1,32,128,0},{4096,128,1,0}};
constexpr Layout kv_row{1024,3,{1,4,128,0},{512,128,1,0}};
constexpr Layout output{8192,2,{1,4096,0,0},{4096,1,0,0}};
constexpr Layout cache{16777216,4,{512,4,16,256},{16384,256,1024,1}};
bool matches(const RuntimeTensorDescriptorV1& v,const Layout& x) noexcept {
  if(!v.buffer_id || !*v.buffer_id || v.dtype!=ScalarType::bf16 || v.bytes!=x.bytes || v.rank!=x.rank) return false;
  for(int i=0;i<4;++i) if(v.shape[i]!=x.shape[i] || v.element_strides[i]!=x.strides[i]) return false;
  return true;
}
bool validate(const ResidentNodeDescriptorV1* n,const char** why) noexcept {
  if(why) *why=nullptr;
  if(!n || !n->operation_id || !*n->operation_id || (!same(n->kernel_id,ids[0]) && !same(n->kernel_id,ids[1])) ||
     !same(n->target_sm,"sm_121") || n->workspace_bytes!=gqa_workspace_bytes || n->workspace_alignment!=256)
    return reject(why,"Qwen GQA kernel/target/workspace differs");
  const auto capacity = same(n->kernel_id,ids[0]) ? 1 : 1024;
  auto q=query, kv=kv_row, out=output;
  q.shape[0]=kv.shape[0]=out.shape[0]=capacity;
  q.bytes*=capacity; kv.bytes*=capacity; out.bytes*=capacity;
  if(!n->inputs || n->input_count!=3 || !n->outputs || n->output_count!=1 ||
     !n->mutable_state || n->mutable_state_count!=1 || n->resident_operand_count!=0 ||
     !matches(n->inputs[0],q) || !matches(n->inputs[1],kv) || !matches(n->inputs[2],kv) ||
     !matches(n->outputs[0],out) || !matches(n->mutable_state[0],cache))
    return reject(why,"Qwen GQA requires exact capacity/32Q/4KV/D128 packed-NHD bindings");
  return true;
}
void* create(const void* opaque,const ResidentNodeDescriptorV1* const* nodes,std::size_t count,const char** why) noexcept {
  if(why) *why=nullptr;
  auto* a=static_cast<const GqaActivationInput*>(opaque);
  if(!a || !a->expected_context || !a->context_owner || !nodes || !count) {
    reject(why,"GQA activation requires owned context and selected nodes"); return nullptr;
  }
  for(std::size_t i=0;i<count;++i) if(!validate(nodes[i],why)) return nullptr;
  CUcontext current{};
  if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=a->expected_context ||
     gqa_detail::prepare()!=KernelStatusV1::success) {
    reject(why,"GQA native preparation/context failed"); return nullptr;
  }
  try { return new GqaActivationInput(*a); }
  catch(const std::bad_alloc&) { reject(why,"GQA activation allocation failed"); return nullptr; }
}
void destroy(void* p) noexcept { delete static_cast<GqaActivationInput*>(p); }
std::int32_t launch(void* opaque,const ResidentLaunchV1* r) noexcept {
  constexpr auto invalid=static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  if(!opaque || !r || !r->descriptor) return invalid;
  if(!validate(r->descriptor,nullptr)) return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  if(!r->tokens || r->tokens>static_cast<std::uint64_t>(r->descriptor->inputs[0].shape[0]) ||
     (r->device_position && r->tokens!=1) ||
     r->position>=8192 || r->tokens>8192-r->position ||
     reinterpret_cast<std::uintptr_t>(r->stream)<=2 || !r->inputs || !r->outputs || !r->mutable_state) return invalid;
  const void* p[]{r->inputs[0],r->inputs[1],r->inputs[2],r->outputs[0],r->mutable_state[0],r->workspace};
  const std::size_t sizes[]{r->descriptor->inputs[0].bytes,r->descriptor->inputs[1].bytes,
    r->descriptor->inputs[2].bytes,r->descriptor->outputs[0].bytes,16777216,gqa_workspace_bytes};
  for(int i=0;i<6;++i) {
    auto a=reinterpret_cast<std::uintptr_t>(p[i]);
    if(!a || a%((i>=4)?256:16) || a>std::numeric_limits<std::uintptr_t>::max()-sizes[i]) return invalid;
  }
  for(int i=0;i<6;++i) for(int j=i+1;j<6;++j) {
    auto a=reinterpret_cast<std::uintptr_t>(p[i]), b=reinterpret_cast<std::uintptr_t>(p[j]);
    if(a<b+sizes[j] && b<a+sizes[i]) return invalid;
  }
  if(r->device_position) {
    const auto cursor=reinterpret_cast<std::uintptr_t>(r->device_position);
    constexpr auto cursor_bytes=sizeof(std::uint64_t);
    if(cursor%alignof(std::uint64_t) || cursor>std::numeric_limits<std::uintptr_t>::max()-cursor_bytes)
      return invalid;
    // Caller-validated T1 cursor is independent of all writable output/KV/
    // workspace ranges. It remains unchanged while every layer consumes it.
    for(int i=3;i<6;++i) {
      const auto begin=reinterpret_cast<std::uintptr_t>(p[i]);
      if(cursor<begin+sizes[i] && begin<cursor+cursor_bytes) return invalid;
    }
  }
  CUcontext current{};
  if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=static_cast<GqaActivationInput*>(opaque)->expected_context)
    return static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  return static_cast<std::int32_t>(gqa_detail::execute(*r));
}
}
const ResidentKernelPluginV1& gqa_plugin() noexcept {
  static const ResidentKernelPluginV1 p{kernel_plugin_abi_v1,"mirage.qwen3_moe.gqa.fa2.v1",ids,2,validate,create,destroy,launch,true};
  return p;
}
}
