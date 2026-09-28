#include "mirage/backends/qwen3_moe_resident/routed_plugin.hpp"
#include "artifact_contract.hpp"
#include "qwen_routed_artifacts.hpp"
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
#ifndef MIRAGE_QWEN3_INDIRECT_HEADER
// Host contract fixtures supply their SDK-boundary artifact stub by name.
#define MIRAGE_QWEN3_INDIRECT_HEADER "qwen_indirect_artifacts.hpp"
#endif
#include MIRAGE_QWEN3_INDIRECT_HEADER
#endif
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
#ifndef MIRAGE_QWEN3_RESIDENT_HEADER
#define MIRAGE_QWEN3_RESIDENT_HEADER "qwen_resident_artifacts.hpp"
#endif
#include MIRAGE_QWEN3_RESIDENT_HEADER
#ifndef MIRAGE_QWEN3_RESIDENT_AFFINE
// Existing authenticated global-table bundles predate this private selector.
#define MIRAGE_QWEN3_RESIDENT_AFFINE 0
#endif
#ifndef MIRAGE_QWEN3_RESIDENT_FULL_CLEAR
#define MIRAGE_QWEN3_RESIDENT_FULL_CLEAR 0
#endif
#include "../resident/data.hpp"
#include "mirage/device_page_table.hpp"
#endif
#include <cuda.h>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <new>

namespace mirage::backends::qwen3_moe_resident {
namespace {
namespace e = routed_embedded;
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
static_assert(MIRAGE_QWEN3_RESIDENT_AFFINE==0 || MIRAGE_QWEN3_RESIDENT_AFFINE==1);
static_assert(MIRAGE_QWEN3_RESIDENT_FULL_CLEAR==0 || MIRAGE_QWEN3_RESIDENT_FULL_CLEAR==1);
#if MIRAGE_QWEN3_RESIDENT_AFFINE
// A legacy global header cannot be reinterpreted by a command-line selector.
static_assert(e::resident_affine,"affine launch requires its authenticated affine artifact header");
#endif
#endif
constexpr const char* ids[]{"qwen3_moe.fp8_routed_expert.v1"};
constexpr const char* quantization="qwen3_moe.fp8_e4m3.ue8m0.v1";
constexpr std::size_t block_bytes=4759552;
constexpr e::Workspace work(e::local_rows);
constexpr e::BatchWorkspace batch_work;
static_assert(batch_work.bytes==45920256 && batch_work.bytes%1024==0);
static_assert(batch_work.quant_sf%256==0 && batch_work.a1%256==0 && batch_work.sf1%256==0 &&
              batch_work.indices%256==0 && batch_work.gate_up%256==0 && batch_work.a2%256==0 &&
              batch_work.sf2%256==0 && batch_work.expert_output%256==0 && batch_work.route_rows%256==0);
static_assert(e::local_rows==64 && work.bytes==2475776 && work.bytes%256==0);
static_assert(work.sf1%256==0 && work.indices%256==0 && work.gate_up%256==0 &&
              work.a2%256==0 && work.sf2%256==0 && work.route_rows%256==0);
constexpr const e::GemmArtifact* gemms[]{&e::w13,&e::w2};
constexpr const char* glue_names[]{"mirage_qwen_routed_quantize", "mirage_qwen_routed_swiglu",
                                  "mirage_qwen_routed_reduce"};
constexpr const char* batch_names[]{"mirage_qwen_routed_batch_quantize","mirage_qwen_routed_batch_gather",
  "mirage_qwen_routed_batch_swiglu","mirage_qwen_routed_batch_scatter","mirage_qwen_routed_batch_reduce"};
std::size_t workspace_for(std::size_t capacity) noexcept {return capacity==1?work.bytes:batch_work.bytes;}
bool same(const char* a,const char* b) noexcept {return a && std::strcmp(a,b)==0;}
bool named(const char* p) noexcept {return p && *p;}
bool reject(const char** reason,const char* text) noexcept {if(reason)*reason=text;return false;}
template<class T> bool matrix(const T& v,ScalarType dtype,std::size_t bytes,
                              std::int64_t n,std::int64_t k,std::int64_t sn,std::int64_t sk) noexcept {
  return v.dtype==dtype && v.bytes==bytes && v.rank==2 &&
    v.shape[0]==n && v.shape[1]==k && v.shape[2]==0 && v.shape[3]==0 &&
    v.element_strides[0]==sn && v.element_strides[1]==sk &&
    v.element_strides[2]==0 && v.element_strides[3]==0;
}
bool validate_package(const PackageKernelDescriptor* p,const char** reason) noexcept {
  if(reason)*reason=nullptr;
  if(!p || !same(p->kernel_id,ids[0]) || !same(p->target_sm,"sm_121") ||
     !same(p->quantization_id,quantization) || p->slot_bytes!=block_bytes ||
     p->block_alignment!=4096 || (p->workspace_max_tokens!=1 && p->workspace_max_tokens!=1024) ||
     p->workspace_bytes_per_token!=workspace_for(p->workspace_max_tokens)/p->workspace_max_tokens ||
     p->view_count!=4 || !p->views)
    return reject(reason,"Qwen routed Package identity/capacity differs");
  constexpr const char* roles[]{"w13_weight","w13_weight_scale_inv","w2_weight","w2_weight_scale_inv"};
  constexpr std::size_t offsets[]{0,3145728,3170304,4743168};
  constexpr std::size_t bytes[]{3145728,24576,1572864,16384};
  constexpr std::int64_t ns[]{1536,1536,2048,2048},ks[]{2048,4,768,2};
  for(std::size_t i=0;i<4;++i){
    const bool sf=i%2;
    if(!same(p->views[i].role,roles[i]) || p->views[i].offset!=offsets[i] ||
       !matrix(p->views[i],sf?ScalarType::int32:ScalarType::fp8_e4m3,bytes[i],
               ns[i],ks[i],sf?1:ks[i],sf?ns[i]:1))
      return reject(reason,"Qwen routed finalized Block view differs");
  }
  return true;
}
bool node_contract(const ResidentNodeDescriptorV1* n,const RoutedDomainDescriptorV1* d,
                   const char** reason,std::size_t capacity) noexcept {
  if(reason)*reason=nullptr;
  if(!n || !d || !named(n->operation_id) || !same(n->kernel_id,ids[0]) || !same(n->target_sm,"sm_121") ||
     d->expert_id_start!=0 || d->expert_count!=128 || d->top_k!=8 ||
     n->workspace_bytes!=workspace_for(capacity) || n->workspace_alignment!=256 ||
     n->input_count!=3 || !n->inputs || n->output_count!=1 || !n->outputs ||
     n->mutable_state_count!=0 || n->resident_operand_count!=0)
    return reject(reason,"Qwen routed node/domain/workspace differs");
  const auto rows=static_cast<std::int64_t>(capacity);
  if(!matrix(n->inputs[0],ScalarType::bf16,4096*capacity,rows,2048,2048,1) ||
     !matrix(n->inputs[1],ScalarType::int32,32*capacity,rows,8,8,1) ||
     !matrix(n->inputs[2],ScalarType::fp32,32*capacity,rows,8,8,1) ||
     !matrix(n->outputs[0],ScalarType::bf16,4096*capacity,rows,2048,2048,1) ||
     !named(n->inputs[0].buffer_id) || !named(n->inputs[1].buffer_id) ||
     !named(n->inputs[2].buffer_id) || !named(n->outputs[0].buffer_id))
    return reject(reason,"Qwen routed tensor shape/stride/dtype differs");
  return true;
}
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
struct ResidentNative {
  const RoutedActivationInput activation;
  std::array<CUmodule,3> modules{};
  std::array<CUfunction,2> gemm{};
  std::array<CUfunction,4> glue{};
  explicit ResidentNative(const RoutedActivationInput& a):activation(a){}
  ~ResidentNative() noexcept {
    CUcontext previous{};
    const auto context=static_cast<CUcontext>(activation.expected_context);
    if(cuCtxGetCurrent(&previous)!=CUDA_SUCCESS)std::terminate();
    const bool push=previous!=context;
    if(push && cuCtxPushCurrent(context)!=CUDA_SUCCESS)std::terminate();
    for(std::size_t i=modules.size();i-->0;)if(modules[i] && cuModuleUnload(modules[i])!=CUDA_SUCCESS)std::terminate();
    CUcontext popped{};
    if(push && (cuCtxPopCurrent(&popped)!=CUDA_SUCCESS || popped!=context))std::terminate();
  }
};
std::shared_ptr<const ResidentNative> load_resident_native(const RoutedActivationInput& a,const char** reason) {
  auto p=std::make_shared<ResidentNative>(a);
  const e::GemmArtifact* artifacts[]{&e::resident_w13,&e::resident_w2};
  for(unsigned i=0;i<3;++i){
    const void* image=i==2?e::resident_glue_cubin:artifacts[i]->cubin;
    if(cuModuleLoadData(&p->modules[i],image)!=CUDA_SUCCESS || !p->modules[i]){
      reject(reason,"resident routed module preload failed");return {};
    }
  }
  for(unsigned i=0;i<2;++i){
    if(cuModuleGetFunction(&p->gemm[i],p->modules[i],artifacts[i]->entry)!=CUDA_SUCCESS || !p->gemm[i] ||
       cuFuncLoad(p->gemm[i])!=CUDA_SUCCESS || cuFuncSetAttribute(p->gemm[i],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
         static_cast<int>(artifacts[i]->smem_bytes))!=CUDA_SUCCESS){reject(reason,"resident GEMM preload failed");return {};}
  }
  const char* names[]{"mirage_qwen_resident_validate","mirage_qwen_resident_quantize",
    "mirage_qwen_resident_swiglu","mirage_qwen_resident_reduce"};
  for(unsigned i=0;i<4;++i){
    if(cuModuleGetFunction(&p->glue[i],p->modules[2],names[i])!=CUDA_SUCCESS || !p->glue[i] ||
       cuFuncLoad(p->glue[i])!=CUDA_SUCCESS){reject(reason,"resident glue preload failed");return {};}
  }
  return p;
}
#endif
struct Instance {
  const RoutedActivationInput activation;
  const std::size_t capacity;
  std::array<CUmodule,7> modules{};
  std::array<CUfunction,2> gemm{};
  std::array<CUfunction,3> glue{};
  std::array<CUfunction,5> batch{};
  std::array<CUfunction,2> indirect_gemm{},indirect_glue{};
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
  std::shared_ptr<const ResidentNative> resident_native;
#endif
  explicit Instance(const RoutedActivationInput& a,std::size_t c):activation(a),capacity(c){}
  ~Instance() noexcept {
    bool any=false;for(auto m:modules)any|=m!=nullptr;
    if(!any)return;
    CUcontext previous{};
    const auto expected=static_cast<CUcontext>(activation.expected_context);
    if(cuCtxGetCurrent(&previous)!=CUDA_SUCCESS)std::terminate();
    const bool push=previous!=expected;
    if(push && cuCtxPushCurrent(expected)!=CUDA_SUCCESS)std::terminate();
    for(std::size_t i=modules.size();i-->0;)
      if(modules[i] && cuModuleUnload(modules[i])!=CUDA_SUCCESS)std::terminate();
    CUcontext popped{};
    if(push && (cuCtxPopCurrent(&popped)!=CUDA_SUCCESS || popped!=expected))std::terminate();
  }
};
void* create(const void* opaque,const PackageKernelDescriptor* package,const char** reason) noexcept {
  if(!validate_package(package,reason))return nullptr;
  const auto* a=static_cast<const RoutedActivationInput*>(opaque);
  if(!a || !a->expected_context || a->context_owner.use_count()==0){
    reject(reason,"Qwen routed activation requires an owned context");return nullptr;
  }
  CUcontext current{};CUdevice device{};int major{},minor{},sms{};
  if(cuInit(0)!=CUDA_SUCCESS || cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=a->expected_context ||
     cuCtxGetDevice(&device)!=CUDA_SUCCESS ||
     cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device)!=CUDA_SUCCESS ||
     cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device)!=CUDA_SUCCESS ||
     cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device)!=CUDA_SUCCESS ||
     major!=12 || minor!=1 || sms!=48){reject(reason,"Qwen routed requires owned GB10/48-SM context");return nullptr;}
  try{
    auto p=std::make_unique<Instance>(*a,package->workspace_max_tokens);
    for(std::size_t i=0;i<3;++i){
      const void* image=i==2?e::glue_cubin:gemms[i]->cubin;
      if(cuModuleLoadData(&p->modules[i],image)!=CUDA_SUCCESS || !p->modules[i]){
        reject(reason,"Qwen routed cubin preload failed");return nullptr;
      }
    }
    if(p->capacity==1024){
      if(cuModuleLoadData(&p->modules[3],e::batch_glue_cubin)!=CUDA_SUCCESS || !p->modules[3]){
        reject(reason,"Qwen batch glue module preload failed");return nullptr;
      }
      for(std::size_t i=0;i<5;++i){
        if(cuModuleGetFunction(&p->batch[i],p->modules[3],batch_names[i])!=CUDA_SUCCESS || !p->batch[i] ||
           cuFuncLoad(p->batch[i])!=CUDA_SUCCESS){reject(reason,"Qwen batch glue function preload failed");return nullptr;}
      }
    }
    for(std::size_t i=0;i<2;++i){
      if(cuModuleGetFunction(&p->gemm[i],p->modules[i],gemms[i]->entry)!=CUDA_SUCCESS || !p->gemm[i] ||
         cuFuncLoad(p->gemm[i])!=CUDA_SUCCESS ||
         cuFuncSetAttribute(p->gemm[i],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            static_cast<int>(gemms[i]->smem_bytes))!=CUDA_SUCCESS){
        reject(reason,"Qwen grouped function preload failed");return nullptr;
      }
    }
    for(std::size_t i=0;i<3;++i){
      if(cuModuleGetFunction(&p->glue[i],p->modules[2],glue_names[i])!=CUDA_SUCCESS || !p->glue[i] ||
         cuFuncLoad(p->glue[i])!=CUDA_SUCCESS){reject(reason,"Qwen routed glue preload failed");return nullptr;}
    }
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
    if(p->capacity==1024){
      const e::GemmArtifact* grouped[]{&e::indirect_w13,&e::indirect_w2};
      for(unsigned i=0;i<2;++i){
        if(cuModuleLoadData(&p->modules[4+i],grouped[i]->cubin)!=CUDA_SUCCESS || !p->modules[4+i] ||
           cuModuleGetFunction(&p->indirect_gemm[i],p->modules[4+i],grouped[i]->entry)!=CUDA_SUCCESS ||
           !p->indirect_gemm[i] || cuFuncLoad(p->indirect_gemm[i])!=CUDA_SUCCESS ||
           cuFuncSetAttribute(p->indirect_gemm[i],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                              static_cast<int>(grouped[i]->smem_bytes))!=CUDA_SUCCESS){
          reject(reason,"independent-Block grouped GEMM preload failed");return nullptr;
        }
      }
      if(cuModuleLoadData(&p->modules[6],e::indirect_glue_cubin)!=CUDA_SUCCESS || !p->modules[6]){
        reject(reason,"independent-Block glue preload failed");return nullptr;
      }
      const char* names[]{e::indirect_quantize_entry,e::indirect_swiglu_entry};
      for(unsigned i=0;i<2;++i){
        if(cuModuleGetFunction(&p->indirect_glue[i],p->modules[6],names[i])!=CUDA_SUCCESS ||
           !p->indirect_glue[i] || cuFuncLoad(p->indirect_glue[i])!=CUDA_SUCCESS){
          reject(reason,"independent-Block glue function preload failed");return nullptr;
        }
      }
    }
#endif
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
    if(p->capacity==1024){
      p->resident_native=load_resident_native(*a,reason);
      if(!p->resident_native)return nullptr;
    }
#endif
    return p.release();
  }catch(const std::bad_alloc&){reject(reason,"Qwen routed activation allocation failed");return nullptr;}
}
void destroy(void* p) noexcept {delete static_cast<Instance*>(p);}
bool validate_node(void* p,const ResidentNodeDescriptorV1* n,const RoutedDomainDescriptorV1* d,
                   const char** reason) noexcept {
  if(!p)return reject(reason,"Qwen routed activation missing");
  return node_contract(n,d,reason,static_cast<const Instance*>(p)->capacity);
}
bool encode(CUtensorMap& map,const e::TmaRecipe& r,const void* p,CUtensorMapDataType type) noexcept {
  const cuuint64_t dims[]{r.dimensions[0],r.dimensions[1]},stride[]{r.outer_stride_bytes};
  const cuuint32_t box[]{r.box[0],r.box[1]},elements[]{1,1};
  if(r.swizzle_bytes!=0 && r.swizzle_bytes!=128)return false;
  return cuTensorMapEncodeTiled(&map,type,2,const_cast<void*>(p),dims,stride,box,elements,
    CU_TENSOR_MAP_INTERLEAVE_NONE,r.swizzle_bytes?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
#if MIRAGE_QWEN3_RESIDENT_AFFINE
struct alignas(128) AffineMaps { CUtensorMap b,sfb; };
static_assert(sizeof(AffineMaps)==256 && alignof(AffineMaps)==128 && offsetof(AffineMaps,sfb)==128);
constexpr std::size_t resident_image_bytes=128*sizeof(resident_data::ExpectedBinding),resident_metadata_offset=0;
constexpr std::size_t resident_staging_bytes=0;
bool encode_affine(CUtensorMap& map,const e::TmaRecipe& r,const void* p,
                   CUtensorMapDataType type,std::uint64_t expert_stride) noexcept {
  const cuuint64_t dims[]{r.dimensions[0],r.dimensions[1],128},strides[]{r.outer_stride_bytes,expert_stride};
  const cuuint32_t box[]{r.box[0],r.box[1],1},elements[]{1,1,1};
  if(r.swizzle_bytes!=0 && r.swizzle_bytes!=128)return false;
  return cuTensorMapEncodeTiled(&map,type,3,const_cast<void*>(p),dims,strides,box,elements,
    CU_TENSOR_MAP_INTERLEAVE_NONE,r.swizzle_bytes?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}
#else
struct alignas(128) AllExpertMaps { CUtensorMap b[128],sfb[128]; };
struct alignas(128) ResidentImage { AllExpertMaps maps[2];resident_data::ExpectedBinding expected[128]; };
static_assert(sizeof(AllExpertMaps)==32768 && alignof(AllExpertMaps)==128);
static_assert(sizeof(ResidentImage)==resident_data::image_bytes && offsetof(ResidentImage,expected)==resident_data::metadata_offset);
constexpr std::size_t resident_image_bytes=resident_data::image_bytes,resident_metadata_offset=resident_data::metadata_offset;
constexpr std::size_t resident_staging_bytes=sizeof(ResidentImage);
#endif
struct ResidentWindow {
  const std::shared_ptr<const ResidentNative> native;
  const RoutedDomainDescriptorV1 domain;
  const void* page_table;
  const std::size_t page_count;
  std::array<resident_data::ExpectedBinding,128> expected{};
#if MIRAGE_QWEN3_RESIDENT_AFFINE
  AffineMaps maps[2]{};
#endif
  CUdeviceptr image{};
  ResidentWindow(std::shared_ptr<const ResidentNative> n,const ResidentRoutedWindowV1& w)
      :native(std::move(n)),domain(*w.domain),page_table(w.device_page_table),page_count(w.page_count){}
  ~ResidentWindow() noexcept {
    if(!image)return;
    CUcontext previous{};const auto context=static_cast<CUcontext>(native->activation.expected_context);
    if(cuCtxGetCurrent(&previous)!=CUDA_SUCCESS)std::terminate();
    const bool push=previous!=context;
    if(push && cuCtxPushCurrent(context)!=CUDA_SUCCESS)std::terminate();
    if(cuMemFree(image)!=CUDA_SUCCESS)std::terminate();
    CUcontext popped{};
    if(push && (cuCtxPopCurrent(&popped)!=CUDA_SUCCESS || popped!=context))std::terminate();
  }
};
std::size_t resident_bound(void* opaque,const ResidentNodeDescriptorV1* node,const RoutedDomainDescriptorV1* domain) noexcept {
  const auto* parent=static_cast<const Instance*>(opaque);
  return parent && parent->capacity==1024 && parent->resident_native && node_contract(node,domain,nullptr,1024)
    ?resident_image_bytes+resident_staging_bytes+sizeof(ResidentWindow):0;
}
bool overlap(std::uintptr_t a,std::size_t ab,std::uintptr_t b,std::size_t bb) noexcept {return a<b+bb && b<a+ab;}
bool bounded_pointer(const void* p,std::size_t bytes,std::size_t alignment) noexcept {
  const auto address=reinterpret_cast<std::uintptr_t>(p);
  return address && address%alignment==0 && bytes && address<=std::numeric_limits<std::uintptr_t>::max()-bytes;
}
void* resident_create(void* opaque,const ResidentRoutedWindowV1* request,const char** reason) noexcept {
  if(reason)*reason=nullptr;
  const auto* parent=static_cast<const Instance*>(opaque);
  const auto bound=request?resident_bound(opaque,request->node,request->domain):0;
  if(!bound || request->allocation_limit_bytes<bound || request->binding_count!=128 || !request->bindings ||
     request->page_count==0 || request->page_count>std::numeric_limits<std::size_t>::max()/sizeof(DevicePageEntry) ||
     !bounded_pointer(request->device_page_table,request->page_count*sizeof(DevicePageEntry),alignof(DevicePageEntry))){
    reject(reason,"resident Window metadata/domain/allocation bound differs");return nullptr;
  }
  const auto page_address=reinterpret_cast<std::uintptr_t>(request->device_page_table);
  for(unsigned eid=0;eid<128;++eid){
    const auto& b=request->bindings[eid];
    if(b.expert_id!=eid || b.layer_id!=request->domain->layer_id || b.page_index>=request->page_count ||
       !b.expected_generation || b.block_bytes!=block_bytes || !bounded_pointer(b.device_block,block_bytes,4096) ||
       overlap(reinterpret_cast<std::uintptr_t>(b.device_block),block_bytes,page_address,request->page_count*sizeof(DevicePageEntry))){
      reject(reason,"resident Window binding is missing, out of domain or malformed");return nullptr;
    }
    for(unsigned other=0;other<eid;++other){
      const auto& a=request->bindings[other];
      if(a.page_index==b.page_index || overlap(reinterpret_cast<std::uintptr_t>(a.device_block),block_bytes,
          reinterpret_cast<std::uintptr_t>(b.device_block),block_bytes)){
        reject(reason,"resident Window repeats/aliases an Expert capability");return nullptr;
      }
    }
  }
#if MIRAGE_QWEN3_RESIDENT_AFFINE
  const auto first=reinterpret_cast<std::uintptr_t>(request->bindings[0].device_block);
  const auto second=reinterpret_cast<std::uintptr_t>(request->bindings[1].device_block);
  const auto expert_stride=second>first?second-first:0;
  if(expert_stride<block_bytes || expert_stride%16 || expert_stride>=(std::uint64_t{1}<<40) ||
     expert_stride>(std::numeric_limits<std::uintptr_t>::max()-first-block_bytes)/127){
    reject(reason,"affine Window stride or full Block span is invalid");return nullptr;
  }
  for(unsigned eid=0;eid<128;++eid){
    if(reinterpret_cast<std::uintptr_t>(request->bindings[eid].device_block)!=first+eid*expert_stride){
      reject(reason,"affine Window requires all Expert addresses in exact positive stride order");return nullptr;
    }
  }
#endif
  CUcontext current{};
  if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=parent->activation.expected_context){
    reject(reason,"resident Window context differs");return nullptr;
  }
  try{
    auto window=std::make_unique<ResidentWindow>(parent->resident_native,*request);
#if !MIRAGE_QWEN3_RESIDENT_AFFINE
    auto staging=std::make_unique<ResidentImage>();
#endif
    const e::GemmArtifact* artifacts[]{&e::resident_w13,&e::resident_w2};
    for(unsigned eid=0;eid<128;++eid){
      const auto& b=request->bindings[eid];
      const auto address=reinterpret_cast<std::uintptr_t>(b.device_block);
      window->expected[eid]={b.page_index,b.expected_generation,address};
#if !MIRAGE_QWEN3_RESIDENT_AFFINE
      staging->expected[eid]=window->expected[eid];
      for(unsigned g=0;g<2;++g){
        if(!encode(staging->maps[g].b[eid],artifacts[g]->tma[1],reinterpret_cast<void*>(address+(g?3170304:0)),CU_TENSOR_MAP_DATA_TYPE_UINT8) ||
           !encode(staging->maps[g].sfb[eid],artifacts[g]->tma[3],reinterpret_cast<void*>(address+(g?4743168:3145728)),CU_TENSOR_MAP_DATA_TYPE_INT32)){
          reject(reason,"resident immutable table encode failed");return nullptr;
        }
      }
#endif
    }
#if MIRAGE_QWEN3_RESIDENT_AFFINE
    for(unsigned g=0;g<2;++g){
      if(!encode_affine(window->maps[g].b,artifacts[g]->tma[1],reinterpret_cast<void*>(first+(g?3170304:0)),
                         CU_TENSOR_MAP_DATA_TYPE_UINT8,expert_stride) ||
         !encode_affine(window->maps[g].sfb,artifacts[g]->tma[3],reinterpret_cast<void*>(first+(g?4743168:3145728)),
                         CU_TENSOR_MAP_DATA_TYPE_INT32,expert_stride)){
        reject(reason,"affine immutable rank3 map encode failed");return nullptr;
      }
    }
    const void* image_data=window->expected.data();
#else
    const void* image_data=staging.get();
#endif
    if(cuMemAlloc(&window->image,resident_image_bytes)!=CUDA_SUCCESS ||
       !bounded_pointer(reinterpret_cast<void*>(window->image),resident_image_bytes,128)){
      reject(reason,"resident table device allocation failed");return nullptr;
    }
    const auto uploaded=cuMemcpyHtoD(window->image,image_data,resident_image_bytes);
    const auto drained=cuCtxSynchronize(); // Also attempt drain after an upload error, before cleanup.
    if(uploaded!=CUDA_SUCCESS || drained!=CUDA_SUCCESS){
      reject(reason,"resident immutable table upload failed");return nullptr;
    }
    return window.release();
  }catch(const std::bad_alloc&){reject(reason,"resident Window host allocation failed");return nullptr;}
}
void resident_destroy(void* opaque) noexcept {delete static_cast<ResidentWindow*>(opaque);}
std::int32_t resident_launch(void* opaque,const ResidentRoutedLaunchV1* call) noexcept {
  constexpr auto invalid=static_cast<int>(KernelStatusV1::invalid_launch);
  constexpr auto failure=static_cast<int>(KernelStatusV1::launch_failure);
  const auto* window=static_cast<const ResidentWindow*>(opaque);
  const auto* r=call?call->arguments:nullptr;
  if(!window || !r || !r->inputs || !r->outputs || r->tokens!=1 || reinterpret_cast<std::uintptr_t>(r->stream)<=2)return invalid;
  if(!node_contract(r->descriptor,&window->domain,nullptr,1024))return static_cast<int>(KernelStatusV1::incompatible_descriptor);
  // Node identity is owned by PackageRuntime's Window. No borrowed create-time
  // descriptor or string is retained here; this module rechecks fixed layout.
  const void* pointers[]{r->inputs[0],r->inputs[1],r->inputs[2],r->outputs[0],r->workspace,call->device_status};
  const std::size_t sizes[]{4096*1024,32*1024,32*1024,4096*1024,batch_work.bytes,4};
  for(unsigned i=0;i<6;++i){
    const auto address=reinterpret_cast<std::uintptr_t>(pointers[i]);
    if(!bounded_pointer(pointers[i],sizes[i],i==5?4:i==4?256:16))return invalid;
    for(unsigned j=0;j<i;++j)if(overlap(address,sizes[i],reinterpret_cast<std::uintptr_t>(pointers[j]),sizes[j]))return invalid;
    if(overlap(address,sizes[i],window->image,resident_image_bytes) ||
       overlap(address,sizes[i],reinterpret_cast<std::uintptr_t>(window->page_table),window->page_count*sizeof(DevicePageEntry)))return invalid;
    for(const auto& b:window->expected)if(overlap(address,sizes[i],b.address,block_bytes))return invalid;
  }
  CUcontext current{};
  if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=window->native->activation.expected_context)return failure;
  constexpr e::IndirectWorkspace w;
  const auto stream=static_cast<CUstream>(r->stream);const auto base=reinterpret_cast<std::uintptr_t>(r->workspace);
  CUdeviceptr a1=base+w.a1,sf1=base+w.sf1,indices=base+w.indices,gate=base+w.gate_up;
  CUdeviceptr a2=base+w.a2,sf2=base+w.sf2,route_rows=base+w.route_rows;
  const e::GemmArtifact* artifacts[]{&e::resident_w13,&e::resident_w2};
  CUtensorMap maps[2][3]{};const CUdeviceptr storage[2][3]{{a1,sf1,gate},{a2,sf2,route_rows}};
  constexpr unsigned index[]{0,2,4};
  constexpr CUtensorMapDataType types[]{CU_TENSOR_MAP_DATA_TYPE_UINT8,CU_TENSOR_MAP_DATA_TYPE_INT32,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16};
  for(unsigned g=0;g<2;++g)for(unsigned i=0;i<3;++i){
    auto recipe=artifacts[g]->tma[index[i]];
    if(i==1){recipe.dimensions[0]=512;recipe.outer_stride_bytes=2048;}else recipe.dimensions[1]=512;
    if(!encode(maps[g][i],recipe,reinterpret_cast<void*>(storage[g][i]),types[i]))return failure;
  }
  // Smaller-M tiles intentionally leave part of each64-row output slot unused.
  // Their authenticated artifact requests full clearing to retain +0 padding.
  if constexpr(MIRAGE_QWEN3_RESIDENT_FULL_CLEAR){
    if(cuMemsetD8Async(base,0,w.bytes,stream)!=CUDA_SUCCESS)return failure;
  }else{
    // Neither span includes caller status; every remaining output is overwritten.
    if(cuMemsetD8Async(a1,0,w.indices-w.a1,stream)!=CUDA_SUCCESS ||
       cuMemsetD8Async(a2,0,w.route_rows-w.a2,stream)!=CUDA_SUCCESS)return failure;
  }
  CUdeviceptr hidden=reinterpret_cast<std::uintptr_t>(r->inputs[0]),gpu_ids=reinterpret_cast<std::uintptr_t>(r->inputs[1]);
  CUdeviceptr weights=reinterpret_cast<std::uintptr_t>(r->inputs[2]),status=reinterpret_cast<std::uintptr_t>(call->device_status);
  CUdeviceptr pages=reinterpret_cast<std::uintptr_t>(window->page_table),expected=window->image+resident_metadata_offset;
  std::uint64_t page_count=window->page_count;unsigned rows=512,local_rows=64;
  void* validation_args[]{&gpu_ids,&weights,&pages,&page_count,&expected,&indices,&status};
  if(cuLaunchKernel(window->native->glue[0],1,1,1,256,1,1,0,stream,validation_args,nullptr)!=CUDA_SUCCESS)return failure;
  void* quant_args[]{&hidden,&a1,&sf1,&rows,&status};
  if(cuLaunchKernel(window->native->glue[1],4,8,1,128,1,1,0,stream,quant_args,nullptr)!=CUDA_SUCCESS)return failure;
  CUdeviceptr unused{};
  auto gemm=[&](unsigned g,CUdeviceptr output) noexcept {
    unsigned n=artifacts[g]->n,k=artifacts[g]->k,stride=n,zero=0;
#if MIRAGE_QWEN3_RESIDENT_AFFINE
    // Driver copies this immutable pair into parameter space synchronously.
    // It is not an asynchronously borrowed host pointer array or a GPU table.
    void* weight_maps=const_cast<AffineMaps*>(&window->maps[g]);
#else
    CUdeviceptr table=window->image+g*resident_data::projection_map_bytes;
    void* weight_maps=&table;
#endif
    void* args[]{&output,&unused,&unused,&unused,&indices,&unused,&unused,&rows,&n,&k,&stride,&zero,&zero,
                &maps[g][0],weight_maps,&maps[g][1],&maps[g][2],&status};
    return cuLaunchKernel(window->native->gemm[g],48,1,1,artifacts[g]->threads,1,1,artifacts[g]->smem_bytes,stream,args,nullptr)==CUDA_SUCCESS;
  };
  if(!gemm(0,gate))return failure;
  void* act_args[]{&gate,&a2,&sf2,&rows,&status};
  if(cuLaunchKernel(window->native->glue[2],8,1,1,256,1,1,0,stream,act_args,nullptr)!=CUDA_SUCCESS)return failure;
  if(!gemm(1,route_rows))return failure;
  CUdeviceptr output=reinterpret_cast<std::uintptr_t>(r->outputs[0]);
  void* reduce_args[]{&route_rows,&weights,&output,&local_rows,&status};
  return cuLaunchKernel(window->native->glue[3],8,1,1,256,1,1,0,stream,reduce_args,nullptr)==CUDA_SUCCESS?0:failure;
}
#endif
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
// Called after the public or Owner entry's descriptor/capability/range checks.
// Driver copies the entire by-value package at launch; no async host borrow.
struct IndirectMaps { CUtensorMap b[8],sfb[8]; };
static_assert(sizeof(IndirectMaps)==2048 && offsetof(IndirectMaps,sfb)==1024 && alignof(IndirectMaps)==128);
std::int32_t launch_indirect_rows(const Instance& instance,const RoutedOwnerSubsetLaunch& r,
                                 const std::array<std::uint32_t,8>& route_ids,
                                 RoutedOwnerRows& result) noexcept {
  constexpr auto failure=static_cast<int>(KernelStatusV1::launch_failure);
  constexpr e::IndirectWorkspace w;
  const auto stream=static_cast<CUstream>(r.stream);
  const CUdeviceptr base=reinterpret_cast<std::uintptr_t>(r.workspace);
  CUdeviceptr a1=base+w.a1,sf1=base+w.sf1,indices=base+w.indices,gate=base+w.gate_up;
  CUdeviceptr a2=base+w.a2,sf2=base+w.sf2,route_rows=base+w.route_rows;
  const e::GemmArtifact* artifacts[]{&e::indirect_w13,&e::indirect_w2};
  CUtensorMap common[2][3]{}; IndirectMaps blocks[2]{};
  const CUdeviceptr shared[2][3]{{a1,sf1,gate},{a2,sf2,route_rows}};
  constexpr unsigned map_index[]{0,2,4};
  constexpr CUtensorMapDataType types[]{CU_TENSOR_MAP_DATA_TYPE_UINT8,CU_TENSOR_MAP_DATA_TYPE_INT32,
                                       CU_TENSOR_MAP_DATA_TYPE_BFLOAT16};
  // Complete every descriptor before the first enqueue, including the final
  // route's W2/SFB. Failure leaves the caller's stream and scratch untouched.
  for(unsigned g=0;g<2;++g){
    for(unsigned i=0;i<3;++i){
      auto recipe=artifacts[g]->tma[map_index[i]];
      if(i==1){recipe.dimensions[0]=w.rows;recipe.outer_stride_bytes=w.rows*4;}
      else recipe.dimensions[1]=w.rows;
      if(!encode(common[g][i],recipe,reinterpret_cast<void*>(shared[g][i]),types[i]))return failure;
    }
    for(unsigned ordinal=0;ordinal<r.route_count;++ordinal){
      const auto block=reinterpret_cast<std::uintptr_t>(r.routes[ordinal].device_block);
      if(!encode(blocks[g].b[ordinal],artifacts[g]->tma[1],
                 reinterpret_cast<void*>(block+(g?3170304:0)),CU_TENSOR_MAP_DATA_TYPE_UINT8) ||
         !encode(blocks[g].sfb[ordinal],artifacts[g]->tma[3],
                 reinterpret_cast<void*>(block+(g?4743168:3145728)),CU_TENSOR_MAP_DATA_TYPE_INT32))return failure;
    }
    // The unchanged kernel prefetches all eight descriptor pairs even when its
    // dynamic M schedules fewer tiles. Fill unused parameter slots with a real
    // selected capability; this neither acquires nor executes another Expert.
    for(unsigned ordinal=static_cast<unsigned>(r.route_count);ordinal<8;++ordinal){
      blocks[g].b[ordinal]=blocks[g].b[0];blocks[g].sfb[ordinal]=blocks[g].sfb[0];
    }
  }
  if(cuMemsetD8Async(base,0,w.bytes,stream)!=CUDA_SUCCESS)return failure;
  CUdeviceptr hidden=reinterpret_cast<std::uintptr_t>(r.hidden);
  CUdeviceptr gpu_ids=reinterpret_cast<std::uintptr_t>(r.local_ids);
  CUdeviceptr weights=reinterpret_cast<std::uintptr_t>(r.validation_weights);
  unsigned rows=w.rows,active_m=static_cast<unsigned>(r.route_count)*w.local_rows;
  auto expected_ids=route_ids;
  void* quant_args[]{&hidden,&a1,&sf1,&indices,&rows,&gpu_ids,&expected_ids,&weights};
  if(cuLaunchKernel(instance.indirect_glue[0],4,static_cast<unsigned>(r.route_count),1,128,1,1,0,stream,quant_args,nullptr)!=CUDA_SUCCESS)return failure;
  CUdeviceptr unused{};
  auto gemm=[&](unsigned g,CUdeviceptr output) noexcept {
    unsigned n=artifacts[g]->n,k=artifacts[g]->k,stride=n,zero=0;
    // Only scheduler M changes. Common TMA maps and both glue kernels retain
    // physical512 rows, including the column-major SFA stride of2048 bytes.
    void* args[]{&output,&unused,&unused,&unused,&indices,&unused,&unused,&active_m,&n,&k,&stride,&zero,&zero,
                &common[g][0],&blocks[g],&common[g][1],&common[g][2]};
    return cuLaunchKernel(instance.indirect_gemm[g],48,1,1,384,1,1,artifacts[g]->smem_bytes,
                          stream,args,nullptr)==CUDA_SUCCESS;
  };
  if(!gemm(0,gate))return failure;
  void* act_args[]{&gate,&a2,&sf2,&rows};
  if(cuLaunchKernel(instance.indirect_glue[1],static_cast<unsigned>(r.route_count),1,1,256,1,1,0,stream,act_args,nullptr)!=CUDA_SUCCESS)return failure;
  if(!gemm(1,route_rows))return failure;
  result={reinterpret_cast<const void*>(route_rows),r.route_count,4096,w.local_rows*4096};
  return static_cast<int>(KernelStatusV1::success);
}
std::int32_t launch_indirect(const Instance& instance,const RoutedExpertLaunchV1& r,
                             const std::array<std::uint32_t,8>& route_ids) noexcept {
  const RoutedOwnerSubsetLaunch subset{r.descriptor,r.domain,r.routes,r.route_count,
    r.inputs[0],r.inputs[1],r.inputs[2],r.workspace,r.workspace_bytes,r.stream};
  RoutedOwnerRows rows{};
  const auto status=launch_indirect_rows(instance,subset,route_ids,rows);
  if(status!=static_cast<int>(KernelStatusV1::success))return status;
  const auto stream=static_cast<CUstream>(r.stream);
  CUdeviceptr route_rows=reinterpret_cast<std::uintptr_t>(rows.data);
  CUdeviceptr weights=reinterpret_cast<std::uintptr_t>(r.inputs[2]);
  CUdeviceptr output=reinterpret_cast<std::uintptr_t>(r.outputs[0]);
  unsigned local_rows=e::IndirectWorkspace::local_rows;
  void* reduce_args[]{&route_rows,&weights,&output,&local_rows};
  return cuLaunchKernel(instance.glue[2],8,1,1,256,1,1,0,stream,reduce_args,nullptr)==CUDA_SUCCESS
      ?static_cast<int>(KernelStatusV1::success):static_cast<int>(KernelStatusV1::launch_failure);
}
#endif
std::int32_t launch_m1(void* opaque,const RoutedExpertLaunchV1* r) noexcept {
  constexpr std::int32_t invalid=static_cast<int>(KernelStatusV1::invalid_launch);
  constexpr std::int32_t failure=static_cast<int>(KernelStatusV1::launch_failure);
  const auto* instance=static_cast<const Instance*>(opaque);
  if(!instance || !r)return invalid;
  if(!node_contract(r->descriptor,r->domain,nullptr,instance->capacity))return static_cast<int>(KernelStatusV1::incompatible_descriptor);
  if(r->tokens!=1 || r->route_count!=8 || !r->routes || !r->inputs || !r->outputs ||
     r->workspace_bytes!=workspace_for(instance->capacity) || reinterpret_cast<std::uintptr_t>(r->stream)<=2)return invalid;
  // All actual weight capabilities remain pinned by PackageRuntime. Validate
  // this call's keys/generations/ranges; the authoritative page-table comparison
  // happens in PackageRuntime, not through fabricated Plugin-owned metadata.
  std::array<const void*,13> pointers{r->inputs[0],r->inputs[1],r->inputs[2],r->outputs[0],r->workspace};
  std::array<std::size_t,13> sizes{4096*instance->capacity,32*instance->capacity,32*instance->capacity,
    4096*instance->capacity,workspace_for(instance->capacity)};
  std::array<std::uint32_t,8> route_ids{};
  for(std::size_t i=0;i<8;++i){
    const auto& b=r->routes[i];
    if(b.layer_id!=r->domain->layer_id || b.expert_id>=128 || !b.expected_generation ||
       b.block_bytes!=block_bytes)return invalid;
    for(std::size_t j=0;j<i;++j)
      if(b.expert_id==r->routes[j].expert_id || b.page_index==r->routes[j].page_index)return invalid;
    route_ids[i]=b.expert_id;pointers[5+i]=b.device_block;sizes[5+i]=block_bytes;
  }
  for(std::size_t i=0;i<pointers.size();++i){
    const auto p=reinterpret_cast<std::uintptr_t>(pointers[i]);
    const std::size_t alignment=i>=5?4096:i==4?256:16;
    if(!p || p%alignment || p>std::numeric_limits<std::uintptr_t>::max()-sizes[i])return invalid;
    for(std::size_t j=0;j<i;++j){
      const auto q=reinterpret_cast<std::uintptr_t>(pointers[j]);
      if(p<q+sizes[j] && q<p+sizes[i])return invalid;
    }
  }
  CUcontext current{};
  if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=instance->activation.expected_context)return failure;
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
  if(instance->capacity==1024)return launch_indirect(*instance,*r,route_ids);
#endif
  CUdeviceptr base=reinterpret_cast<std::uintptr_t>(r->workspace);
  CUdeviceptr a1=base+work.a1,sf1=base+work.sf1,indices=base+work.indices;
  CUdeviceptr gate=base+work.gate_up,a2=base+work.a2,sf2=base+work.sf2,rows=base+work.route_rows;
  CUtensorMap maps[8][2][5]{};
  constexpr CUtensorMapDataType types[]{CU_TENSOR_MAP_DATA_TYPE_UINT8,CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_DATA_TYPE_INT32,CU_TENSOR_MAP_DATA_TYPE_INT32,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16};
  for(std::size_t route=0;route<8;++route){
    const auto block=reinterpret_cast<std::uintptr_t>(r->routes[route].device_block);
    const CUdeviceptr operands[2][5]{{a1,block,sf1,block+3145728,gate},
      {a2,block+3170304,sf2,block+4743168,rows+route*work.rows*4096}};
    for(std::size_t g=0;g<2;++g)for(std::size_t i=0;i<5;++i)
      if(!encode(maps[route][g][i],gemms[g]->tma[i],reinterpret_cast<void*>(operands[g][i]),types[i]))return failure;
  }
  const auto stream=static_cast<CUstream>(r->stream);
  if(cuMemsetD8Async(base,0,work.bytes,stream)!=CUDA_SUCCESS)return failure;
  CUdeviceptr hidden=reinterpret_cast<std::uintptr_t>(r->inputs[0]);
  CUdeviceptr ids_pointer=reinterpret_cast<std::uintptr_t>(r->inputs[1]);
  CUdeviceptr weights=reinterpret_cast<std::uintptr_t>(r->inputs[2]);
  std::uint32_t local_rows=static_cast<std::uint32_t>(work.rows);
  void* quant_args[]{&hidden,&a1,&sf1,&indices,&local_rows,&ids_pointer,&route_ids,&weights};
  if(cuLaunchKernel(instance->glue[0],4,1,1,128,1,1,0,stream,quant_args,nullptr)!=CUDA_SUCCESS)return failure;
  CUdeviceptr unused{};
  auto gemm=[&](std::size_t ordinal,std::size_t which,CUdeviceptr output) noexcept {
    const auto& a=*gemms[which];
    std::uint32_t m=local_rows,n=a.n,k=a.k,stride_m=a.n,stride_n=0,stride_batch=0;
    void* args[]{&output,&unused,&unused,&unused,&indices,&unused,&unused,
      &m,&n,&k,&stride_m,&stride_n,&stride_batch,
      &maps[ordinal][which][0],&maps[ordinal][which][1],&maps[ordinal][which][2],
      &maps[ordinal][which][3],&maps[ordinal][which][4]};
    return cuLaunchKernel(instance->gemm[which],48,1,1,384,1,1,a.smem_bytes,stream,args,nullptr)==CUDA_SUCCESS;
  };
  for(std::size_t ordinal=0;ordinal<8;++ordinal){
    if(!gemm(ordinal,0,gate))return failure;
    void* args[]{&gate,&a2,&sf2,&local_rows};
    if(cuLaunchKernel(instance->glue[1],1,1,1,256,1,1,0,stream,args,nullptr)!=CUDA_SUCCESS)return failure;
    if(!gemm(ordinal,1,rows+ordinal*work.rows*4096))return failure;
  }
  CUdeviceptr output=reinterpret_cast<std::uintptr_t>(r->outputs[0]);
  void* reduce_args[]{&rows,&weights,&output,&local_rows};
  if(cuLaunchKernel(instance->glue[2],8,1,1,256,1,1,0,stream,reduce_args,nullptr)!=CUDA_SUCCESS)return failure;
  return static_cast<int>(KernelStatusV1::success);
}
struct BatchRouting {
  std::array<unsigned,128> counts{},first{},unique{},starts{};
  std::array<std::uint16_t,8192> route_map{};
  unsigned unique_count{};
};
// Both callers validate finite token/count bounds before entering. A null
// ordinal pointer is internal-only: the public launch supplies every T*8 row.
bool group_batch_routes(const RoutedOwnerBatchLaunch& r,BatchRouting& routing) noexcept {
  auto& counts=routing.counts;auto& first=routing.first;auto& unique=routing.unique;
  auto& starts=routing.starts;auto& route_map=routing.route_map;auto& unique_count=routing.unique_count;
  std::array<unsigned,128> cursor{},seen_token{};
  for(unsigned i=0;i<r.route_count;++i){
    const auto ordinal=r.ordinals?r.ordinals[i]:i;
    if(ordinal>=r.tokens*8 || (r.ordinals && i && ordinal<=r.ordinals[i-1]))return false;
    const auto& b=r.routes[i];
    if(b.expert_id>=128 || b.layer_id!=r.domain->layer_id || !b.expected_generation || b.block_bytes!=block_bytes)return false;
    const auto token=ordinal/8+1;
    if(seen_token[b.expert_id]==token)return false;
    seen_token[b.expert_id]=token;
    if(counts[b.expert_id]++==0){first[b.expert_id]=i;unique[unique_count++]=b.expert_id;}
    else {
      const auto& original=r.routes[first[b.expert_id]];
      if(original.page_index!=b.page_index || original.expected_generation!=b.expected_generation ||
         original.device_block!=b.device_block || original.block_bytes!=b.block_bytes)return false;
    }
    if(counts[b.expert_id]>r.tokens)return false;
  }
  unsigned position=0;
  for(unsigned u=0;u<unique_count;++u){
    const auto eid=unique[u];starts[eid]=position;cursor[eid]=position;position+=counts[eid];
  }
  for(unsigned i=0;i<r.route_count;++i)route_map[cursor[r.routes[i].expert_id]++]=static_cast<std::uint16_t>(i);
  return true;
}
std::int32_t launch_batch_rows(const Instance& instance,const RoutedOwnerBatchLaunch& r,
                               const BatchRouting& routing,RoutedOwnerRows& result) noexcept {
  constexpr auto failure=static_cast<int>(KernelStatusV1::launch_failure);
  const auto& counts=routing.counts;const auto& first=routing.first;const auto& unique=routing.unique;
  const auto& starts=routing.starts;const auto& route_map=routing.route_map;
  CUcontext current{};
  if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=instance.activation.expected_context)return failure;
  const auto stream=static_cast<CUstream>(r.stream);
  CUdeviceptr base=reinterpret_cast<std::uintptr_t>(r.workspace);
  CUdeviceptr quant=base+batch_work.quant,quant_sf=base+batch_work.quant_sf;
  CUdeviceptr a1=base+batch_work.a1,sf1=base+batch_work.sf1,indices=base+batch_work.indices;
  CUdeviceptr gate=base+batch_work.gate_up,a2=base+batch_work.a2,sf2=base+batch_work.sf2;
  CUdeviceptr expert_out=base+batch_work.expert_output,route_rows=base+batch_work.route_rows;
  CUdeviceptr hidden=reinterpret_cast<std::uintptr_t>(r.hidden);
  CUdeviceptr gpu_ids=reinterpret_cast<std::uintptr_t>(r.ids);
  unsigned tokens=static_cast<unsigned>(r.tokens),capacity=1024;
  if(cuMemsetD8Async(base,0,batch_work.bytes,stream)!=CUDA_SUCCESS)return failure;
  void* quant_args[]{&hidden,&quant,&quant_sf,&capacity};
  if(cuLaunchKernel(instance.batch[0],4,tokens,1,128,1,1,0,stream,quant_args,nullptr)!=CUDA_SUCCESS)return failure;
  constexpr CUtensorMapDataType types[]{CU_TENSOR_MAP_DATA_TYPE_UINT8,CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_DATA_TYPE_INT32,CU_TENSOR_MAP_DATA_TYPE_INT32,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16};
  CUdeviceptr unused{};
  for(unsigned u=0;u<routing.unique_count;++u){
    unsigned eid=unique[u],valid=counts[eid],padded=(valid+63)/64*64;
    e::BatchOrdinals ordinals{};
    for(unsigned row=0;row<valid;++row){
      const auto local=route_map[starts[eid]+row];
      ordinals.values[row]=r.ordinals?static_cast<std::uint16_t>(r.ordinals[local]):local;
    }
    const auto block=reinterpret_cast<std::uintptr_t>(r.routes[first[eid]].device_block);
    const CUdeviceptr operands[2][5]{{a1,block,sf1,block+3145728,gate},
      {a2,block+3170304,sf2,block+4743168,expert_out}};
    CUtensorMap maps[2][5]{};
    for(unsigned g=0;g<2;++g)for(unsigned i=0;i<5;++i){
      auto recipe=gemms[g]->tma[i];
      if(i==0 || i==4)recipe.dimensions[1]=padded;
      if(i==2){recipe.dimensions[0]=padded;recipe.outer_stride_bytes=padded*4;}
      if(!encode(maps[g][i],recipe,reinterpret_cast<void*>(operands[g][i]),types[i]))return failure;
    }
    void* gather_args[]{&quant,&quant_sf,&a1,&sf1,&indices,&gpu_ids,&eid,&valid,&padded,&capacity,&tokens,&ordinals};
    if(cuLaunchKernel(instance.batch[1],padded,1,1,256,1,1,0,stream,gather_args,nullptr)!=CUDA_SUCCESS)return failure;
    auto gemm=[&](unsigned g,CUdeviceptr output) noexcept {
      unsigned n=gemms[g]->n,k=gemms[g]->k,stride=n,zero=0;
      void* args[]{&output,&unused,&unused,&unused,&indices,&unused,&unused,&padded,&n,&k,&stride,&zero,&zero,
        &maps[g][0],&maps[g][1],&maps[g][2],&maps[g][3],&maps[g][4]};
      return cuLaunchKernel(instance.gemm[g],48,1,1,384,1,1,gemms[g]->smem_bytes,stream,args,nullptr)==CUDA_SUCCESS;
    };
    if(!gemm(0,gate))return failure;
    void* act_args[]{&gate,&a2,&sf2,&valid,&padded};
    if(cuLaunchKernel(instance.batch[2],padded,1,1,256,1,1,0,stream,act_args,nullptr)!=CUDA_SUCCESS)return failure;
    if(!gemm(1,expert_out))return failure;
    // gather's by-value ordinals were copied synchronously by the Driver.
    // The same scatter kernel now writes compact selected-route positions;
    // public full-route calls retain their identical original ordinals.
    if(r.ordinals)for(unsigned row=0;row<valid;++row)ordinals.values[row]=route_map[starts[eid]+row];
    void* scatter_args[]{&expert_out,&route_rows,&valid,&ordinals};
    if(cuLaunchKernel(instance.batch[3],8,valid,1,256,1,1,0,stream,scatter_args,nullptr)!=CUDA_SUCCESS)return failure;
  }
  result={reinterpret_cast<const void*>(route_rows),r.route_count,4096,4096};
  return static_cast<int>(KernelStatusV1::success);
}
std::int32_t launch_batch(const Instance& instance,const RoutedExpertLaunchV1* r) noexcept {
  constexpr auto invalid=static_cast<int>(KernelStatusV1::invalid_launch);
  constexpr auto failure=static_cast<int>(KernelStatusV1::launch_failure);
  if(!node_contract(r->descriptor,r->domain,nullptr,instance.capacity))
    return static_cast<int>(KernelStatusV1::incompatible_descriptor);
  if(instance.capacity!=1024 || r->tokens<2 || r->tokens>1024 || r->route_count!=r->tokens*8 ||
     !r->routes || !r->inputs || !r->outputs || r->workspace_bytes!=batch_work.bytes ||
     reinterpret_cast<std::uintptr_t>(r->stream)<=2)return invalid;
  const RoutedOwnerBatchLaunch batch{r->descriptor,r->domain,r->routes,nullptr,r->route_count,r->tokens,
    r->inputs[0],r->inputs[1],r->workspace,r->workspace_bytes,r->stream};
  BatchRouting routing{};
  if(!group_batch_routes(batch,routing))return invalid;
  std::array<const void*,133> pointers{r->inputs[0],r->inputs[1],r->inputs[2],r->outputs[0],r->workspace};
  std::array<std::size_t,133> sizes{4096*1024,32*1024,32*1024,4096*1024,batch_work.bytes};
  for(unsigned u=0;u<routing.unique_count;++u){
    const auto& b=r->routes[routing.first[routing.unique[u]]];pointers[5+u]=b.device_block;sizes[5+u]=block_bytes;
    for(unsigned j=0;j<u;++j)if(b.page_index==r->routes[routing.first[routing.unique[j]]].page_index)return invalid;
  }
  for(unsigned i=0;i<5+routing.unique_count;++i){
    const auto address=reinterpret_cast<std::uintptr_t>(pointers[i]);
    const unsigned alignment=i>=5?4096:i==4?256:16;
    if(!address || address%alignment || address>std::numeric_limits<std::uintptr_t>::max()-sizes[i])return invalid;
    for(unsigned j=0;j<i;++j){
      const auto other=reinterpret_cast<std::uintptr_t>(pointers[j]);
      if(address<other+sizes[j] && other<address+sizes[i])return invalid;
    }
  }
  RoutedOwnerRows rows{};
  const auto status=launch_batch_rows(instance,batch,routing,rows);
  if(status!=static_cast<int>(KernelStatusV1::success))return status;
  const auto stream=static_cast<CUstream>(r->stream);
  CUdeviceptr route_rows=reinterpret_cast<std::uintptr_t>(rows.data);
  CUdeviceptr weights=reinterpret_cast<std::uintptr_t>(r->inputs[2]);
  unsigned tokens=static_cast<unsigned>(r->tokens);
  CUdeviceptr output=reinterpret_cast<std::uintptr_t>(r->outputs[0]);
  void* reduce_args[]{&route_rows,&weights,&output};
  if(cuLaunchKernel(instance.batch[4],8,tokens,1,256,1,1,0,stream,reduce_args,nullptr)!=CUDA_SUCCESS)return failure;
  return static_cast<int>(KernelStatusV1::success);
}
std::int32_t launch(void* opaque,const RoutedExpertLaunchV1* r) noexcept {
  if(!opaque || !r)return static_cast<int>(KernelStatusV1::invalid_launch);
  return r->tokens==1?launch_m1(opaque,r):launch_batch(*static_cast<const Instance*>(opaque),r);
}
} // namespace
const RoutedExpertKernelPluginV1& routed_plugin() noexcept {
  static const RoutedExpertKernelPluginV1 p{kernel_plugin_abi_v1,"mirage.qwen3_moe.routed.grouped_aot.v1",
    ids,1,&validate_package,&create,&destroy,&validate_node,&launch
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
    ,{&resident_bound,&resident_create,&resident_destroy,&resident_launch,true}
#endif
  };
  return p;
}
std::size_t routed_workspace_bytes() noexcept {return work.bytes;}
std::size_t routed_batch_workspace_bytes() noexcept {return batch_work.bytes;}
KernelStatusV1 launch_routed_owner_subset(
    void* opaque,const RoutedOwnerSubsetLaunch& r,RoutedOwnerRows& rows) noexcept {
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
  const auto* instance=static_cast<const Instance*>(opaque);
  if(!instance)return KernelStatusV1::invalid_launch;
  if(instance->capacity!=1024 || !node_contract(r.descriptor,r.domain,nullptr,1024))
    return KernelStatusV1::incompatible_descriptor;
  if(!r.routes || r.route_count==0 || r.route_count>8 || r.workspace_bytes!=batch_work.bytes ||
     reinterpret_cast<std::uintptr_t>(r.stream)<=2)return KernelStatusV1::invalid_launch;
  std::array<const void*,12> pointers{r.hidden,r.local_ids,r.validation_weights,r.workspace};
  std::array<std::size_t,12> sizes{4096,32,32,batch_work.bytes};
  std::array<std::uint32_t,8> route_ids{};
  for(std::size_t i=0;i<r.route_count;++i){
    const auto& b=r.routes[i];
    if(b.layer_id!=r.domain->layer_id || b.expert_id>=128 || !b.expected_generation || b.block_bytes!=block_bytes)
      return KernelStatusV1::invalid_launch;
    for(std::size_t j=0;j<i;++j)
      if(b.expert_id==r.routes[j].expert_id || b.page_index==r.routes[j].page_index)return KernelStatusV1::invalid_launch;
    route_ids[i]=b.expert_id;pointers[4+i]=b.device_block;sizes[4+i]=block_bytes;
  }
  // The Owner constructs bindings only from its held actual Lease. As with the
  // ordinary Plugin entry, this does not invent a replacement Page Table.
  for(std::size_t i=0;i<4+r.route_count;++i){
    const auto address=reinterpret_cast<std::uintptr_t>(pointers[i]);
    const std::size_t alignment=i>=4?4096:i==3?256:16;
    if(!address || address%alignment || address>std::numeric_limits<std::uintptr_t>::max()-sizes[i])
      return KernelStatusV1::invalid_launch;
    for(std::size_t j=0;j<i;++j){
      const auto other=reinterpret_cast<std::uintptr_t>(pointers[j]);
      if(address<other+sizes[j] && other<address+sizes[i])return KernelStatusV1::invalid_launch;
    }
  }
  CUcontext current{};
  if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=instance->activation.expected_context)
    return KernelStatusV1::launch_failure;
  return static_cast<KernelStatusV1>(launch_indirect_rows(*instance,r,route_ids,rows));
#else
  (void)opaque;(void)r;(void)rows;
  return KernelStatusV1::incompatible_descriptor;
#endif
}
KernelStatusV1 reduce_routed_owner_rows(
    void* opaque,const void* rows,std::size_t rows_bytes,const void* weights,std::size_t weights_bytes,
    void* output,std::size_t output_bytes,void* stream,std::size_t tokens) noexcept {
  const auto* instance=static_cast<const Instance*>(opaque);
  if(!instance)return KernelStatusV1::invalid_launch;
  if(instance->capacity!=1024)return KernelStatusV1::incompatible_descriptor;
  if(tokens==0 || tokens>1024)return KernelStatusV1::invalid_launch;
#ifndef MIRAGE_QWEN3_INDIRECT_DECODE
  if(tokens==1)return KernelStatusV1::incompatible_descriptor;
#endif
  if(rows_bytes!=tokens*32768 || weights_bytes!=tokens*32 || output_bytes!=tokens*4096 ||
     reinterpret_cast<std::uintptr_t>(stream)<=2)return KernelStatusV1::invalid_launch;
  const void* pointers[]{rows,weights,output};
  const std::size_t sizes[]{rows_bytes,weights_bytes,output_bytes};
  for(unsigned i=0;i<3;++i){
    const auto address=reinterpret_cast<std::uintptr_t>(pointers[i]);
    if(!address || address%16 || address>std::numeric_limits<std::uintptr_t>::max()-sizes[i])
      return KernelStatusV1::invalid_launch;
    for(unsigned j=0;j<i;++j){
      const auto other=reinterpret_cast<std::uintptr_t>(pointers[j]);
      if(address<other+sizes[j] && other<address+sizes[i])return KernelStatusV1::invalid_launch;
    }
  }
  CUcontext current{};
  if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=instance->activation.expected_context)
    return KernelStatusV1::launch_failure;
  CUdeviceptr route_rows=reinterpret_cast<std::uintptr_t>(rows),route_weights=reinterpret_cast<std::uintptr_t>(weights);
  CUdeviceptr result=reinterpret_cast<std::uintptr_t>(output);
  if(tokens>1){
    void* args[]{&route_rows,&route_weights,&result};
    return cuLaunchKernel(instance->batch[4],8,static_cast<unsigned>(tokens),1,256,1,1,0,
      static_cast<CUstream>(stream),args,nullptr)==CUDA_SUCCESS?KernelStatusV1::success:KernelStatusV1::launch_failure;
  }
  unsigned local_rows=1;
  void* args[]{&route_rows,&route_weights,&result,&local_rows};
  return cuLaunchKernel(instance->glue[2],8,1,1,256,1,1,0,static_cast<CUstream>(stream),args,nullptr)==CUDA_SUCCESS
    ?KernelStatusV1::success:KernelStatusV1::launch_failure;
}
KernelStatusV1 launch_routed_owner_batch(void* opaque,const RoutedOwnerBatchLaunch& r,RoutedOwnerRows& rows) noexcept {
  const auto* instance=static_cast<const Instance*>(opaque);
  if(!instance)return KernelStatusV1::invalid_launch;
  if(instance->capacity!=1024 || !node_contract(r.descriptor,r.domain,nullptr,1024))
    return KernelStatusV1::incompatible_descriptor;
  if(r.tokens<2 || r.tokens>1024 || !r.routes || !r.ordinals || !r.route_count || r.route_count>r.tokens*8 ||
     r.workspace_bytes!=batch_work.bytes || reinterpret_cast<std::uintptr_t>(r.stream)<=2)
    return KernelStatusV1::invalid_launch;
  BatchRouting routing{};
  if(!group_batch_routes(r,routing))return KernelStatusV1::invalid_launch;
  std::array<const void*,131> pointers{r.hidden,r.ids,r.workspace};
  std::array<std::size_t,131> sizes{4096*1024,32*1024,batch_work.bytes};
  for(unsigned u=0;u<routing.unique_count;++u){
    const auto& b=r.routes[routing.first[routing.unique[u]]];pointers[3+u]=b.device_block;sizes[3+u]=block_bytes;
    for(unsigned j=0;j<u;++j)if(b.page_index==r.routes[routing.first[routing.unique[j]]].page_index)
      return KernelStatusV1::invalid_launch;
  }
  for(unsigned i=0;i<3+routing.unique_count;++i){
    const auto address=reinterpret_cast<std::uintptr_t>(pointers[i]);
    const unsigned alignment=i>=3?4096:i==2?256:16;
    if(!address || address%alignment || address>std::numeric_limits<std::uintptr_t>::max()-sizes[i])
      return KernelStatusV1::invalid_launch;
    for(unsigned j=0;j<i;++j){
      const auto other=reinterpret_cast<std::uintptr_t>(pointers[j]);
      if(address<other+sizes[j] && other<address+sizes[i])return KernelStatusV1::invalid_launch;
    }
  }
  return static_cast<KernelStatusV1>(launch_batch_rows(*instance,r,routing,rows));
}
} // namespace mirage::backends::qwen3_moe_resident
