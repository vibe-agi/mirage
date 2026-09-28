// Host Plugin seam tests only. The fake Driver produces no numerical result.
#include "mirage/backends/glm_moe_dsa_resident/indexer_select_plugin.hpp"
#include <cuda.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <limits>
#include <exception>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

thread_local bool forbid_indexer_heap = false;
void* operator new(std::size_t bytes) {
  if (forbid_indexer_heap) throw std::bad_alloc();
  if (void* pointer = std::malloc(bytes == 0 ? 1 : bytes)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_indexer_heap) throw std::bad_alloc();
  void* pointer{};
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
  return ::operator new(bytes, alignment);
}
void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes, tag);
}
void* operator new(std::size_t bytes, std::align_val_t alignment, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes, alignment); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, std::align_val_t alignment, const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes, alignment, tag);
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete[](void* pointer, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t, const std::nothrow_t&) noexcept { std::free(pointer); }


namespace {
using namespace mirage;
using mirage::backends::glm_moe_dsa_resident::IndexerSelectActivationInput;
using mirage::backends::glm_moe_dsa_resident::indexer_select_plugin;

void require(bool condition, const char* message) {
  if (!condition) { std::cerr << message << '\n'; std::exit(1); }
}
void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }
struct Driver {
  struct Map {
    CUtensorMapDataType type{};
    unsigned rank{};
    void* pointer{};
    std::array<cuuint64_t,3> dimensions{},strides{};
    std::array<cuuint32_t,3> box{},element_strides{};
    CUtensorMapSwizzle swizzle{};
  };
  struct Event {
    int kind{}; // 0/1 = memset, 2 = scheduler, 3 = logits, 4 = TopK, 5/6 = metadata/canonicalize.
    CUdeviceptr destination{};
    unsigned value{};
    std::size_t count{};
    CUstream stream{};
    CUfunction function{};
    std::array<unsigned,3> grid{},block{};
    unsigned smem{};
    std::array<CUdeviceptr,5> pointers{};
    std::array<std::uint32_t,6> integers{};
    bool lens_2d{};
    std::array<CUtensorMap,4> maps{};
  };
  CUcontext context{address(0xc000)}, previous{};
  int major{12}, minor{1}, sms{48};
  int preparation_calls{}, fail_preparation{};
  int loads{}, lookups{}, owners{}, parameters{}, preloads{}, attributes{}, unloads{}, pushes{}, pops{};
  int wrong_owner{}, bad_offset{}, bad_size{}, fail_unload{};
  bool handle_on_failed_load{}, fail_current{}, fail_push{}, fail_pop{}, wrong_popped{}, null_load{}, null_function{};
  const std::weak_ptr<int>* owner_probe{};
  std::array<CUmodule,8> unloaded{};
  int map_calls{},fail_map{},event_calls{},fail_event{};
  std::array<Map,4> maps{};
  std::array<Event,8> events{};
  void clear_launch() { map_calls=fail_map=event_calls=fail_event=0; maps={}; events={}; }
  CUresult prepare() { return ++preparation_calls==fail_preparation ? 1 : CUDA_SUCCESS; }
};
thread_local Driver driver;
struct Node {
  RuntimeTensorDescriptorV1 inputs[3]{
      {"query", 4096, ScalarType::fp8_e4m3, 3, {1,32,128}, {4096,128,1}},
      {"weights", 128, ScalarType::fp32, 2, {1,32}, {32,1}},
      {"cache", 16896, ScalarType::uint8, 3, {2,64,132}, {8448,132,1}}};
  RuntimeTensorDescriptorV1 output{"selected",8192,ScalarType::int32,2,{1,2048},{2048,1}};
  ResidentNodeDescriptorV1 descriptor{"opaque.operation", "glm_moe_dsa.sparse_indexer_topk.v1", "sm_121",
      4608,256,inputs,3,&output,1,nullptr,0,nullptr,0};
  explicit Node(bool c2=false) {
    if (!c2) return;
    inputs[0]={"query",8192,ScalarType::fp8_e4m3,3,{2,32,128},{4096,128,1}};
    inputs[1]={"weights",256,ScalarType::fp32,2,{2,32},{32,1}};
    inputs[2]={"cache",278784,ScalarType::uint8,3,{33,64,132},{8448,132,1}};
    output={"selected",16384,ScalarType::int32,2,{2,2048},{2048,1}};
    descriptor.workspace_bytes=25344;
  }
};
struct Request {
  const void* inputs[3]{address(0x1000000),address(0x2000000),address(0x3000000)};
  void* outputs[1]{address(0x4000000)};
  ResidentLaunchV1 launch;
  explicit Request(const Node& node) : launch{&node.descriptor,inputs,outputs,nullptr,nullptr,
      address(0x10000000),1,7,0,address(0x50000000)} {}
};
std::int32_t run_without_heap(void* instance,const ResidentLaunchV1* request) {
  forbid_indexer_heap=true;
  const auto result=indexer_select_plugin().launch(instance,request);
  forbid_indexer_heap=false;
  return result;
}

void exact_descriptor_admission() {
  const auto& plugin = indexer_select_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              plugin.kernel_ids && plugin.validate &&
              std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.sparse_indexer_topk.v1") == 0,
          "selector must expose the original v1 Kernel ID");
  Node valid;
  Node valid_c2(true);
  const char* reason = "not cleared";
  require(plugin.validate(&valid.descriptor,&reason) && reason == nullptr, "exact descriptor rejected");
  require(plugin.validate(&valid_c2.descriptor,&reason) && reason == nullptr, "exact C2 descriptor rejected");
  require(!plugin.validate(nullptr,&reason) && reason, "null descriptor admitted");
  for (int field=0;field<11;++field) {
    Node node;
    switch(field) {
      case 0: node.descriptor.operation_id=""; break;
      case 1: node.descriptor.kernel_id="other"; break;
      case 2: node.descriptor.target_sm="sm_120"; break;
      case 3: node.descriptor.workspace_bytes=0; break;
      case 4: node.descriptor.workspace_alignment=128; break;
      case 5: node.descriptor.inputs=nullptr; break;
      case 6: node.descriptor.input_count=2; break;
      case 7: node.descriptor.outputs=nullptr; break;
      case 8: node.descriptor.output_count=2; break;
      case 9: node.descriptor.mutable_state_count=1; break;
      case 10: node.descriptor.resident_operand_count=1; break;
    }
    reason=nullptr;
    require(!plugin.validate(&node.descriptor,&reason) && reason, "changed node contract admitted");
  }
  for (int index=0;index<4;++index) {
    for (int field=0;field<12;++field) {
      Node node;
      auto& view=index==3 ? node.output : node.inputs[index];
      if(field==0) view.buffer_id=nullptr;
      else if(field==1) --view.bytes;
      else if(field==2) view.dtype=ScalarType::int64;
      else if(field==3) ++view.rank;
      else if(field<8) ++view.shape[field-4];
      else ++view.element_strides[field-8];
      require(!plugin.validate(&node.descriptor,nullptr), "changed tensor contract admitted");
    }
  }
}

void owned_preloaded_activation() {
  driver={};
  const auto& plugin=indexer_select_plugin();
  require(plugin.create && plugin.destroy,"selector activation callbacks are missing");
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor,&node.descriptor};
  auto owner=std::make_shared<int>(42);
  std::weak_ptr<int> weak=owner;
  driver.owner_probe=&weak;
  IndexerSelectActivationInput activation{driver.context,owner};
  const char* reason="not cleared";
  void* instance=plugin.create(&activation,nodes,2,&reason);
  require(instance && !reason && driver.loads==3 && driver.lookups==3 && driver.owners==3 &&
              driver.parameters==20 && driver.preloads==3 && driver.attributes==2,
          "create must own/preload the three original modules and validate every measured ABI");
  owner.reset(); activation.context_owner.reset();
  require(!weak.expired(),"instance failed to retain the actual context owner");
  driver.context=address(0xd000);
  plugin.destroy(instance);
  require(driver.unloads==3 && driver.unloaded[0]==address(3) && driver.unloaded[1]==address(2) &&
              driver.unloaded[2]==address(1) && driver.pushes==1 && driver.pops==1 &&
              driver.context==address(0xd000) && weak.expired(),
          "destroy must unload in the owned context, restore the caller context, then release owner");
  plugin.destroy(nullptr);
}

void native_chain_without_heap(std::uint64_t position=0, unsigned expected_context_length=1) {
  driver={};
  const auto& plugin=indexer_select_plugin();
  require(plugin.launch,"selector launch callback missing");
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  IndexerSelectActivationInput activation{driver.context,std::make_shared<int>(42)};
  auto* instance=plugin.create(&activation,nodes,1,nullptr);
  require(instance,"launch activation failed");
  Request request(node);
  request.launch.position=position;
  require(run_without_heap(instance,&request.launch)==0 && driver.map_calls==4 && driver.event_calls==8,
          "launch must prepare four maps then enqueue five initializations and three original kernels without heap");
  const auto& q=driver.maps[0]; const auto& kv=driver.maps[1];
  const auto& ks=driver.maps[2]; const auto& weights=driver.maps[3];
  require(q.type==CU_TENSOR_MAP_DATA_TYPE_UINT8 && q.rank==2 && q.pointer==request.inputs[0] &&
              q.dimensions==std::array<cuuint64_t,3>{128,32,0} &&
              q.strides==std::array<cuuint64_t,3>{128,0,0} && q.box==std::array<cuuint32_t,3>{128,32,0} &&
              q.swizzle==CU_TENSOR_MAP_SWIZZLE_128B,"Q TMA differs");
  require(kv.type==CU_TENSOR_MAP_DATA_TYPE_UINT8 && kv.rank==3 && kv.pointer==request.inputs[2] &&
              kv.dimensions==std::array<cuuint64_t,3>{128,64,2} &&
              kv.strides==std::array<cuuint64_t,3>{128,8448,0} && kv.box==std::array<cuuint32_t,3>{128,64,1} &&
              kv.swizzle==CU_TENSOR_MAP_SWIZZLE_128B,"packed two-page cache TMA differs");
  require(ks.type==CU_TENSOR_MAP_DATA_TYPE_FLOAT32 && ks.rank==2 && ks.pointer==address(0x3002000) &&
              ks.dimensions==std::array<cuuint64_t,3>{64,2,0} &&
              ks.strides==std::array<cuuint64_t,3>{8448,0,0} && ks.box==std::array<cuuint32_t,3>{64,1,0} &&
              ks.swizzle==CU_TENSOR_MAP_SWIZZLE_NONE,"page-trailing F32 scale TMA differs");
  require(weights.type==CU_TENSOR_MAP_DATA_TYPE_FLOAT32 && weights.rank==2 && weights.pointer==request.inputs[1] &&
              weights.dimensions==std::array<cuuint64_t,3>{32,1,0} &&
              weights.strides==std::array<cuuint64_t,3>{128,0,0} && weights.box==std::array<cuuint32_t,3>{32,1,0} &&
              weights.swizzle==CU_TENSOR_MAP_SWIZZLE_NONE,"adjusted weights TMA differs");
  for(const auto& map:driver.maps)
    for(unsigned axis=0;axis<map.rank;++axis) require(map.element_strides[axis]==1,"non-unit TMA element stride");
  constexpr CUdeviceptr destinations[]{0x10001198,0x1000119c,0x100011a0,0x4000000,0x10000400};
  const unsigned values[]{expected_context_length,0,1,255,0};
  constexpr std::size_t counts[]{1,1,1,8192,3088};
  for(unsigned index=0;index<5;++index) {
    const auto& event=driver.events[index];
    require(event.kind==(index<3?0:1) && event.destination==destinations[index] && event.value==values[index] &&
                event.count==counts[index],"initialization destination/value/complete footprint differs");
  }
  const auto& schedule=driver.events[5];
  require(schedule.kind==2 && schedule.function==address(0x101) && schedule.grid==std::array<unsigned,3>{1,1,1} &&
              schedule.block==std::array<unsigned,3>{32,1,1} && schedule.smem==128 && schedule.lens_2d &&
              schedule.integers==std::array<std::uint32_t,6>{1,1,1,0,0,0} &&
              schedule.pointers==std::array<CUdeviceptr,5>{0x10001198,0,0x10001010,0,0},"scheduler ABI differs");
  const auto& logits=driver.events[6];
  require(logits.kind==3 && logits.function==address(0x201) && logits.grid==std::array<unsigned,3>{48,1,1} &&
              logits.block==std::array<unsigned,3>{384,1,1} && logits.smem==68612 &&
              logits.integers==std::array<std::uint32_t,6>{1,256,2,0,0,0} &&
              logits.pointers==std::array<CUdeviceptr,5>{0x10001198,0x10000000,0x1000119c,0,0x10001010},
          "real logits ABI or scheduler-output wiring differs");
  for(unsigned index=0;index<4;++index)
    require(logits.maps[index].opaque[0]==0xa000+index+1 &&
                logits.maps[index].opaque[1]==reinterpret_cast<std::uintptr_t>(driver.maps[index].pointer),
            "logits must pass four whole BY-VALUE maps from this launch");
  const auto& topk=driver.events[7];
  require(topk.kind==4 && topk.function==address(0x301) && topk.grid==std::array<unsigned,3>{1,1,1} &&
              topk.block==std::array<unsigned,3>{1024,1,1} && topk.smem==35968 &&
              topk.pointers==std::array<CUdeviceptr,5>{0x10000000,0x4000000,0x10001198,0x10000400,0} &&
              topk.integers==std::array<std::uint32_t,6>{1,256,2048,256,1,128},
          "original TopK one-struct ABI must consume freshly computed logits and write the real output");
  for(const auto& event:driver.events) require(event.stream==request.launch.stream,"caller stream changed");
  require(driver.loads==3 && driver.preloads==3 && driver.attributes==2 && driver.pushes==0 && driver.pops==0,
          "launch performed native setup or changed context");
  plugin.destroy(instance);
}

void c2_native_chain_without_heap(std::uint32_t tokens,std::uint64_t position) {
  driver={};
  const auto& plugin=indexer_select_plugin();
  Node node(true);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  IndexerSelectActivationInput activation{driver.context,std::make_shared<int>(42)};
  auto* instance=plugin.create(&activation,nodes,1,nullptr);
  require(instance && driver.loads==5 && driver.lookups==6 && driver.owners==6 &&
              driver.parameters==38 && driver.preloads==6 && driver.attributes==3,
          "C2 activation did not preload its exact five-module/six-entry set");
  Request request(node);
  request.launch.tokens=tokens;
  request.launch.position=position;
  require(run_without_heap(instance,&request.launch)==0 && driver.map_calls==4 && driver.event_calls==7,
          "C2 launch did not enqueue its bounded seven-operation chain");
  const auto& q=driver.maps[0]; const auto& kv=driver.maps[1];
  const auto& ks=driver.maps[2]; const auto& weights=driver.maps[3];
  require(q.type==CU_TENSOR_MAP_DATA_TYPE_UINT8 && q.rank==2 && q.pointer==request.inputs[0] &&
              q.dimensions==std::array<cuuint64_t,3>{128,32U*tokens,0} &&
              q.strides==std::array<cuuint64_t,3>{128,0,0} &&
              q.box==std::array<cuuint32_t,3>{128,32U*tokens,0} &&
              q.swizzle==CU_TENSOR_MAP_SWIZZLE_128B,"C2 Q TMA differs");
  require(kv.type==CU_TENSOR_MAP_DATA_TYPE_UINT8 && kv.rank==3 && kv.pointer==request.inputs[2] &&
              kv.dimensions==std::array<cuuint64_t,3>{128,64,33} &&
              kv.strides==std::array<cuuint64_t,3>{128,8448,0} &&
              kv.box==std::array<cuuint32_t,3>{128,64,1} && kv.swizzle==CU_TENSOR_MAP_SWIZZLE_128B,
          "C2 33-page key cache TMA differs");
  require(ks.type==CU_TENSOR_MAP_DATA_TYPE_FLOAT32 && ks.rank==2 && ks.pointer==address(0x3002000) &&
              ks.dimensions==std::array<cuuint64_t,3>{64,33,0} &&
              ks.strides==std::array<cuuint64_t,3>{8448,0,0} &&
              ks.box==std::array<cuuint32_t,3>{64,1,0} && ks.swizzle==CU_TENSOR_MAP_SWIZZLE_NONE,
          "C2 page-trailing F32 scale TMA differs");
  require(weights.type==CU_TENSOR_MAP_DATA_TYPE_FLOAT32 && weights.rank==2 &&
              weights.pointer==request.inputs[1] &&
              weights.dimensions==std::array<cuuint64_t,3>{32,tokens,0} &&
              weights.strides==std::array<cuuint64_t,3>{128,0,0} &&
              weights.box==std::array<cuuint32_t,3>{32,tokens,0} &&
              weights.swizzle==CU_TENSOR_MAP_SWIZZLE_NONE,"C2 adjusted-weights TMA differs");
  for(const auto& map:driver.maps)
    for(unsigned axis=0;axis<map.rank;++axis) require(map.element_strides[axis]==1,"C2 non-unit TMA element stride");

  const auto& metadata=driver.events[0];
  require(metadata.kind==5 && metadata.function==address(0x501) &&
              metadata.grid==std::array<unsigned,3>{1,1,1} &&
              metadata.block==std::array<unsigned,3>{64,1,1} && metadata.smem==0 &&
              metadata.integers==std::array<std::uint32_t,6>{static_cast<std::uint32_t>(position),tokens,33,0,0,0} &&
              metadata.pointers==std::array<CUdeviceptr,5>{0x100061a8,0x100061b0,0,0,0},
          "C2 metadata ABI or causal inputs differ");
  require(driver.events[1].kind==1 && driver.events[1].destination==0x4000000 &&
              driver.events[1].value==255 && driver.events[1].count==tokens*8192U,
          "C2 output initialization touched inactive capacity");
  require(driver.events[2].kind==1 && driver.events[2].destination==0x10004800 &&
              driver.events[2].value==0 && driver.events[2].count==tokens*3088U,
          "C2 row-state initialization touched inactive capacity");
  const auto& schedule=driver.events[3];
  require(schedule.kind==2 && schedule.function==address(0x101) &&
              schedule.grid==std::array<unsigned,3>{1,1,1} &&
              schedule.block==std::array<unsigned,3>{32,1,1} && schedule.smem==128 && schedule.lens_2d &&
              schedule.integers==std::array<std::uint32_t,6>{1,tokens,1,0,0,0} &&
              schedule.pointers==std::array<CUdeviceptr,5>{0x100061a8,0,0x10006020,0,0},
          "C2 scheduler ABI differs");
  const auto& logits=driver.events[4];
  require(logits.kind==3 && logits.function==address(tokens==1?0x201:0x401) &&
              logits.grid==std::array<unsigned,3>{48,1,1} &&
              logits.block==std::array<unsigned,3>{384,1,1} && logits.smem==(tokens==1?68612U:76804U) &&
              logits.integers==std::array<std::uint32_t,6>{1,2304,33,0,0,0} &&
              logits.pointers==std::array<CUdeviceptr,5>{0x100061a8,0x10000000,0x100061b0,0,0x10006020},
          "C2 measured logits ABI or workspace wiring differs");
  for(unsigned index=0;index<4;++index)
    require(logits.maps[index].opaque[0]==0xa000+index+1 &&
                logits.maps[index].opaque[1]==reinterpret_cast<std::uintptr_t>(driver.maps[index].pointer),
            "C2 logits lost a BY-VALUE map");
  const auto& topk=driver.events[5];
  require(topk.kind==4 && topk.function==address(0x301) &&
              topk.grid==std::array<unsigned,3>{tokens,1,1} &&
              topk.block==std::array<unsigned,3>{1024,1,1} && topk.smem==35968 &&
              topk.pointers==std::array<CUdeviceptr,5>{0x10000000,0x4000000,0x100061a8,0x10004800,0} &&
              topk.integers==std::array<std::uint32_t,6>{tokens,2304,2048,2304,1,2112},
          "C2 TopK ABI differs");
  const auto& canonical=driver.events[6];
  require(canonical.kind==6 && canonical.function==address(0x502) &&
              canonical.grid==std::array<unsigned,3>{tokens,1,1} &&
              canonical.block==std::array<unsigned,3>{256,1,1} && canonical.smem==0 &&
              canonical.pointers[0]==0x4000000,"C2 canonical ordering launch differs");
  for(unsigned index=0;index<7;++index)
    require(driver.events[index].stream==request.launch.stream,"C2 caller stream changed");
  plugin.destroy(instance);
  require(driver.unloads==5,"C2 activation did not retire all five modules");
}

void profile_selection_is_instance_scoped() {
  const auto& plugin=indexer_select_plugin();
  constexpr auto incompatible=static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  Node c1,c2(true);
  IndexerSelectActivationInput activation{address(0xc000),std::make_shared<int>(42)};
  for(bool admit_c2:{false,true}) {
    driver={};
    const ResidentNodeDescriptorV1* nodes[]{admit_c2?&c2.descriptor:&c1.descriptor};
    auto* instance=plugin.create(&activation,nodes,1,nullptr);
    require(instance,"single-profile activation failed");
    Request request(admit_c2?c1:c2);
    require(run_without_heap(instance,&request.launch)==incompatible && driver.map_calls==0 && driver.event_calls==0,
            "instance launched a profile that create did not select");
    plugin.destroy(instance);
  }
  driver={};
  const ResidentNodeDescriptorV1* both[]{&c1.descriptor,&c2.descriptor};
  auto* instance=plugin.create(&activation,both,2,nullptr);
  require(instance && driver.loads==5,"mixed activation did not load the bounded C2 superset");
  Request first(c1),second(c2); second.launch.tokens=2;
  require(run_without_heap(instance,&first.launch)==0,"mixed activation rejected C1");
  driver.clear_launch();
  require(run_without_heap(instance,&second.launch)==0,"mixed activation rejected C2");
  plugin.destroy(instance);
}

void borrowed_ranges_and_scope_fail_before_submission() {
  driver={};
  const auto& plugin=indexer_select_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  IndexerSelectActivationInput activation{driver.context,std::make_shared<int>(42)};
  auto* instance=plugin.create(&activation,nodes,1,nullptr);
  require(instance,"range fixture activation failed");
  constexpr auto invalid=static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  const auto reject=[&](const ResidentLaunchV1* request) {
    driver.clear_launch();
    require(run_without_heap(instance,request)==invalid && driver.map_calls==0 && driver.event_calls==0,
            "invalid request touched TMA or submitted work");
  };
  const auto set=[](Request& request,std::size_t index,std::uintptr_t value) {
    if(index<3) request.inputs[index]=address(value);
    else if(index==3) request.outputs[0]=address(value);
    else request.launch.workspace=address(value);
  };
  constexpr std::uintptr_t starts[]{0x1000000,0x2000000,0x3000000,0x4000000,0x10000000};
  constexpr std::size_t bytes[]{4096,128,16896,8192,4608};
  for(std::size_t index=0;index<5;++index) {
    for(int fault=0;fault<3;++fault) {
      Request request(node);
      const auto alignment=index==4?256U:16U;
      const auto value=fault==0?0:fault==1?starts[index]+1:
          std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{alignment-1};
      set(request,index,value); reject(&request.launch);
    }
  }
  for(std::size_t left=0;left<5;++left) {
    for(std::size_t right=left+1;right<5;++right) {
      for(int shape=0;shape<3;++shape) {
        Request request(node);
        set(request,right,0x70000000);
        set(request,left,shape==0?0x70000000:shape==1?0x70000000-16:0x70000000+bytes[right]-16);
        reject(&request.launch);
      }
      Request adjacent(node);
      const auto left_start=0x70000000+(right==4 ? (256-bytes[left]%256)%256 : 0);
      set(adjacent,left,left_start); set(adjacent,right,left_start+bytes[left]);
      driver.clear_launch();
      require(run_without_heap(instance,&adjacent.launch)==0 && driver.event_calls==8,
              "exactly adjacent complete ranges must remain legal");
    }
  }
  for(int fault=0;fault<10;++fault) {
    Request request(node);
    switch(fault) {
      case 0: request.launch.tokens=0; break;
      case 1: request.launch.tokens=2; break;
      case 2: request.launch.position=128; break;
      case 3: request.launch.position=std::numeric_limits<std::uint64_t>::max(); break;
      case 4: request.launch.stream=nullptr; break;
      case 5: request.launch.stream=address(1); break;
      case 6: request.launch.stream=address(2); break;
      case 7: request.launch.inputs=nullptr; break;
      case 8: request.launch.outputs=nullptr; break;
      case 9: request.launch.descriptor=nullptr; break;
    }
    reject(&request.launch);
  }
  reject(nullptr);
  Request request(node);
  driver.clear_launch();
  require(run_without_heap(nullptr,&request.launch)==invalid && driver.map_calls==0 && driver.event_calls==0,
          "null instance must fail before device work");
  node.descriptor.workspace_bytes=4864;
  require(run_without_heap(instance,&request.launch)==static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor) &&
              driver.event_calls==0,"launch trusted a descriptor changed after activation");
  plugin.destroy(instance);
}

void c2_ranges_positions_and_failures() {
  driver={};
  const auto& plugin=indexer_select_plugin();
  Node node(true);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  IndexerSelectActivationInput activation{driver.context,std::make_shared<int>(42)};
  auto* instance=plugin.create(&activation,nodes,1,nullptr);
  require(instance,"C2 bounds fixture activation failed");
  constexpr auto invalid=static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure=static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto reject=[&](Request& request) {
    driver.clear_launch();
    require(run_without_heap(instance,&request.launch)==invalid && driver.map_calls==0 && driver.event_calls==0,
            "invalid C2 request reached TMA or CUDA submission");
  };
  for(unsigned tokens:{0U,3U}) {
    Request request(node); request.launch.tokens=tokens; reject(request);
  }
  {
    Request request(node); request.launch.tokens=2; request.launch.position=2111; reject(request);
  }
  {
    Request request(node); request.launch.position=2112; reject(request);
  }
  {
    Request request(node); request.inputs[1]=address(0x1001000); reject(request);
  }
  {
    Request request(node); request.launch.workspace=address(0x4003f00); reject(request);
  }
  {
    Request request(node); request.launch.workspace=address(
        std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{255}); reject(request);
  }
  {
    Request request(node); request.launch.tokens=1; request.launch.position=2111;
    driver.clear_launch();
    require(run_without_heap(instance,&request.launch)==0 && driver.events[1].count==8192 &&
                driver.events[2].count==3088 && driver.events[4].function==address(0x201),
            "last legal C2/T1 row or inactive-capacity windows differ");
  }
  for(int failed=1;failed<=4;++failed) {
    Request request(node); request.launch.tokens=2;
    driver.clear_launch(); driver.fail_map=failed;
    require(run_without_heap(instance,&request.launch)==failure && driver.map_calls==failed && driver.event_calls==0,
            "failed C2 TMA preparation submitted partial work");
  }
  for(int failed=1;failed<=7;++failed) {
    Request request(node); request.launch.tokens=2;
    driver.clear_launch(); driver.fail_event=failed;
    require(run_without_heap(instance,&request.launch)==failure && driver.map_calls==4 &&
                driver.event_calls==failed && driver.unloads==0,
            "C2 launch continued past an external Driver failure");
  }
  plugin.destroy(instance);
}

void c2_abi_and_preparation_fail_closed() {
  const auto& plugin=indexer_select_plugin();
  Node node(true);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto owner=std::make_shared<int>(42);
  std::weak_ptr<int> weak=owner;
  IndexerSelectActivationInput activation{address(0xc000),owner};
  for(int index=1;index<=38;++index) {
    for(int field=0;field<2;++field) {
      driver={};
      if(field==0) driver.bad_offset=index; else driver.bad_size=index;
      require(!plugin.create(&activation,nodes,1,nullptr) && driver.parameters==index &&
                  driver.loads==driver.unloads,"changed C2 compiled ABI field admitted or leaked code");
    }
  }
  for(int index=1;index<=6;++index) {
    driver={}; driver.wrong_owner=index;
    require(!plugin.create(&activation,nodes,1,nullptr) && driver.owners==index &&
                driver.loads==driver.unloads,"C2 function owner mismatch admitted or leaked code");
  }
  const auto ownership=owner.use_count();
  for(int failed=1;failed<=70;++failed) {
    driver={}; driver.fail_preparation=failed; driver.owner_probe=&weak;
    require(!plugin.create(&activation,nodes,1,nullptr) && driver.loads==driver.unloads &&
                owner.use_count()==ownership && driver.context==activation.expected_context,
            "failed C2 preparation leaked a module/owner or changed context");
  }
  for(int failed:{39,55}) {
    driver={}; driver.fail_preparation=failed; driver.handle_on_failed_load=true;
    require(!plugin.create(&activation,nodes,1,nullptr) && driver.loads>0 && driver.loads==driver.unloads,
            "C2 handle written alongside load failure was lost");
  }
  driver={};
  auto* instance=plugin.create(&activation,nodes,1,nullptr);
  require(instance,"C2 cleanup fixture activation failed");
  driver.context=address(0xd000);
  plugin.destroy(instance);
  require(driver.unloads==5 && driver.unloaded[0]==address(5) && driver.unloaded[1]==address(4) &&
              driver.unloaded[2]==address(3) && driver.unloaded[3]==address(2) &&
              driver.unloaded[4]==address(1) && driver.pushes==1 && driver.pops==1,
          "C2 cleanup did not retire all modules in reverse ownership order");
}

void launch_failures_stop_at_each_external_driver_step() {
  driver={};
  const auto& plugin=indexer_select_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  IndexerSelectActivationInput activation{driver.context,std::make_shared<int>(42)};
  auto* instance=plugin.create(&activation,nodes,1,nullptr);
  require(instance,"failure fixture activation failed");
  Request request(node);
  constexpr auto failure=static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  for(int failed=1;failed<=4;++failed) {
    driver.clear_launch(); driver.fail_map=failed;
    require(run_without_heap(instance,&request.launch)==failure && driver.map_calls==failed && driver.event_calls==0,
            "failed TMA preparation submitted partial device work");
  }
  for(int failed=1;failed<=8;++failed) {
    driver.clear_launch(); driver.fail_event=failed;
    require(run_without_heap(instance,&request.launch)==failure && driver.map_calls==4 && driver.event_calls==failed &&
                driver.unloads==0 && driver.pushes==0 && driver.pops==0,
            "failure must stop at the failed initialization/kernel and leave draining to Runtime");
  }
  driver.clear_launch(); driver.context=address(0xd000);
  require(run_without_heap(instance,&request.launch)==failure && driver.map_calls==0 && driver.event_calls==0 &&
              driver.pushes==0 && driver.pops==0,"launch switched context to make itself succeed");
  driver.context=activation.expected_context; driver.fail_current=true;
  require(run_without_heap(instance,&request.launch)==failure && driver.map_calls==0 && driver.event_calls==0,
          "unobservable current context admitted");
  driver.fail_current=false; plugin.destroy(instance);
}

void activation_scope_and_every_abi_field_fail_closed() {
  const auto& plugin=indexer_select_plugin();
  auto owner=std::make_shared<int>(42);
  for(int fault=0;fault<8;++fault) {
    driver={}; Node node,bad; bad.output.bytes=1;
    const ResidentNodeDescriptorV1* selected[]{&node.descriptor,&node.descriptor};
    const ResidentNodeDescriptorV1* const* nodes=selected;
    std::size_t count=2;
    IndexerSelectActivationInput activation{driver.context,owner};
    const void* opaque=&activation;
    switch(fault) {
      case 0: opaque=nullptr; break;
      case 1: activation.expected_context=nullptr; break;
      case 2: activation.context_owner.reset(); break;
      case 3: activation.context_owner=std::shared_ptr<const void>(std::shared_ptr<const void>{},address(0xabcd)); break;
      case 4: nodes=nullptr; break;
      case 5: count=0; break;
      case 6: selected[0]=nullptr; break;
      case 7: selected[1]=&bad.descriptor; break;
    }
    const char* reason=nullptr;
    require(!plugin.create(opaque,nodes,count,&reason) && reason && driver.preparation_calls==0,
            "unowned or unadmitted activation touched CUDA");
  }
  for(int fault=0;fault<5;++fault) {
    driver={}; Node node;
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    IndexerSelectActivationInput activation{driver.context,owner};
    if(fault==0) driver.major=13;
    else if(fault==1) driver.minor=0;
    else if(fault==2) driver.sms=47;
    else driver.context=fault==3?address(0xd000):nullptr;
    require(!plugin.create(&activation,nodes,1,nullptr) && driver.loads==0,"device/context mismatch loaded code");
  }
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  IndexerSelectActivationInput activation{address(0xc000),owner};
  for(int index=1;index<=20;++index) {
    for(int field=0;field<2;++field) {
      driver={};
      if(field==0) driver.bad_offset=index; else driver.bad_size=index;
      const char* reason=nullptr;
      require(!plugin.create(&activation,nodes,1,&reason) && reason && driver.parameters==index &&
                  driver.loads==driver.unloads,"one changed compiled parameter field admitted or leaked code");
    }
  }
  for(int index=1;index<=3;++index) {
    driver={}; driver.wrong_owner=index;
    require(!plugin.create(&activation,nodes,1,nullptr) && driver.owners==index && driver.loads==driver.unloads,
            "a function from another actual CUmodule was admitted");
  }
  for(bool null_module:{false,true}) {
    driver={}; driver.null_load=null_module; driver.null_function=!null_module;
    require(!plugin.create(&activation,nodes,1,nullptr) && driver.loads==driver.unloads,
            "null native handle on successful API status was admitted");
  }
  for(void* alias:{static_cast<void*>(nullptr),address(0xabcd)}) {
    driver={};
    IndexerSelectActivationInput owning_alias{driver.context,std::shared_ptr<const void>(owner,alias)};
    auto* instance=plugin.create(&owning_alias,nodes,1,nullptr);
    require(instance,"stored-null owning shared_ptr alias was confused with an unowned handle");
    plugin.destroy(instance);
  }
}

void every_preparation_failure_retires_acquired_modules() {
  const auto& plugin=indexer_select_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto owner=std::make_shared<int>(42);
  std::weak_ptr<int> weak=owner;
  IndexerSelectActivationInput activation{address(0xc000),owner};
  const auto ownership=owner.use_count();
  // 6 device/context calls + 3*(load/lookup/owner/preload) + 20 ABI queries + 2 attributes.
  for(int failed=1;failed<=40;++failed) {
    driver={}; driver.fail_preparation=failed; driver.owner_probe=&weak;
    const char* reason=nullptr;
    require(!plugin.create(&activation,nodes,1,&reason) && reason && driver.loads==driver.unloads &&
                owner.use_count()==ownership && driver.context==activation.expected_context,
            "failed preparation leaked a module/owner or failed to restore context");
  }
  for(int failed:{7,18,34}) {
    driver={}; driver.fail_preparation=failed; driver.handle_on_failed_load=true;
    require(!plugin.create(&activation,nodes,1,nullptr) && driver.loads>0 && driver.loads==driver.unloads,
            "a handle written alongside load failure was lost");
  }
  driver={}; const char* reason=nullptr;
  forbid_indexer_heap=true;
  auto* instance=plugin.create(&activation,nodes,1,&reason);
  forbid_indexer_heap=false;
  require(!instance && reason && driver.loads==0 && owner.use_count()==ownership,
          "activation allocation failure was not fail-closed");
  driver={}; instance=plugin.create(&activation,nodes,1,nullptr);
  require(instance,"cleanup current-query fixture failed");
  driver.fail_current=true; plugin.destroy(instance);
  require(driver.unloads==3 && driver.pushes==1 && driver.pops==1 && driver.context==activation.expected_context,
          "cleanup did not establish its context when current-query failed");
}

void uncertain_cleanup_terminates() {
  for(int fault=0;fault<8;++fault) {
    const auto child=::fork(); require(child>=0,"cannot isolate fail-closed cleanup");
    if(child==0) {
      std::set_terminate([] { std::_Exit(86); });
      driver={}; Node node;
      const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
      IndexerSelectActivationInput activation{driver.context,std::make_shared<int>(42)};
      const auto& plugin=indexer_select_plugin();
      if(fault==7) {
        driver.fail_preparation=40; driver.fail_unload=1;
        static_cast<void>(plugin.create(&activation,nodes,1,nullptr)); std::_Exit(87);
      }
      auto* instance=plugin.create(&activation,nodes,1,nullptr);
      if(!instance) std::_Exit(88);
      driver.context=address(0xd000);
      if(fault==0) driver.fail_push=true;
      else if(fault<=3) driver.fail_unload=fault;
      else if(fault==4) driver.fail_pop=true;
      else if(fault==5) driver.wrong_popped=true;
      else driver.fail_current=driver.fail_push=true;
      plugin.destroy(instance); std::_Exit(87);
    }
    int status{};
    require(::waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==86,
            "uncertain native cleanup returned success instead of terminating");
  }
}

void shared_instance_retains_no_launch_or_descriptor_state() {
  driver={}; const auto& plugin=indexer_select_plugin();
  auto owner=std::make_shared<int>(42); std::weak_ptr<int> weak=owner;
  void* instance{};
  {
    Node temporary;
    const ResidentNodeDescriptorV1* nodes[]{&temporary.descriptor};
    IndexerSelectActivationInput activation{driver.context,owner};
    instance=plugin.create(&activation,nodes,1,nullptr);
  }
  require(instance,"shared activation fixture failed"); owner.reset();
  require(!weak.expired(),"private activation lifetime was borrowed instead of retained");
  const auto worker=[instance](std::uintptr_t ordinal) {
    driver={}; Node node; node.descriptor.operation_id="another.operation";
    Request request(node);
    const auto workspace=0x70000000+ordinal*0x1000000;
    const auto output=0x4000000+ordinal*0x1000000;
    request.launch.workspace=address(workspace); request.outputs[0]=address(output);
    request.launch.stream=address(0x50000000+ordinal*4096);
    request.launch.position=ordinal==1 ? 63 : 127;
    const unsigned expected_context_length=ordinal==1 ? 64 : 128;
    for(unsigned iteration=0;iteration<1000;++iteration) {
      driver.clear_launch(); request.launch.session_id=ordinal*1000+iteration;
      require(run_without_heap(instance,&request.launch)==0 && driver.event_calls==8 &&
                  driver.events[0].value==expected_context_length &&
                  driver.events[0].destination==workspace+4504 && driver.events[7].pointers[0]==workspace &&
                  driver.events[7].pointers[1]==output && driver.events[7].stream==request.launch.stream,
              "shared Plugin retained another session's workspace/output/stream");
    }
    require(driver.loads==0 && driver.preloads==0 && driver.attributes==0 && driver.pushes==0 && driver.pops==0,
            "shared launch performed native preparation or changed context");
  };
  std::thread first(worker,1),second(worker,2); first.join(); second.join();
  driver.owner_probe=&weak; plugin.destroy(instance);
  require(driver.unloads==3 && weak.expired(),"final shared owner was not released after native retirement");
}
}  // namespace

extern "C" {
CUresult cuInit(unsigned flags) { require(flags==0,"cuInit flags"); return driver.prepare(); }
CUresult cuCtxGetCurrent(CUcontext* value) {
  if(driver.prepare()!=CUDA_SUCCESS || driver.fail_current) return 1;
  *value=driver.context; return CUDA_SUCCESS;
}
CUresult cuCtxGetDevice(CUdevice* value) {
  if(driver.prepare()!=CUDA_SUCCESS) return 1;
  *value=0; return CUDA_SUCCESS;
}
CUresult cuDeviceGetAttribute(int* value,CUdevice_attribute attribute,CUdevice device) {
  require(device==0,"device differs");
  if(driver.prepare()!=CUDA_SUCCESS) return 1;
  switch(attribute) {
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *value=driver.major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *value=driver.minor; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *value=driver.sms; break;
  }
  return CUDA_SUCCESS;
}
CUresult cuCtxPushCurrent(CUcontext value) {
  require(value==address(0xc000),"cleanup pushed wrong context"); ++driver.pushes;
  if(driver.fail_push) return 1;
  driver.previous=driver.context; driver.context=value; return CUDA_SUCCESS;
}
CUresult cuCtxPopCurrent(CUcontext* value) {
  ++driver.pops; if(driver.fail_pop) return 1;
  *value=driver.wrong_popped ? address(0xffff) : driver.context;
  driver.context=driver.previous; return CUDA_SUCCESS;
}
CUresult cuModuleLoadData(CUmodule* value,const void* image) {
  const auto status=driver.prepare();
  if(status!=CUDA_SUCCESS && !driver.handle_on_failed_load) return status;
  require(image,"missing embedded image");
  const auto marker=*static_cast<const unsigned char*>(image);
  require(marker>=1 && marker<=5,"unrecognized host image tag");
  if(driver.null_load) { *value=nullptr; return status; }
  *value=address(marker); ++driver.loads; return status;
}
CUresult cuModuleUnload(CUmodule value) {
  require(driver.context==address(0xc000),"module retired in another context");
  require(!driver.owner_probe || !driver.owner_probe->expired(),"owner released before module retirement");
  require(driver.unloads<8,"too many module unloads");
  driver.unloaded[driver.unloads++]=value;
  return driver.unloads==driver.fail_unload ? 1 : CUDA_SUCCESS;
}
CUresult cuModuleGetFunction(CUfunction* value,CUmodule module,const char* name) {
  if(driver.prepare()!=CUDA_SUCCESS) return 1;
  constexpr const char* names[]{
      "_ZN9deep_gemm5sched31sm120_paged_mqa_logits_metadataILj32ELj128ELj48ELb0EEEvjjbjPKjS3_Pj",
      "_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj1ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_",
      "_ZN4vllm10persistent22persistent_topk_kernelILi2048ELj4EEEvNS0_20PersistentTopKParamsE",
      "_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj2ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_",
      "mirage_indexer_metadata","mirage_indexer_canonicalize"};
  const auto index=reinterpret_cast<std::uintptr_t>(module);
  const auto symbol=index==5 && name && std::strcmp(name,names[5])==0 ? 5U : static_cast<unsigned>(index-1);
  require(index>=1 && index<=5 && symbol<6 && name && std::strcmp(name,names[symbol])==0,
          "requested function is not the measured entry in the correct original module");
  *value=driver.null_function?nullptr:address(index*256+(symbol==5?2:1)); ++driver.lookups; return CUDA_SUCCESS;
}
CUresult cuFuncGetModule(CUmodule* value,CUfunction function) {
  if(driver.prepare()!=CUDA_SUCCESS) return 1;
  ++driver.owners;
  *value=driver.owners==driver.wrong_owner ? address(0xff) :
      address(reinterpret_cast<std::uintptr_t>(function)/256);
  return CUDA_SUCCESS;
}
CUresult cuFuncGetParamInfo(CUfunction function,std::size_t index,std::size_t* offset,std::size_t* size) {
  if(driver.prepare()!=CUDA_SUCCESS) return 1;
  constexpr std::size_t schedule[][2]{{0,4},{4,4},{8,1},{12,4},{16,8},{24,8},{32,8}};
  constexpr std::size_t logits[][2]{{0,4},{4,4},{8,4},{16,8},{24,8},{32,8},{40,8},{48,8},
                                   {128,128},{256,128},{384,128},{512,128}};
  if(function==address(0x101)) {
    require(index<7,"scheduler parameter query is out of range");
    *offset=schedule[index][0]; *size=schedule[index][1];
  } else if(function==address(0x201) || function==address(0x401)) {
    require(index<12,"logits parameter query is out of range");
    *offset=logits[index][0]; *size=logits[index][1];
  } else if(function==address(0x301)) {
    require(index==0,"TopK parameter query is out of range");
    *offset=0; *size=56;
  } else if(function==address(0x501)) {
    constexpr std::size_t metadata[][2]{{0,4},{4,4},{8,4},{16,8},{24,8}};
    require(index<5,"metadata parameter query is out of range");
    *offset=metadata[index][0]; *size=metadata[index][1];
  } else {
    require(function==address(0x502) && index==0,"canonicalize parameter query is out of range");
    *offset=0; *size=8;
  }
  ++driver.parameters;
  if(driver.parameters==driver.bad_offset) ++*offset;
  if(driver.parameters==driver.bad_size) ++*size;
  return CUDA_SUCCESS;
}
CUresult cuFuncLoad(CUfunction function) {
  if(driver.prepare()!=CUDA_SUCCESS) return 1;
  require(function==address(0x101) || function==address(0x201) || function==address(0x301) ||
              function==address(0x401) || function==address(0x501) || function==address(0x502),
          "unrecognized preload");
  ++driver.preloads; return CUDA_SUCCESS;
}
CUresult cuFuncSetAttribute(CUfunction function,CUfunction_attribute attribute,int value) {
  if(driver.prepare()!=CUDA_SUCCESS) return 1;
  require(attribute==CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES &&
              ((function==address(0x201) && value==68612) || (function==address(0x301) && value==35968) ||
               (function==address(0x401) && value==76804)),
          "unmeasured dynamic shared memory preparation");
  ++driver.attributes; return CUDA_SUCCESS;
}
CUresult cuTensorMapEncodeTiled(CUtensorMap* output,CUtensorMapDataType type,cuuint32_t rank,void* pointer,
    const cuuint64_t* dimensions,const cuuint64_t* strides,const cuuint32_t* box,const cuuint32_t* elements,
    CUtensorMapInterleave interleave,CUtensorMapSwizzle swizzle,CUtensorMapL2promotion promotion,
    CUtensorMapFloatOOBfill fill) {
  require(driver.event_calls==0 && driver.map_calls<4 && output &&
              reinterpret_cast<std::uintptr_t>(output)%128==0 && (rank==2 || rank==3),
          "all four aligned TMA maps must be prepared before the first CUDA submission");
  require(interleave==CU_TENSOR_MAP_INTERLEAVE_NONE && promotion==CU_TENSOR_MAP_L2_PROMOTION_L2_256B &&
              fill==CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,"TMA option differs");
  auto& map=driver.maps[driver.map_calls++];
  map.type=type; map.rank=rank; map.pointer=pointer; map.swizzle=swizzle;
  for(unsigned axis=0;axis<rank;++axis) {
    map.dimensions[axis]=dimensions[axis]; map.box[axis]=box[axis]; map.element_strides[axis]=elements[axis];
    if(axis+1<rank) map.strides[axis]=strides[axis];
  }
  if(driver.map_calls==driver.fail_map) return 1;
  *output={}; output->opaque[0]=0xa000+driver.map_calls;
  output->opaque[1]=reinterpret_cast<std::uintptr_t>(pointer); return CUDA_SUCCESS;
}
CUresult cuMemsetD32Async(CUdeviceptr destination,unsigned int value,std::size_t count,CUstream stream) {
  require(driver.map_calls==4 && driver.event_calls<8,"metadata initialization preceded TMA preparation");
  auto& event=driver.events[driver.event_calls++];
  event.kind=0; event.destination=destination; event.value=value; event.count=count; event.stream=stream;
  return driver.event_calls==driver.fail_event ? 1 : CUDA_SUCCESS;
}
CUresult cuMemsetD8Async(CUdeviceptr destination,unsigned char value,std::size_t count,CUstream stream) {
  require(driver.map_calls==4 && driver.event_calls<8,"initialization preceded TMA preparation");
  auto& event=driver.events[driver.event_calls++];
  event.kind=1; event.destination=destination; event.value=value; event.count=count; event.stream=stream;
  return driver.event_calls==driver.fail_event ? 1 : CUDA_SUCCESS;
}
CUresult cuLaunchKernel(CUfunction function,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,
    unsigned smem,CUstream stream,void** arguments,void** extra) {
  require(driver.map_calls==4 && driver.event_calls<8 && arguments && !extra,"unexpected launch protocol");
  auto& event=driver.events[driver.event_calls++];
  event.function=function; event.grid={gx,gy,gz}; event.block={bx,by,bz}; event.smem=smem; event.stream=stream;
  if(function==address(0x101)) {
    event.kind=2;
    event.integers[0]=*static_cast<std::uint32_t*>(arguments[0]);
    event.integers[1]=*static_cast<std::uint32_t*>(arguments[1]);
    event.lens_2d=*static_cast<bool*>(arguments[2]);
    event.integers[2]=*static_cast<std::uint32_t*>(arguments[3]);
    for(unsigned index=0;index<3;++index) event.pointers[index]=*static_cast<CUdeviceptr*>(arguments[index+4]);
  } else if(function==address(0x201) || function==address(0x401)) {
    event.kind=3;
    for(unsigned index=0;index<3;++index) event.integers[index]=*static_cast<std::uint32_t*>(arguments[index]);
    for(unsigned index=0;index<5;++index) event.pointers[index]=*static_cast<CUdeviceptr*>(arguments[index+3]);
    for(unsigned index=0;index<4;++index) event.maps[index]=*static_cast<CUtensorMap*>(arguments[index+8]);
  } else if(function==address(0x301)) {
    event.kind=4;
    std::memcpy(event.pointers.data(),arguments[0],32);
    std::memcpy(event.integers.data(),static_cast<const unsigned char*>(arguments[0])+32,24);
  } else if(function==address(0x501)) {
    event.kind=5;
    for(unsigned index=0;index<3;++index) event.integers[index]=*static_cast<std::uint32_t*>(arguments[index]);
    event.pointers[0]=*static_cast<CUdeviceptr*>(arguments[3]);
    event.pointers[1]=*static_cast<CUdeviceptr*>(arguments[4]);
  } else {
    require(function==address(0x502),"unprepared kernel reached submission");
    event.kind=6;
    event.pointers[0]=*static_cast<CUdeviceptr*>(arguments[0]);
  }
  return driver.event_calls==driver.fail_event ? 1 : CUDA_SUCCESS;
}
}

int main() {
  exact_descriptor_admission();
  owned_preloaded_activation();
  native_chain_without_heap();
  // Literal causal lengths; batch/next_n/atoms and the complete native ABI stay M1.
  native_chain_without_heap(1,2);
  native_chain_without_heap(63,64);
  native_chain_without_heap(64,65);
  native_chain_without_heap(127,128);
  c2_native_chain_without_heap(1,2111);
  c2_native_chain_without_heap(2,2110);
  profile_selection_is_instance_scoped();
  borrowed_ranges_and_scope_fail_before_submission();
  c2_ranges_positions_and_failures();
  launch_failures_stop_at_each_external_driver_step();
  activation_scope_and_every_abi_field_fail_closed();
  c2_abi_and_preparation_fail_closed();
  every_preparation_failure_retires_acquired_modules();
  uncertain_cleanup_terminates();
  shared_instance_retains_no_launch_or_descriptor_state();
  std::cout << "Indexer selector host contract: pass\n";
}
