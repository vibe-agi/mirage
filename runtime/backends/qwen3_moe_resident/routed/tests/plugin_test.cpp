// Test the agreed RoutedExpertKernelPluginV1 boundary, not CUDA numerics.
#include "mirage/backends/qwen3_moe_resident/routed_plugin.hpp"
#include <cuda.h>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>

using namespace mirage;
using namespace mirage::backends::qwen3_moe_resident;
std::atomic_bool no_heap{false};
void* operator new(std::size_t n) {
  if (no_heap) throw std::bad_alloc();
  if (auto* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {
void need(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void* ptr(std::uintptr_t value) { return reinterpret_cast<void*>(value); }
struct Driver {
  CUcontext context{ptr(0xc000)}, previous{};
  int loaded{}, unloaded{}, preloaded{}, launches{}, maps{}, memsets{}, steps{}, fail_step{}, fail_launch{}, fail_map{};
  std::array<std::uintptr_t, 1280> bases{};
  std::array<CUstream, 1024> streams{};
  std::array<CUdeviceptr, 16> weights{};
  std::array<const char*,32> names{};
  unsigned function_count{}, batch_gathers{}, batch_gemms{}, indirect_gemms{};
  std::array<unsigned,128> counts{}, padded_rows{};
  unsigned allocations{},frees{},uploads{},context_syncs{},resident_launches{};
  CUdeviceptr forbidden_memset{},last_allocation{};
  std::size_t last_allocation_bytes{},last_upload_bytes{};
  std::array<std::byte,68608> resident_image{};
  std::array<CUtensorMap,4> rank3_maps{};
  bool fail_upload{};
  unsigned owner_subset_count{};
  bool owner_reduction{};
  bool fail_context{};
  int fail_memset{};
  unsigned owner_batch_tokens{},owner_current_expert{},owner_reduce_tokens{};
  std::array<std::uint16_t,8192> owner_global_to_local{};
  std::array<unsigned,8192> owner_experts{};
  std::array<bool,8192> owner_gather_seen{},owner_scatter_seen{};
  std::array<std::uint16_t,1024> owner_scatter_slots{};
  int step() { return ++steps == fail_step ? 1 : 0; }
} driver;
struct Fixture {
  std::array<TensorViewDescriptor, 4> views{{
    {"w13_weight", 0, 3145728, ScalarType::fp8_e4m3, 2, {1536,2048}, {2048,1}},
    {"w13_weight_scale_inv", 3145728, 24576, ScalarType::int32, 2, {1536,4}, {1,1536}},
    {"w2_weight", 3170304, 1572864, ScalarType::fp8_e4m3, 2, {2048,768}, {768,1}},
    {"w2_weight_scale_inv", 4743168, 16384, ScalarType::int32, 2, {2048,2}, {1,2048}},
  }};
  PackageKernelDescriptor package{"qwen3_moe.fp8_routed_expert.v1", "sm_121",
    "qwen3_moe.fp8_e4m3.ue8m0.v1", 4759552, 2475776, views.data(), 4, 4096, 1};
  std::array<RuntimeTensorDescriptorV1, 3> inputs{{
    {"hidden",4096,ScalarType::bf16,2,{1,2048},{2048,1}},
    {"ids",32,ScalarType::int32,2,{1,8},{8,1}},
    {"weights",32,ScalarType::fp32,2,{1,8},{8,1}},
  }};
  RuntimeTensorDescriptorV1 output{"out",4096,ScalarType::bf16,2,{1,2048},{2048,1}};
  ResidentNodeDescriptorV1 node{"opaque.node","qwen3_moe.fp8_routed_expert.v1","sm_121",
    2475776,256,inputs.data(),3,&output,1,nullptr,0,nullptr,0};
  RoutedDomainDescriptorV1 domain{27,0,128,8};
  std::array<RoutedExpertBindingV1, 8> bindings{};
  const void* input_ptrs[3]{ptr(0x10000),ptr(0x20000),ptr(0x30000)};
  void* output_ptrs[1]{ptr(0x40000)};
  RoutedExpertLaunchV1 launch{&node,&domain,bindings.data(),8,input_ptrs,output_ptrs,
    nullptr,nullptr,ptr(0x1000000),2475776,1,7,99,ptr(0x8000000)};
  Fixture() {
    const unsigned ids[]{7,0,5,2,6,1,4,3};
    for (unsigned i = 0; i < 8; ++i)
      bindings[i] = {27,ids[i],100+i,9+i,ptr(0x2000000+i*0x800000),4759552};
  }
};

void contracts_and_launch() {
  driver = {}; Fixture f;
  const auto& p = routed_plugin();
  need(p.abi_version == 1 && p.kernel_count == 1 && routed_workspace_bytes() == 2475776,
       "actual R64 complete workspace / v1 routed registration differs");
  need(p.validate_package(&f.package, nullptr), "Qwen finalized Package not admitted");
  auto owner = std::make_shared<int>(2); std::weak_ptr<int> weak = owner;
  RoutedActivationInput activation{driver.context,owner};
  void* instance = p.create(&activation,&f.package,nullptr);
  need(instance && p.validate_node(instance,&f.node,&f.domain,nullptr), "routed activation/node rejected");
  activation.context_owner.reset(); owner.reset();
  need(!weak.expired(), "Plugin lost its context owner");
  no_heap = true;
  const auto status = p.launch(instance,&f.launch);
  no_heap = false;
  need(status == 0 && driver.maps == 80 && driver.launches == 26 && driver.memsets == 1,
       "one request must execute complete eight grouped Experts without heap or online weight repack");
  for (unsigned i=0; i<8; ++i) {
    need(driver.bases[i*10+1] == reinterpret_cast<std::uintptr_t>(f.bindings[i].device_block) &&
         driver.bases[i*10+3] == reinterpret_cast<std::uintptr_t>(f.bindings[i].device_block)+3145728 &&
         driver.bases[i*10+6] == reinterpret_cast<std::uintptr_t>(f.bindings[i].device_block)+3170304 &&
         driver.bases[i*10+8] == reinterpret_cast<std::uintptr_t>(f.bindings[i].device_block)+4743168,
         "grouped TMA must reference original independent Block views, preserving route ordinal");
  }
  for (int i=0; i<driver.launches; ++i) need(driver.streams[i] == f.launch.stream,"enqueue changed stream");
  driver.context = ptr(0xd000);
  p.destroy(instance);
  need(driver.loaded == 3 && driver.unloaded == 3 && driver.preloaded == 5 &&
       weak.expired() && driver.context == ptr(0xd000), "destroy did not retire modules in retained context");
}

void malformed() {
  const auto& p = routed_plugin();
  using BadPackage = void(*)(Fixture&);
  const BadPackage bad_package[]{
    [](Fixture& f){f.package.kernel_id="glm_moe_dsa.fp8_routed_expert.v1";},
    [](Fixture& f){f.package.block_alignment=65536;},
    [](Fixture& f){f.package.slot_bytes-=1;},
    [](Fixture& f){f.package.workspace_bytes_per_token-=1;},
    [](Fixture& f){f.package.workspace_max_tokens=2;},
    [](Fixture& f){f.views[1].element_strides[0]=4;},
    [](Fixture& f){f.views[3].offset-=4;},
    [](Fixture& f){f.views[2].shape[2]=1;},
    [](Fixture& f){f.package.views=nullptr;},
  };
  RoutedActivationInput activation{ptr(0xc000),std::make_shared<int>(1)};
  for (auto mutate : bad_package) {
    driver={}; Fixture f; mutate(f);
    need(!p.validate_package(&f.package,nullptr) && !p.create(&activation,&f.package,nullptr) &&
         driver.loaded==0,"invalid Package reached native load");
  }
  driver={}; Fixture f; auto* instance=p.create(&activation,&f.package,nullptr);
  need(instance!=nullptr,"negative fixture failed activation");
  using BadLaunch=void(*)(Fixture&);
  const BadLaunch bad[]{
    [](Fixture& v){v.launch.route_count=7;},
    [](Fixture& v){v.launch.routes=nullptr;},
    [](Fixture& v){v.bindings[0].expected_generation=0;},
    [](Fixture& v){v.bindings[0].expert_id=128;},
    [](Fixture& v){v.bindings[0].layer_id=28;},
    [](Fixture& v){v.bindings[0].block_bytes-=1;},
    [](Fixture& v){v.bindings[0].device_block=nullptr;},
    [](Fixture& v){v.bindings[0].device_block=ptr(0x2000001);},
    [](Fixture& v){v.bindings[0].expert_id=v.bindings[1].expert_id;},
    [](Fixture& v){v.bindings[0].page_index=v.bindings[1].page_index;},
    [](Fixture& v){v.bindings[0].device_block=v.bindings[1].device_block;},
    [](Fixture& v){v.launch.workspace_bytes-=1;},
    [](Fixture& v){v.launch.workspace=ptr(0x1000001);},
    [](Fixture& v){v.launch.workspace=v.output_ptrs[0];},
    [](Fixture& v){v.output_ptrs[0]=const_cast<void*>(v.input_ptrs[0]);},
    [](Fixture& v){v.launch.stream=ptr(2);},
    [](Fixture& v){v.launch.tokens=2;},
    [](Fixture& v){v.domain.expert_id_start=1;},
    [](Fixture& v){v.domain.expert_count=127;},
    [](Fixture& v){v.domain.top_k=7;},
    [](Fixture& v){v.node.workspace_alignment=16;},
    [](Fixture& v){v.inputs[2].dtype=ScalarType::bf16;},
    [](Fixture& v){v.node.resident_operand_count=1;},
    [](Fixture& v){v.launch.inputs=nullptr;},
  };
  for(auto mutate:bad) {
    Fixture v; mutate(v); driver.launches=driver.maps=driver.memsets=0;
    need(p.launch(instance,&v.launch)!=0 && driver.launches==0 && driver.memsets==0,
         "invalid capability/descriptor/range reached GPU work");
  }
  // All 80 maps are prepared before submitting anything. A late encode failure
  // must not enqueue a prefix; CUDA enqueue failures require the caller's drain.
  for(int fail:{1,80}) {
    driver.maps=driver.launches=driver.memsets=0; driver.fail_map=fail;
    need(p.launch(instance,&f.launch)==3 && driver.launches==0 && driver.memsets==0,"map failure enqueued work");
  }
  driver.fail_map=0;
  for(int fail:{1,13,26}) {
    driver.maps=driver.launches=driver.memsets=0; driver.fail_launch=fail;
    need(p.launch(instance,&f.launch)==3 && driver.unloaded==0,"enqueue failure retired live resources or succeeded");
  }
  driver.fail_launch=0;
  p.destroy(instance); // system-boundary fixture assumes caller drain here.
  for(int fail=1;fail<=18;++fail) {
    driver={};driver.fail_step=fail;
    void* candidate=p.create(&activation,&f.package,nullptr);
    if(candidate) p.destroy(candidate);
    need(driver.loaded==driver.unloaded,"partial native activation leaked a module");
  }
}

void batched_unique_expert_execution() {
  // All eight Experts occur in every row but in different ordinal order.
  // T65 must produce eight GEMM pairs at M128, not 65*8 independent pairs.
  driver={}; Fixture f;
  constexpr std::size_t capacity=1024, batch_workspace=45920256;
  for(auto& input:f.inputs){input.bytes*=capacity;input.shape[0]=capacity;}
  f.output.bytes*=capacity; f.output.shape[0]=capacity;
  f.package.workspace_bytes_per_token=44844; f.package.workspace_max_tokens=capacity;
  f.node.workspace_bytes=batch_workspace;
  const auto& p=routed_plugin();
  need(p.validate_package(&f.package,nullptr),"C1024 Package must admit its bounded complete batch workspace");
  RoutedActivationInput activation{driver.context,std::make_shared<int>(1)};
  void* instance=p.create(&activation,&f.package,nullptr);
  need(instance && p.validate_node(instance,&f.node,&f.domain,nullptr),"C1024 routed node must activate");
  std::array<RoutedExpertBindingV1,8192> bindings{};
  for(unsigned token=0;token<1024;++token)for(unsigned ordinal=0;ordinal<8;++ordinal){
    const auto expert=(ordinal+token)%8;
    bindings[token*8+ordinal]={27,expert,100+expert,9+expert,ptr(0x10000000+expert*0x800000),4759552};
  }
  f.input_ptrs[0]=ptr(0x1000000);f.input_ptrs[1]=ptr(0x2000000);f.input_ptrs[2]=ptr(0x2100000);
  f.output_ptrs[0]=ptr(0x3000000);f.launch.workspace=ptr(0x4000000);
  f.launch.workspace_bytes=batch_workspace;f.launch.routes=bindings.data();
  for(unsigned tokens:{65U,1024U}){
    f.launch.tokens=tokens;f.launch.route_count=tokens*8;
    driver.launches=driver.maps=driver.memsets=0;driver.batch_gathers=driver.batch_gemms=0;
    no_heap=true;const auto status=p.launch(instance,&f.launch);no_heap=false;
    need(status==0 && driver.batch_gathers==8 && driver.batch_gemms==16 && driver.launches==42,
         "batch must aggregate all rows once per unique Expert without allocating or per-token fallback");
    for(unsigned i=0;i<8;++i)
      need(driver.counts[i]==tokens && driver.padded_rows[i]==(tokens+63)/64*64,
           "unique Expert rows must retain actual count and complete64-row padding");
  }
  f.launch.tokens=1;f.launch.route_count=8;
  driver.launches=driver.maps=driver.memsets=0;driver.batch_gathers=driver.batch_gemms=0;
  no_heap=true;const auto decode_status=p.launch(instance,&f.launch);no_heap=false;
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
  need(decode_status==0 && driver.batch_gathers==0 && driver.indirect_gemms==2 && driver.launches==5,
       "C1024 decode must execute all eight held independent Blocks in two grouped GEMMs without allocation");
  for(int failed_map:{1,38}){
    driver.maps=driver.launches=driver.memsets=0;driver.fail_map=failed_map;
    need(p.launch(instance,&f.launch)==3 && driver.launches==0 && driver.memsets==0,
         "a failed indirect descriptor must not enqueue work or clear shared workspace");
  }
  driver.fail_map=0;
  for(int failed_launch=1;failed_launch<=5;++failed_launch){
    driver.maps=driver.launches=driver.memsets=driver.indirect_gemms=0;driver.fail_launch=failed_launch;
    need(p.launch(instance,&f.launch)==3 && driver.unloaded==0,
         "partial indirect enqueue must fail without prematurely retiring live modules");
  }
  driver.fail_launch=0;
#else
  need(decode_status==0 && driver.batch_gathers==0 && driver.launches==26,
       "C1024 single-token decode must retain original M1 execution");
#endif
  f.launch.tokens=65;f.launch.route_count=520;
  auto original=bindings[8];bindings[8].expected_generation++;
  driver.launches=driver.maps=driver.memsets=0;
  need(p.launch(instance,&f.launch)!=0 && driver.launches==0,"cross-token duplicate Expert cannot change generation");
  bindings[8]=original;original=bindings[1];bindings[1]=bindings[0];
  need(p.launch(instance,&f.launch)!=0 && driver.launches==0,"same-token duplicate Expert must fail closed");
  bindings[1]=original;f.launch.tokens=0;f.launch.route_count=0;
  need(p.launch(instance,&f.launch)!=0,"zero-token batch accepted");
  f.launch.tokens=1025;f.launch.route_count=8200;
  need(p.launch(instance,&f.launch)!=0,"over-capacity batch accepted");
  p.destroy(instance);
  need(driver.loaded==driver.unloaded,"batch activation did not reclaim its modules");
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
  const auto preparation_steps=driver.steps;
  for(int failure=1;failure<=preparation_steps;++failure){
    driver={};driver.fail_step=failure;
    void* failed=p.create(&activation,&f.package,nullptr);
    need(failed==nullptr && driver.loaded==driver.unloaded,
         "partial indirect AOT preparation did not reject and retire every retained module");
  }
#endif
}
struct OwnerFixture:Fixture {
  RoutedOwnerSubsetLaunch request{};
  OwnerFixture() {
    for(auto& input:inputs){input.bytes*=1024;input.shape[0]=1024;}
    output.bytes*=1024;output.shape[0]=1024;
    package.workspace_bytes_per_token=44844;package.workspace_max_tokens=1024;
    node.workspace_bytes=45920256;
    for(unsigned i=0;i<8;++i)bindings[i].device_block=ptr(0x10000000+i*0x800000);
    request={&node,&domain,bindings.data(),8,ptr(0x1000000),ptr(0x2000000),ptr(0x2100000),
      ptr(0x4000000),45920256,ptr(0x8000000)};
  }
};
bool owner_rows_unchanged(const RoutedOwnerRows& a,const RoutedOwnerRows& b) {
  return a.data==b.data && a.count==b.count && a.row_bytes==b.row_bytes && a.row_stride_bytes==b.row_stride_bytes;
}
struct OwnerBatchFixture final:OwnerFixture {
  std::array<std::uint32_t,4> ordinals{0,7,8,15};
  std::array<RoutedExpertBindingV1,4> selected{};
  RoutedOwnerBatchLaunch batch{};
  OwnerBatchFixture() {
    constexpr unsigned experts[]{7,0,0,7};
    for(unsigned i=0;i<4;++i){const auto eid=experts[i];
      selected[i]={27,eid,100+eid,9+eid,ptr(0x10000000+eid*0x800000),4759552};}
    batch={&node,&domain,selected.data(),ordinals.data(),4,2,ptr(0x1000000),ptr(0x2000000),
      ptr(0x4000000),45920256,ptr(0x8000000)};
  }
};
void owner_batch_sparse_rows() {
  for(unsigned tokens:{2U,65U,1024U}){
    driver={};OwnerFixture f;
    std::array<std::uint32_t,8192> ordinals{};std::array<RoutedExpertBindingV1,8192> bindings{};
    unsigned selected=0;
    auto add=[&](unsigned ordinal,unsigned eid){
      ordinals[selected]=ordinal;bindings[selected]={27,eid,100+eid,9+eid,ptr(0x10000000+eid*0x800000),4759552};
      driver.owner_global_to_local[ordinal]=static_cast<std::uint16_t>(selected+1);driver.owner_experts[selected++]=eid;
    };
    if(tokens==2){add(0,7);add(7,0);add(8,0);add(15,7);}
    else for(unsigned token=0;token<tokens;++token){
      if(tokens==65){add(token*8+1,7);add(token*8+7,token<7?token:token+1);}
      else {add(token*8,127);for(unsigned ordinal=1;ordinal<8;++ordinal)add(token*8+ordinal,(token*7+ordinal-1)%127);}
    }
    const unsigned unique=tokens==2?2:tokens==65?66:128;
    const auto& plugin=routed_plugin();RoutedActivationInput activation{driver.context,std::make_shared<int>(1)};
    auto* instance=plugin.create(&activation,&f.package,nullptr);
    need(instance && plugin.validate_node(instance,&f.node,&f.domain,nullptr),"batch Owner activation rejected");
    const auto preparation_steps=driver.steps;
    RoutedOwnerBatchLaunch request{&f.node,&f.domain,bindings.data(),ordinals.data(),selected,tokens,
      ptr(0x1000000),ptr(0x2000000),ptr(0x4000000),45920256,ptr(0x8000000)};
    driver.owner_batch_tokens=tokens;RoutedOwnerRows rows{};
    no_heap=true;const auto status=launch_routed_owner_batch(instance,request,rows);no_heap=false;
    need(status==KernelStatusV1::success && driver.batch_gathers==unique && driver.batch_gemms==2*unique &&
         driver.launches==static_cast<int>(1+5*unique) && driver.maps==static_cast<int>(10*unique) && driver.memsets==1 &&
         rows.data==ptr(0x4000000+12365824) && rows.count==selected && rows.row_bytes==4096 && rows.row_stride_bytes==4096 &&
         driver.counts[0]==tokens && driver.padded_rows[0]==(tokens==2?64:tokens==65?128:1024) &&
         driver.steps==preparation_steps && driver.allocations==0 && driver.uploads==0 && driver.context_syncs==0,
         "batch Owner must preserve sparse global routes and return compact unweighted BF16 rows");
    for(unsigned i=0;i<selected;++i)need(driver.owner_gather_seen[i] && driver.owner_scatter_seen[i],"batch Owner omitted a selected route");
    for(int i=0;i<driver.launches;++i)need(driver.streams[i]==request.stream,"batch Owner changed caller stream");
    driver.owner_batch_tokens=0;driver.owner_reduce_tokens=tokens;driver.launches=driver.maps=driver.memsets=0;
    no_heap=true;
    const auto reduced=reduce_routed_owner_rows(instance,ptr(0x80000000),tokens*32768,ptr(0x84000000),tokens*32,
      ptr(0x85000000),tokens*4096,ptr(0x8000000),tokens);
    no_heap=false;
    need(reduced==KernelStatusV1::success && driver.launches==1 && driver.maps==0 && driver.memsets==0 &&
         driver.steps==preparation_steps && driver.allocations==0 && driver.uploads==0 && driver.context_syncs==0,
         "Head batch reduction must consume full original token/ordinal rows with the existing kernel");
    plugin.destroy(instance);need(driver.loaded==driver.unloaded,"batch Owner leaked modules");
  }
}
void owner_batch_fails_closed() {
  driver={};OwnerBatchFixture f;
  const auto& plugin=routed_plugin();RoutedActivationInput activation{driver.context,std::make_shared<int>(1)};
  auto* instance=plugin.create(&activation,&f.package,nullptr);need(instance,"batch Owner negative activation failed");
  const RoutedOwnerRows sentinel{ptr(0xbeef0000),91,92,93};
  using Bad=void(*)(OwnerBatchFixture&);
  const Bad bad[]{
    [](OwnerBatchFixture& v){v.batch.descriptor=nullptr;},
    [](OwnerBatchFixture& v){v.batch.domain=nullptr;},
    [](OwnerBatchFixture& v){v.domain.expert_count=127;},
    [](OwnerBatchFixture& v){v.inputs[0].dtype=ScalarType::fp32;},
    [](OwnerBatchFixture& v){v.batch.tokens=0;},
    [](OwnerBatchFixture& v){v.batch.tokens=1;},
    [](OwnerBatchFixture& v){v.batch.tokens=1025;},
    [](OwnerBatchFixture& v){v.batch.tokens=std::numeric_limits<std::size_t>::max();},
    [](OwnerBatchFixture& v){v.batch.route_count=0;},
    [](OwnerBatchFixture& v){v.batch.route_count=17;},
    [](OwnerBatchFixture& v){v.batch.routes=nullptr;},
    [](OwnerBatchFixture& v){v.batch.ordinals=nullptr;},
    [](OwnerBatchFixture& v){v.ordinals[1]=0;},
    [](OwnerBatchFixture& v){v.ordinals[2]=6;},
    [](OwnerBatchFixture& v){v.ordinals[3]=16;},
    [](OwnerBatchFixture& v){v.ordinals[3]=std::numeric_limits<std::uint32_t>::max();},
    [](OwnerBatchFixture& v){v.selected[1]=v.selected[0];},
    [](OwnerBatchFixture& v){v.selected[3].expected_generation+=1;},
    [](OwnerBatchFixture& v){v.selected[3].page_index+=1;},
    [](OwnerBatchFixture& v){v.selected[3].device_block=ptr(0x20000000);},
    [](OwnerBatchFixture& v){v.selected[3].expected_generation=0;},
    [](OwnerBatchFixture& v){v.selected[3].block_bytes-=1;},
    [](OwnerBatchFixture& v){v.selected[3].expert_id=128;},
    [](OwnerBatchFixture& v){v.selected[3].layer_id+=1;},
    [](OwnerBatchFixture& v){v.selected[1].page_index=v.selected[2].page_index=v.selected[0].page_index;},
    [](OwnerBatchFixture& v){v.selected[1].device_block=v.selected[2].device_block=v.selected[0].device_block;},
    [](OwnerBatchFixture& v){v.selected[0].device_block=v.selected[3].device_block=v.batch.hidden;},
    [](OwnerBatchFixture& v){v.selected[0].device_block=v.selected[3].device_block=nullptr;},
    [](OwnerBatchFixture& v){v.selected[0].device_block=v.selected[3].device_block=ptr(0x20000001);},
    [](OwnerBatchFixture& v){v.batch.workspace_bytes-=1;},
    [](OwnerBatchFixture& v){v.batch.workspace=nullptr;},
    [](OwnerBatchFixture& v){v.batch.workspace=ptr(0x4000001);},
    [](OwnerBatchFixture& v){v.batch.hidden=nullptr;},
    [](OwnerBatchFixture& v){v.batch.ids=nullptr;},
    [](OwnerBatchFixture& v){v.batch.hidden=ptr(0x1000001);},
    [](OwnerBatchFixture& v){v.batch.ids=ptr(0x1000000+4096*1024-16);},
    [](OwnerBatchFixture& v){v.batch.workspace=const_cast<void*>(v.batch.hidden);},
    [](OwnerBatchFixture& v){v.batch.hidden=ptr(std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{15});},
    [](OwnerBatchFixture& v){v.batch.stream=ptr(2);},
  };
  for(auto mutate:bad){
    OwnerBatchFixture candidate;mutate(candidate);auto rows=sentinel;
    no_heap=true;const auto status=launch_routed_owner_batch(instance,candidate.batch,rows);no_heap=false;
    need(status!=KernelStatusV1::success && owner_rows_unchanged(rows,sentinel) && driver.launches==0 && driver.maps==0 && driver.memsets==0,
         "malformed batch Owner global order, Lease metadata or full-capacity buffers reached GPU work");
  }
  auto rows=sentinel;
  need(launch_routed_owner_batch(nullptr,f.batch,rows)==KernelStatusV1::invalid_launch && owner_rows_unchanged(rows,sentinel),
       "batch Owner accepted a missing instance");
  for(unsigned failure=0;failure<2;++failure){
    driver.context=failure==0?ptr(0xd000):activation.expected_context;driver.fail_context=failure==1;
    need(launch_routed_owner_batch(instance,f.batch,rows)==KernelStatusV1::launch_failure &&
         owner_rows_unchanged(rows,sentinel) && driver.launches==0 && driver.maps==0 && driver.memsets==0,
         "batch Owner accepted a foreign/failed context query");
  }
  driver.context=activation.expected_context;driver.fail_context=false;
  auto prepare=[&]{
    driver.maps=driver.launches=driver.memsets=driver.batch_gathers=driver.batch_gemms=0;
    driver.owner_batch_tokens=2;driver.owner_gather_seen.fill(false);driver.owner_scatter_seen.fill(false);
    for(unsigned i=0;i<4;++i){driver.owner_global_to_local[f.ordinals[i]]=static_cast<std::uint16_t>(i+1);
      driver.owner_experts[i]=f.selected[i].expert_id;}
  };
  // Unlike indirect M1, the retained batch path quantizes before encoding the
  // first Expert. Even a descriptor failure can require a real caller drain.
  for(int failure:{1,20}){
    prepare();driver.fail_map=failure;
    no_heap=true;const auto status=launch_routed_owner_batch(instance,f.batch,rows);no_heap=false;
    need(status==KernelStatusV1::launch_failure && owner_rows_unchanged(rows,sentinel) && driver.memsets==1 &&
         driver.launches==(failure==1?1:6) && driver.unloaded==0 && driver.frees==0,
         "partial batch descriptor failure published rows or retired still-queued resources");
  }
  driver.fail_map=0;prepare();driver.fail_memset=1;
  need(launch_routed_owner_batch(instance,f.batch,rows)==KernelStatusV1::launch_failure &&
       owner_rows_unchanged(rows,sentinel) && driver.launches==0,"batch Owner clear failure published rows");
  driver.fail_memset=0;
  for(int failure=1;failure<=11;++failure){
    prepare();driver.fail_launch=failure;
    no_heap=true;const auto status=launch_routed_owner_batch(instance,f.batch,rows);no_heap=false;
    need(status==KernelStatusV1::launch_failure && owner_rows_unchanged(rows,sentinel) && driver.launches==failure &&
         driver.unloaded==0 && driver.frees==0,"partial batch Owner enqueue published rows or retired live resources");
  }
  driver.fail_launch=0;prepare();
  // A token with no local routes needs no fabricated binding; its hidden is
  // still part of the shared batch quantization, while only ordinal15 scatters.
  f.batch.routes=f.selected.data()+3;f.batch.ordinals=f.ordinals.data()+3;f.batch.route_count=1;
  driver.owner_global_to_local.fill(0);driver.owner_global_to_local[15]=1;driver.owner_experts[0]=7;
  need(launch_routed_owner_batch(instance,f.batch,rows)==KernelStatusV1::success && rows.count==1 &&
       driver.batch_gathers==1 && driver.owner_gather_seen[0] && driver.owner_scatter_seen[0],
       "batch Owner cannot require a selected Expert for every token");
  plugin.destroy(instance);need(driver.loaded==driver.unloaded,"batch Owner failure path leaked modules");
  driver={};Fixture c1;instance=plugin.create(&activation,&c1.package,nullptr);need(instance,"C1 fixture activation failed");
  rows=sentinel;
  need(launch_routed_owner_batch(instance,f.batch,rows)==KernelStatusV1::incompatible_descriptor &&
       owner_rows_unchanged(rows,sentinel) && driver.launches==0 && driver.maps==0 && driver.memsets==0,
       "batch Owner must reject a C1 instance without serial fallback");
  plugin.destroy(instance);need(driver.loaded==driver.unloaded,"C1 batch rejection leaked modules");
}
void owner_batch_reduce_fails_closed() {
  driver={};OwnerFixture f;
  const auto& plugin=routed_plugin();RoutedActivationInput activation{driver.context,std::make_shared<int>(1)};
  auto* instance=plugin.create(&activation,&f.package,nullptr);need(instance,"batch reducer activation failed");
  for(unsigned tokens:{2U,65U,1024U})for(unsigned failure=0;failure<7;++failure){
    std::size_t row_bytes=tokens*32768,weight_bytes=tokens*32,output_bytes=tokens*4096;
    const void* weights=ptr(0x84000000);void* output=ptr(0x85000000);
    if(failure==0)--row_bytes;
    if(failure==1)++row_bytes;
    if(failure==2)--weight_bytes;
    if(failure==3)--output_bytes;
    if(failure==4)weights=ptr(0x80000000+tokens*32768-16);
    if(failure==5)output=ptr(0x80000000+tokens*32768-16);
    if(failure==6)output=ptr(0x84000010);
    no_heap=true;
    const auto status=reduce_routed_owner_rows(instance,ptr(0x80000000),row_bytes,weights,weight_bytes,
      output,output_bytes,ptr(0x8000000),tokens);
    no_heap=false;
    need(status==KernelStatusV1::invalid_launch && driver.launches==0 && driver.memsets==0,
         "batch Head reduction accepted incomplete or overlapping full token/ordinal extents");
  }
  for(auto tokens:{std::size_t{0},std::size_t{1025},std::numeric_limits<std::size_t>::max()})
    need(reduce_routed_owner_rows(instance,ptr(0x80000000),32768,ptr(0x84000000),32,ptr(0x85000000),4096,
      ptr(0x8000000),tokens)==KernelStatusV1::invalid_launch && driver.launches==0,"batch reducer token bound overflowed or reached CUDA");
  driver.owner_reduce_tokens=65;driver.fail_launch=1;
  need(reduce_routed_owner_rows(instance,ptr(0x80000000),65*32768,ptr(0x84000000),65*32,ptr(0x85000000),65*4096,
    ptr(0x8000000),65)==KernelStatusV1::launch_failure && driver.launches==1 && driver.unloaded==0 && driver.frees==0,
    "failed batch Head reduction must retain resources for caller drain");
  driver.fail_launch=0;plugin.destroy(instance);need(driver.loaded==driver.unloaded,"batch reducer leaked modules");
}
void owner_subset_requires_admitted_build() {
  driver={};Fixture c1;OwnerFixture c1024;
  const auto& plugin=routed_plugin();
  RoutedActivationInput activation{driver.context,std::make_shared<int>(1)};
  auto* instance=plugin.create(&activation,&c1.package,nullptr);
  need(instance,"retained C1 activation failed");
  const RoutedOwnerRows sentinel{ptr(0xbeef0000),91,92,93};auto rows=sentinel;
  need(launch_routed_owner_subset(instance,c1024.request,rows)==KernelStatusV1::incompatible_descriptor &&
       owner_rows_unchanged(rows,sentinel) && driver.launches==0 && driver.maps==0 && driver.memsets==0,
       "Owner subset cannot silently fall back to C1 serial execution");
  need(reduce_routed_owner_rows(instance,ptr(0x1000000),32768,ptr(0x2000000),32,ptr(0x3000000),4096,
       ptr(0x8000000))==KernelStatusV1::incompatible_descriptor && driver.launches==0,
       "Owner reduction must require the admitted C1024 grouped instance");
  plugin.destroy(instance);
#ifndef MIRAGE_QWEN3_INDIRECT_DECODE
  instance=plugin.create(&activation,&c1024.package,nullptr);need(instance,"C1024 activation failed");
  need(launch_routed_owner_subset(instance,c1024.request,rows)==KernelStatusV1::incompatible_descriptor &&
       owner_rows_unchanged(rows,sentinel) && driver.launches==0 && driver.maps==0 && driver.memsets==0 &&
       reduce_routed_owner_rows(instance,ptr(0x1000000),32768,ptr(0x2000000),32,ptr(0x3000000),4096,
         ptr(0x8000000))==KernelStatusV1::incompatible_descriptor && driver.launches==0,
       "Owner helpers require the real indirect AOT build, not a legacy slow fallback");
  plugin.destroy(instance);
#endif
  need(driver.loaded==driver.unloaded,"unsupported Owner activation leaked modules");
}
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
void owner_subset_rows_and_reduce() {
  driver={};OwnerFixture f;auto& request=f.request;
  const auto& plugin=routed_plugin();
  RoutedActivationInput activation{driver.context,std::make_shared<int>(1)};
  auto* instance=plugin.create(&activation,&f.package,nullptr);
  need(instance && plugin.validate_node(instance,&f.node,&f.domain,nullptr),"Owner C1024 activation rejected");
  const auto preparation_steps=driver.steps;
  for(unsigned count=1;count<=8;++count){
    request.route_count=count;driver.owner_subset_count=count;
    driver.maps=driver.launches=driver.memsets=driver.indirect_gemms=0;
    RoutedOwnerRows rows{};
    no_heap=true;const auto status=launch_routed_owner_subset(instance,request,rows);no_heap=false;
    need(status==KernelStatusV1::success && driver.indirect_gemms==2 && driver.launches==4 && driver.memsets==1 &&
         driver.maps==static_cast<int>(6+count*4) && rows.data==ptr(0x4000000+3028992) &&
         rows.count==count && rows.row_bytes==4096 && rows.row_stride_bytes==262144 &&
         driver.steps==preparation_steps && driver.allocations==0 && driver.uploads==0 && driver.context_syncs==0,
         "Owner subset must enqueue its real Expert pair and return borrowed local-order BF16 rows");
    for(int i=0;i<driver.launches;++i)need(driver.streams[i]==request.stream,"Owner subset changed caller stream");
  }
  driver.owner_subset_count=0;driver.owner_reduction=true;driver.launches=driver.maps=driver.memsets=0;
  no_heap=true;
  const auto reduced=reduce_routed_owner_rows(instance,ptr(0x1000000),32768,ptr(0x2000000),32,
    ptr(0x3000000),4096,ptr(0x8000000));
  no_heap=false;
  need(reduced==KernelStatusV1::success && driver.launches==1 && driver.maps==0 && driver.memsets==0 &&
       driver.steps==preparation_steps && driver.allocations==0 && driver.uploads==0 && driver.context_syncs==0,
       "Head must reduce all eight compact BF16 rows with the original fixed-order kernel");
  plugin.destroy(instance);
  need(driver.loaded==driver.unloaded,"Owner subset activation leaked modules");
}
void owner_subset_fails_closed() {
  driver={};OwnerFixture f;
  const auto& plugin=routed_plugin();
  RoutedActivationInput activation{driver.context,std::make_shared<int>(1)};
  auto* instance=plugin.create(&activation,&f.package,nullptr);need(instance,"Owner negative activation failed");
  const RoutedOwnerRows sentinel{ptr(0xbeef0000),91,92,93};
  using Bad=void(*)(OwnerFixture&);
  const Bad bad[]{
    [](OwnerFixture& v){v.request.descriptor=nullptr;},
    [](OwnerFixture& v){v.request.domain=nullptr;},
    [](OwnerFixture& v){v.domain.top_k=7;},
    [](OwnerFixture& v){v.inputs[0].dtype=ScalarType::fp32;},
    [](OwnerFixture& v){v.request.route_count=0;},
    [](OwnerFixture& v){v.request.route_count=9;},
    [](OwnerFixture& v){v.request.routes=nullptr;},
    [](OwnerFixture& v){v.request.workspace_bytes-=1;},
    [](OwnerFixture& v){v.request.workspace=nullptr;},
    [](OwnerFixture& v){v.request.workspace=ptr(0x4000001);},
    [](OwnerFixture& v){v.request.hidden=nullptr;},
    [](OwnerFixture& v){v.request.local_ids=nullptr;},
    [](OwnerFixture& v){v.request.validation_weights=nullptr;},
    [](OwnerFixture& v){v.request.hidden=ptr(0x1000001);},
    [](OwnerFixture& v){v.request.local_ids=v.request.hidden;},
    [](OwnerFixture& v){v.request.validation_weights=v.request.workspace;},
    [](OwnerFixture& v){v.request.stream=ptr(2);},
    [](OwnerFixture& v){v.bindings[7].layer_id+=1;},
    [](OwnerFixture& v){v.bindings[7].expert_id=128;},
    [](OwnerFixture& v){v.bindings[7].expected_generation=0;},
    [](OwnerFixture& v){v.bindings[7].block_bytes-=1;},
    [](OwnerFixture& v){v.bindings[7].expert_id=v.bindings[0].expert_id;},
    [](OwnerFixture& v){v.bindings[7].page_index=v.bindings[0].page_index;},
    [](OwnerFixture& v){v.bindings[7].device_block=v.bindings[0].device_block;},
    [](OwnerFixture& v){v.bindings[7].device_block=v.request.workspace;},
    [](OwnerFixture& v){v.bindings[7].device_block=nullptr;},
    [](OwnerFixture& v){v.bindings[7].device_block=ptr(0x20000001);},
    [](OwnerFixture& v){v.bindings[7].device_block=ptr(std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{4095});},
    [](OwnerFixture& v){v.request.hidden=ptr(std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{15});},
  };
  for(auto mutate:bad){
    OwnerFixture candidate;mutate(candidate);auto rows=sentinel;
    no_heap=true;const auto status=launch_routed_owner_subset(instance,candidate.request,rows);no_heap=false;
    need(status!=KernelStatusV1::success && owner_rows_unchanged(rows,sentinel) && driver.launches==0 &&
         driver.maps==0 && driver.memsets==0,"malformed Owner metadata/capability reached GPU work or published rows");
  }
  auto rows=sentinel;
  need(launch_routed_owner_subset(nullptr,f.request,rows)==KernelStatusV1::invalid_launch && owner_rows_unchanged(rows,sentinel),
       "missing Owner instance must not publish a borrowed view");
  for(unsigned failure=0;failure<2;++failure){
    driver.context=failure==0?ptr(0xd000):activation.expected_context;driver.fail_context=failure==1;
    need(launch_routed_owner_subset(instance,f.request,rows)==KernelStatusV1::launch_failure &&
         owner_rows_unchanged(rows,sentinel) && driver.launches==0 && driver.maps==0 && driver.memsets==0,
         "foreign/failed context query must reject Owner execution before enqueue");
  }
  driver.fail_context=false;driver.context=activation.expected_context;driver.owner_subset_count=8;
  for(int failure:{1,38}){
    driver.maps=driver.launches=driver.memsets=0;driver.fail_map=failure;
    no_heap=true;const auto status=launch_routed_owner_subset(instance,f.request,rows);no_heap=false;
    need(status==KernelStatusV1::launch_failure && owner_rows_unchanged(rows,sentinel) && driver.launches==0 &&
         driver.memsets==0,"Owner descriptor failure must leave scratch and result view untouched");
  }
  driver.fail_map=0;driver.maps=driver.launches=driver.memsets=0;driver.fail_memset=1;
  need(launch_routed_owner_subset(instance,f.request,rows)==KernelStatusV1::launch_failure &&
       owner_rows_unchanged(rows,sentinel) && driver.launches==0 && driver.unloaded==0,
       "Owner initial clear failure must retain resources and not publish rows");
  driver.fail_memset=0;
  for(int failure=1;failure<=4;++failure){
    driver.maps=driver.launches=driver.memsets=0;driver.fail_launch=failure;
    no_heap=true;const auto status=launch_routed_owner_subset(instance,f.request,rows);no_heap=false;
    need(status==KernelStatusV1::launch_failure && owner_rows_unchanged(rows,sentinel) && driver.launches==failure &&
         driver.unloaded==0 && driver.frees==0,"partial Owner enqueue cannot publish rows or retire live resources");
  }
  driver.fail_launch=0;
  plugin.destroy(instance); // The external Driver fixture models caller drain, not actual GPU retirement.
  need(driver.loaded==driver.unloaded,"Owner error path leaked native modules");
}
void owner_reduce_fails_closed() {
  driver={};OwnerFixture f;
  const auto& plugin=routed_plugin();
  RoutedActivationInput activation{driver.context,std::make_shared<int>(1)};
  auto* instance=plugin.create(&activation,&f.package,nullptr);need(instance,"Head reducer activation failed");
  // Complete compact storage only: never accept a truncated row set, an
  // arbitrary padded stride, or overlapping output and input capabilities.
  for(unsigned failure=0;failure<20;++failure){
    const void* rows=ptr(0x1000000);const void* weights=ptr(0x2000000);void* output=ptr(0x3000000);
    std::size_t row_bytes=32768,weight_bytes=32,output_bytes=4096;void* stream=ptr(0x8000000);
    switch(failure){
      case 0:rows=nullptr;break;
      case 1:weights=nullptr;break;
      case 2:output=nullptr;break;
      case 3:row_bytes-=1;break;
      case 4:row_bytes+=1;break;
      case 5:weight_bytes-=1;break;
      case 6:weight_bytes+=1;break;
      case 7:output_bytes-=1;break;
      case 8:output_bytes+=1;break;
      case 9:rows=ptr(0x1000001);break;
      case 10:weights=ptr(0x2000001);break;
      case 11:output=ptr(0x3000001);break;
      case 12:weights=ptr(0x1000010);break;
      case 13:output=ptr(0x1001000);break;
      case 14:output=ptr(0x2000010);break;
      case 15:stream=nullptr;break;
      case 16:stream=ptr(2);break;
      case 17:rows=ptr(std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{15});break;
      case 18:weights=ptr(std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{15});break;
      case 19:output=ptr(std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{15});break;
    }
    no_heap=true;
    const auto status=reduce_routed_owner_rows(instance,rows,row_bytes,weights,weight_bytes,output,output_bytes,stream);
    no_heap=false;
    need(status==KernelStatusV1::invalid_launch && driver.launches==0 && driver.maps==0 && driver.memsets==0,
         "Head reduction accepted missing, incomplete, misaligned, overlapping or overflowing buffers");
  }
  auto reduce=[&](void* selected){return reduce_routed_owner_rows(selected,ptr(0x1000000),32768,ptr(0x2000000),32,
    ptr(0x3000000),4096,ptr(0x8000000));};
  need(reduce(nullptr)==KernelStatusV1::invalid_launch && driver.launches==0,"Head reduction accepted a missing instance");
  for(unsigned failure=0;failure<2;++failure){
    driver.context=failure==0?ptr(0xd000):activation.expected_context;driver.fail_context=failure==1;
    need(reduce(instance)==KernelStatusV1::launch_failure && driver.launches==0,
         "foreign/failed context query must reject Head reduction before enqueue");
  }
  driver.fail_context=false;driver.context=activation.expected_context;
  driver.owner_reduction=true;driver.fail_launch=1;
  no_heap=true;const auto failed=reduce(instance);no_heap=false;
  need(failed==KernelStatusV1::launch_failure && driver.launches==1 && driver.maps==0 && driver.memsets==0 &&
       driver.unloaded==0 && driver.frees==0,"failed Head reduction must report failure and retain resources for caller drain");
  driver.fail_launch=0;plugin.destroy(instance);
  need(driver.loaded==driver.unloaded,"Head reduction error path leaked native modules");
}
#endif
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
void resident_window_lifecycle() {
  driver={};Fixture f;
  const auto& plugin=routed_plugin();const auto& p=plugin.resident;
  need(p.allocation_bound && p.create && p.destroy && p.launch && p.supports_device_position,
       "resident Window callbacks must be complete and position-independent");
  for(auto& x:f.inputs){x.bytes*=1024;x.shape[0]=1024;}
  f.output.bytes*=1024;f.output.shape[0]=1024;f.node.workspace_bytes=45920256;
  f.package.workspace_bytes_per_token=44844;f.package.workspace_max_tokens=1024;
  auto owner=std::make_shared<int>(1);std::weak_ptr<int> weak=owner;
  RoutedActivationInput activation{driver.context,owner};
  auto* parent=plugin.create(&activation,&f.package,nullptr);need(parent,"resident parent failed");
  std::array<RoutedExpertBindingV1,128> all{};
  for(unsigned i=0;i<128;++i)all[i]={27,i,1000+i,2000+i,ptr(0x400000000ULL+i*0x800000ULL),4759552};
  const auto bound=p.allocation_bound(parent,&f.node,&f.domain);
#if MIRAGE_QWEN3_RESIDENT_AFFINE
  need(bound>=6656 && bound<8192,"affine Window must bound only metadata and its owned host maps");
  constexpr std::size_t image_bytes=3072,metadata_offset=0;
#else
  need(bound>=137216 && bound<150000,"resident explicit host+device bound differs");
  constexpr std::size_t image_bytes=68608,metadata_offset=65536;
#endif
  ResidentRoutedWindowV1 spec{&f.node,&f.domain,all.data(),all.size(),ptr(0xa0000000),6144,bound-1};
  need(!p.create(parent,&spec,nullptr) && driver.allocations==0,"insufficient Window bound allocated");
  spec.allocation_limit_bytes=bound;
  const auto saved=all[0];
  for(unsigned failure=0;failure<7;++failure){
    if(failure==0)spec.binding_count=127;
    if(failure==1)all[0].expert_id=1;
    if(failure==2)all[0].expected_generation=0;
    if(failure==3)all[0].page_index=6144;
    if(failure==4)all[0].device_block=all[1].device_block;
    if(failure==5)all[0].block_bytes-=1;
    if(failure==6)all[0].layer_id=28;
    need(!p.create(parent,&spec,nullptr) && driver.allocations==0 && driver.maps==0,
         "malformed resident domain must fail before native allocation/encoding");
    all[0]=saved;spec.binding_count=128;
  }
  spec.page_count=std::numeric_limits<std::size_t>::max()/24+1;
  need(!p.create(parent,&spec,nullptr) && driver.allocations==0,"overflowing real page-table span accepted");
  spec.page_count=6144;
#if MIRAGE_QWEN3_RESIDENT_AFFINE
  // A complete, aligned, non-aliasing catalog is not necessarily affine.
  // This explicit candidate must reject, not silently select the global path.
  const auto last=all[127];
  all[127].device_block=ptr(reinterpret_cast<std::uintptr_t>(last.device_block)+4096);
  need(!p.create(parent,&spec,nullptr) && driver.allocations==0 && driver.maps==0,
       "affine Window accepted a non-affine final Expert address");
  all[127]=last;
  const auto original=all;
  for(unsigned failure=0;failure<3;++failure){
    if(failure==0)for(unsigned i=0;i<128;++i)all[i].device_block=original[127-i].device_block;
    if(failure==1)for(unsigned i=0;i<128;++i)all[i].device_block=ptr(0x400000000ULL+i*(1ULL<<40));
    if(failure==2){
      const auto top=std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{4095};
      all[0].device_block=ptr(top-0x2000000);all[1].device_block=ptr(top-0x1800000);
    }
    need(!p.create(parent,&spec,nullptr) && driver.allocations==0 && driver.maps==0,
         "affine Window accepted descending/40-bit/overflowing stride");
    all=original;
  }
  for(int failed_map:{1,4}){
    driver.fail_map=failed_map;
    need(!p.create(parent,&spec,nullptr) && driver.allocations==0 && driver.uploads==0,
         "affine TMA encode failure must not allocate or publish metadata");
    driver.maps=0;
  }
  driver.fail_map=0;
#endif
  driver.fail_upload=true;
  need(!p.create(parent,&spec,nullptr) && driver.allocations==1 && driver.frees==1 && driver.context_syncs==1,
       "failed upload must attempt drain before freeing its unpublished table");
  driver.fail_upload=false;driver.allocations=driver.frees=driver.uploads=driver.context_syncs=0;driver.maps=0;
  auto* window=p.create(parent,&spec,nullptr);
  need(window && driver.allocations==1 && driver.uploads==1 && driver.last_upload_bytes==image_bytes &&
       driver.last_allocation_bytes==image_bytes && driver.context_syncs==1,"complete Window must upload one bounded immutable table");
#if MIRAGE_QWEN3_RESIDENT_AFFINE
  need(driver.maps==4,"affine Window must encode exactly four rank3 weight views");
  constexpr std::uint64_t offsets[]{0,3145728,3170304,4743168};
  constexpr std::uint64_t dim0[]{2048,1536,768,2048},dim1[]{1536,4,2048,2};
  constexpr std::uint64_t row_stride[]{2048,6144,768,8192};
  for(unsigned i=0;i<4;++i){
    const auto& m=driver.rank3_maps[i];
    need(m.opaque[0]==0x400000000ULL+offsets[i] && m.opaque[1]==dim0[i] &&
         m.opaque[2]==dim1[i] && m.opaque[3]==row_stride[i] && m.opaque[4]==3 &&
         m.opaque[5]==128 && m.opaque[6]==0x800000 && m.opaque[7]==1 &&
         m.opaque[9]==128 && m.opaque[10]==(i%2?1:128),
         "affine TMA must retain exact views and real8MiB Expert stride, not BlockBytes");
  }
#else
  need(driver.maps==512,"Window must encode all128 actual Experts' four weight views");
#endif
  std::array<std::uint64_t,3> meta{};
  std::memcpy(meta.data(),driver.resident_image.data()+metadata_offset+127*24,24);
  need(meta[0]==1127 && meta[1]==2127 && meta[2]==0x400000000ULL+127*0x800000ULL,
       "copied GPU binding metadata must preserve actual page/generation/address");
  // The source metadata is borrowed for create only; Runtime retains the real
  // Lease elsewhere. A launch may not consult these destroyed host descriptors.
  all={};spec={};f.node={};f.domain={};f.inputs={};f.output={};
  Fixture launched_node;
  for(auto& x:launched_node.inputs){x.bytes*=1024;x.shape[0]=1024;}
  launched_node.output.bytes*=1024;launched_node.output.shape[0]=1024;launched_node.node.workspace_bytes=45920256;
  const void* inputs[]{ptr(0x1000000),ptr(0x2000000),ptr(0x2100000)};
  void* outputs[]{ptr(0x3000000)};
  ResidentLaunchV1 arguments{&launched_node.node,inputs,outputs,nullptr,nullptr,ptr(0x4000000),1,7,1024,ptr(0x8000000)};
  ResidentRoutedLaunchV1 request{&arguments,ptr(0x7000000)};
  const auto allocs=driver.allocations,uploads=driver.uploads,syncs=driver.context_syncs;
  driver.launches=driver.maps=driver.memsets=0;driver.forbidden_memset=reinterpret_cast<std::uintptr_t>(request.device_status);
  no_heap=true;const auto launched=p.launch(window,&request);no_heap=false;
  need(launched==0 && driver.launches==6 && driver.maps==6 && driver.allocations==allocs &&
       driver.uploads==uploads && driver.context_syncs==syncs,"resident launch must validate/compute without allocation, uploads or CPU waits");
  driver.launches=driver.maps=driver.memsets=0;request.device_status=arguments.workspace;
  need(p.launch(window,&request)!=0 && driver.launches==0 && driver.memsets==0,"status/scratch alias must fail before enqueue");
  request.device_status=ptr(0x7000001);
  need(p.launch(window,&request)!=0 && driver.launches==0,"misaligned status accepted");
  for(auto address:{driver.last_allocation,0xa0000000ULL,0x400000000ULL}){
    request.device_status=ptr(address);
    need(p.launch(window,&request)!=0 && driver.launches==0,"status aliases immutable table/PageTable/Expert weights");
  }
  request.device_status=ptr(0x7000000);arguments.tokens=2;
  need(p.launch(window,&request)!=0 && driver.launches==0,"resident Window is decode-only");
  arguments.tokens=1;
  for(unsigned fail:{1U,4U,6U}){
    driver.fail_launch=static_cast<int>(fail);driver.launches=driver.maps=driver.memsets=0;
    need(p.launch(window,&request)==static_cast<int>(KernelStatusV1::launch_failure) && driver.frees==0,
         "partial Window enqueue failure must retain table until caller drain/destroy");
  }
  driver.fail_launch=0;
  activation.context_owner.reset();owner.reset();plugin.destroy(parent);
  need(!weak.expired(),"Window must independently keep native/context resources alive");
  driver.context=ptr(0xd000);p.destroy(window);
  need(driver.allocations==driver.frees && driver.loaded==driver.unloaded && weak.expired() && driver.context==ptr(0xd000),
       "Window must free table/native resources under owned context after caller drain");
}
#endif
} // namespace

extern "C" {
CUresult cuInit(unsigned){return driver.step();}
CUresult cuCtxGetCurrent(CUcontext* p){*p=driver.context;return driver.fail_context?1:0;}
CUresult cuCtxGetDevice(CUdevice* p){*p=0;return driver.step();}
CUresult cuDeviceGetAttribute(int* p,CUdevice_attribute a,CUdevice){
  *p=a==CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR?12:a==CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR?1:48;
  return driver.step();
}
CUresult cuCtxPushCurrent(CUcontext c){driver.previous=driver.context;driver.context=c;return 0;}
CUresult cuCtxPopCurrent(CUcontext* c){*c=driver.context;driver.context=driver.previous;return 0;}
CUresult cuModuleLoadData(CUmodule* m,const void*){*m=ptr(0x1000+ ++driver.loaded);return driver.step();}
CUresult cuModuleUnload(CUmodule){++driver.unloaded;return 0;}
CUresult cuModuleGetFunction(CUfunction* f,CUmodule,const char* name){
  driver.names.at(driver.function_count)=name;*f=ptr(0x2000+driver.function_count++);return driver.step();
}
CUresult cuFuncLoad(CUfunction){++driver.preloaded;return driver.step();}
CUresult cuFuncSetAttribute(CUfunction,CUfunction_attribute,int){return driver.step();}
CUresult cuTensorMapEncodeTiled(CUtensorMap* t,CUtensorMapDataType type,cuuint32_t rank,
    void* p,const cuuint64_t* dims,const cuuint64_t* strides,const cuuint32_t* box,const cuuint32_t*,
    CUtensorMapInterleave,CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill){
  driver.bases.at(driver.maps)=reinterpret_cast<std::uintptr_t>(p);
  t->opaque[0]=reinterpret_cast<std::uintptr_t>(p);t->opaque[1]=dims[0];t->opaque[2]=dims[1];t->opaque[3]=strides[0];
  t->opaque[4]=rank;t->opaque[8]=type;t->opaque[9]=box[0];t->opaque[10]=box[1];
  if(rank==3){
    t->opaque[5]=dims[2];t->opaque[6]=strides[1];t->opaque[7]=box[2];
    driver.rank3_maps.at(driver.maps)=*t;
  }
  return ++driver.maps==driver.fail_map?1:0;
}
CUresult cuMemsetD8Async(CUdeviceptr p,unsigned char,std::size_t n,CUstream){
  need(!driver.forbidden_memset || driver.forbidden_memset<p || driver.forbidden_memset>=p+n,"Plugin cleared caller status");
  return ++driver.memsets==driver.fail_memset?1:0;
}
CUresult cuMemAlloc(CUdeviceptr* p,std::size_t n){
  *p=0x90000000ULL+(++driver.allocations)*0x100000ULL;driver.last_allocation=*p;driver.last_allocation_bytes=n;return 0;
}
CUresult cuMemFree(CUdeviceptr){++driver.frees;return 0;}
CUresult cuMemcpyHtoD(CUdeviceptr,const void* data,std::size_t bytes){
  ++driver.uploads;driver.last_upload_bytes=bytes;
  need(bytes<=driver.resident_image.size(),"upload exceeds bounded table fixture");
  std::memcpy(driver.resident_image.data(),data,bytes);return driver.fail_upload?1:0;
}
CUresult cuCtxSynchronize(){++driver.context_syncs;return 0;}
CUresult cuLaunchKernel(CUfunction function,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,unsigned smem,
    CUstream stream,void** args,void**){
  const auto* name=driver.names.at(reinterpret_cast<std::uintptr_t>(function)-0x2000);
  if(std::strcmp(name,"mirage_qwen_routed_batch_quantize")==0 && driver.owner_batch_tokens){
    need(gx==4 && gy==driver.owner_batch_tokens && gz==1 && bx==128 && by==1 && bz==1 && smem==0 &&
         *static_cast<unsigned*>(args[3])==1024,"batch Owner must quantize the complete actual token span once");
  }else if(std::strcmp(name,"mirage_qwen_routed_batch_reduce")==0 && driver.owner_reduce_tokens){
    need(gx==8 && gy==driver.owner_reduce_tokens && gz==1 && bx==256 && by==1 && bz==1 && smem==0 &&
         *static_cast<CUdeviceptr*>(args[0])==0x80000000 && *static_cast<CUdeviceptr*>(args[1])==0x84000000 &&
         *static_cast<CUdeviceptr*>(args[2])==0x85000000,"Head batch reducer changed original compact rows/weights or actual T");
  }else if(std::strcmp(name,"mirage_qwen_routed_batch_gather")==0){
    const auto i=driver.batch_gathers++;
    driver.counts.at(i)=*static_cast<unsigned*>(args[7]);
    driver.padded_rows.at(i)=*static_cast<unsigned*>(args[8]);
    const auto* ordinals=static_cast<const std::uint16_t*>(args[11]);
    const auto expert=*static_cast<unsigned*>(args[6]);
    if(driver.owner_batch_tokens){
      driver.owner_current_expert=expert;
      need(*static_cast<unsigned*>(args[9])==1024 && *static_cast<unsigned*>(args[10])==driver.owner_batch_tokens,
           "batch Owner gather must retain full quantized capacity and actual token count");
      for(unsigned row=0;row<driver.counts[i];++row){
        need(ordinals[row]<driver.owner_batch_tokens*8 && driver.owner_global_to_local[ordinals[row]]!=0,
             "batch Owner gather used an unselected global ordinal");
        const auto local=driver.owner_global_to_local[ordinals[row]]-1;
        need(driver.owner_experts[local]==expert && !driver.owner_gather_seen[local],
             "batch Owner gather duplicated a route or changed its Expert");
        driver.owner_gather_seen[local]=true;driver.owner_scatter_slots[row]=static_cast<std::uint16_t>(local);
      }
    }else for(unsigned row=0;row<driver.counts[i];++row)
      need(ordinals[row]==row*8+(expert+8-row%8)%8,"by-value route map changed stable original token/ordinal");
    for(unsigned row=driver.counts[i];row<1024;++row)need(ordinals[row]==0,"unused by-value route metadata is uninitialized");
  }else if(std::strcmp(name,"mirage_qwen_routed_batch_scatter")==0 && driver.owner_batch_tokens){
    const auto valid=*static_cast<unsigned*>(args[2]);const auto* ordinals=static_cast<const std::uint16_t*>(args[3]);
    need(valid==driver.counts[driver.batch_gathers-1] && gx==8 && gy==valid && bx==256,
         "batch Owner scatter must preserve every gathered row");
    for(unsigned row=0;row<valid;++row){
      need(ordinals[row]==driver.owner_scatter_slots[row] && !driver.owner_scatter_seen[ordinals[row]],
           "batch Owner scatter must compact local selected-route indices, not sparse global ordinals");
      driver.owner_scatter_seen[ordinals[row]]=true;
    }
    for(unsigned row=valid;row<1024;++row)need(ordinals[row]==0,"unused scatter metadata is uninitialized");
  }else if(std::strcmp(name,"mirage_qwen_indirect_quantize")==0){
    const auto count=driver.owner_subset_count?driver.owner_subset_count:8;
    need(gx==4 && gy==count && gz==1 && bx==128 && by==1 && bz==1 && smem==0 &&
         *static_cast<unsigned*>(args[4])==512,"indirect quantizer must preserve512 scale rows while limiting the active grid");
    if(driver.owner_subset_count){
      constexpr unsigned expected[]{7,0,5,2,6,1,4,3};
      const auto* actual=static_cast<const std::uint32_t*>(args[6]);
      for(unsigned i=0;i<8;++i)need(actual[i]==(i<count?expected[i]:0),"Owner IDs lost local Route order or unused initialization");
    }
  }else if(std::strcmp(name,"mirage_qwen_indirect_swiglu")==0){
    const auto count=driver.owner_subset_count?driver.owner_subset_count:8;
    need(gx==count && gy==1 && gz==1 && bx==256 && by==1 && bz==1 && smem==0 &&
         *static_cast<unsigned*>(args[3])==512,"indirect SwiGLU must preserve512 scale rows while limiting the active grid");
  }else if(std::strcmp(name,"mirage_qwen_routed_reduce")==0 && driver.owner_reduction){
    need(gx==8 && gy==1 && gz==1 && bx==256 && by==1 && bz==1 && smem==0 &&
         *static_cast<unsigned*>(args[3])==1 && *static_cast<CUdeviceptr*>(args[0])==0x1000000 &&
         *static_cast<CUdeviceptr*>(args[1])==0x2000000 && *static_cast<CUdeviceptr*>(args[2])==0x3000000,
         "Head reduction must read compact original-order rows and original weights without an Owner partial sum");
  }else if(std::strcmp(name,"indirect_w13")==0 || std::strcmp(name,"indirect_w2")==0){
    ++driver.indirect_gemms;
    const bool down=std::strcmp(name,"indirect_w2")==0;
    const unsigned n=down?2048:1536,k=down?768:2048,packs=down?2:4;
    const unsigned active_rows=driver.owner_subset_count?driver.owner_subset_count*64:512;
    need(*static_cast<unsigned*>(args[7])==active_rows && *static_cast<unsigned*>(args[8])==n &&
         *static_cast<unsigned*>(args[9])==k && *static_cast<unsigned*>(args[10])==n,
         "indirect GEMM must retain one512-row contiguous activation/output domain");
    const auto* a=static_cast<CUtensorMap*>(args[13]);
    const auto* blocks=static_cast<CUtensorMap*>(args[14]);
    const auto* sfa=static_cast<CUtensorMap*>(args[15]);
    const auto* out=static_cast<CUtensorMap*>(args[16]);
    need(gx==48 && gy==1 && gz==1 && bx==384 && by==1 && bz==1 && smem==92672 &&
         reinterpret_cast<std::uintptr_t>(a)%128==0 && reinterpret_cast<std::uintptr_t>(blocks)%128==0 &&
         reinterpret_cast<std::uintptr_t>(sfa)%128==0 && reinterpret_cast<std::uintptr_t>(out)%128==0,
         "indirect GEMM launch geometry or by-value TMA alignment differs");
    need(a->opaque[1]==k && a->opaque[2]==512 && sfa->opaque[1]==512 && sfa->opaque[2]==packs &&
         sfa->opaque[3]==2048 && out->opaque[1]==n && out->opaque[2]==512,
         "indirect activation scale/TMA footprint is incomplete");
    for(unsigned ordinal=0;ordinal<8;++ordinal){
      const auto local=driver.owner_subset_count && ordinal>=driver.owner_subset_count?0:ordinal;
      const auto base=0x10000000+local*0x800000;
      need(blocks[ordinal].opaque[0]==base+(down?3170304:0) &&
           blocks[ordinal+8].opaque[0]==base+(down?4743168:3145728) &&
           blocks[ordinal].opaque[1]==k && blocks[ordinal].opaque[2]==n &&
           blocks[ordinal+8].opaque[1]==n && blocks[ordinal+8].opaque[2]==packs,
           "indirect descriptor must stay within each borrowed Block, not pretend weights are concatenated");
    }
#if MIRAGE_QWEN3_RESIDENT_AFFINE
  }else if(std::strcmp(name,"resident_w13")==0 || std::strcmp(name,"resident_w2")==0){
    const unsigned down=std::strcmp(name,"resident_w2")==0;
    const auto* maps=static_cast<const CUtensorMap*>(args[14]);
    need(reinterpret_cast<std::uintptr_t>(maps)%128==0 &&
         std::memcmp(maps,&driver.rank3_maps[down*2],256)==0,
         "affine launch must pass its two owned immutable rank3 maps by value");
#endif
  }else if(driver.batch_gathers && (std::strcmp(name,"w13")==0 || std::strcmp(name,"w2")==0)){
    ++driver.batch_gemms;
    need(*static_cast<unsigned*>(args[7])==driver.padded_rows[driver.batch_gathers-1],"grouped M differs from actual padded rows");
    if(driver.owner_batch_tokens){
      const bool down=std::strcmp(name,"w2")==0;
      const unsigned n=down?2048:1536,k=down?768:2048,packs=down?2:4,padded=driver.padded_rows[driver.batch_gathers-1];
      const auto base=0x10000000+driver.owner_current_expert*0x800000;
      const auto* a=static_cast<const CUtensorMap*>(args[13]);const auto* b=static_cast<const CUtensorMap*>(args[14]);
      const auto* sfa=static_cast<const CUtensorMap*>(args[15]);const auto* sfb=static_cast<const CUtensorMap*>(args[16]);
      const auto* cd=static_cast<const CUtensorMap*>(args[17]);
      need(gx==48 && bx==384 && smem==92672 && a->opaque[1]==k && a->opaque[2]==padded &&
           b->opaque[0]==base+(down?3170304:0) && b->opaque[1]==k && b->opaque[2]==n &&
           sfa->opaque[1]==padded && sfa->opaque[2]==packs && sfa->opaque[3]==padded*4 &&
           sfb->opaque[0]==base+(down?4743168:3145728) && sfb->opaque[1]==n && sfb->opaque[2]==packs &&
           cd->opaque[1]==n && cd->opaque[2]==padded,"batch Owner changed grouped geometry, scale footprint or independent Block views");
    }
  }
  driver.streams.at(driver.launches)=stream; return ++driver.launches==driver.fail_launch?1:0;
}
}
int main(){
  try{contracts_and_launch();malformed();batched_unique_expert_execution();owner_subset_requires_admitted_build();
    owner_batch_sparse_rows();owner_batch_fails_closed();owner_batch_reduce_fails_closed();
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
    owner_subset_rows_and_reduce();
    owner_subset_fails_closed();
    owner_reduce_fails_closed();
#endif
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
    resident_window_lifecycle();
#endif
  }
  catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
  std::cout<<"Qwen routed Plugin contract PASS (host Driver fixture; no CUDA numerical claim)\n";
}
