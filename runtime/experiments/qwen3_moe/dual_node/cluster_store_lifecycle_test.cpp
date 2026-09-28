// Host-only tests of the actual ClusterStore. Only the external Owner, CUDA
// Driver and connection establishment are substituted, as in the GLM test.
// Link the real PackageRuntime, route_wire, Peer file reader and transport.
// This is row-lifetime/ordering evidence, not Expert math or CUDA qualification.
#include "cluster_store.hpp"
#include "owner_executor.hpp"
#include "../../../modules/expert_transport/peer_connection.hpp"
#include <cuda.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace ct {
namespace d=mirage::experiments::qwen3_moe::dual_node;
namespace m=mirage::model_runtime_candidate;
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
template<class F> void rejected(F&& run,std::string_view reason){
  try{run();}catch(const std::runtime_error& error){
    if(std::string_view(error.what()).find(reason)==std::string_view::npos)
      throw std::runtime_error(std::string("rejection reason differs: ")+error.what());
    return;
  }
  throw std::runtime_error("expected ClusterStore rejection");
}
enum class AfterOwner {none,cancel,stop,deadline};
struct State {
  unsigned allocations{},allocation_calls{},owners{},owner_creates{},owner_calls{},shutdowns{},connections{};
  unsigned pushes{},readbacks{},uploads{},reductions{},context_drains{};
  const void* upload_source{};
  void* upload_destination{};
  std::size_t upload_bytes{};
  void* reduction_output{};
  unsigned reduction_tokens{};
  const std::uint32_t* expected_ids{};
  const void* expected_weights{};
  void* expected_output{};
  unsigned expected_tokens{},expected_unique{};
  unsigned fail_allocation{},owner_returns{};
  bool fail_owner_construction{},fail_reduction{};
  AfterOwner after_owner{AfterOwner::none};
  std::atomic_bool* cancelled{};
  d::ClusterStore* store{};
} state;
void complete(){
  if(state.upload_source){
    std::memcpy(state.upload_destination,state.upload_source,state.upload_bytes);
    state.upload_source=nullptr;
  }
  if(state.reduction_output){
    // Deliberately not Expert/reduction arithmetic: observe a row marker only.
    const auto* rows=static_cast<const std::byte*>(state.upload_destination);
    auto* output=static_cast<std::byte*>(state.reduction_output);
    for(unsigned token=0;token<state.reduction_tokens;++token)
      std::fill_n(output+token*d::hidden_bytes,d::hidden_bytes,rows[token*8*d::hidden_bytes]);
    state.reduction_output=nullptr;
  }
}
void retired(){
  check(!state.allocations && !state.owners && !state.pushes && !state.upload_source &&
        !state.reduction_output && !state.connections,"ClusterStore resources did not retire");
}
} // namespace ct

CUresult cuCtxGetCurrent(CUcontext* out){*out=&ct::state;return CUDA_SUCCESS;}
CUresult cuCtxPushCurrent(CUcontext context){
  if(context!=&ct::state)return 1;
  ++ct::state.pushes;return CUDA_SUCCESS;
}
CUresult cuCtxPopCurrent(CUcontext* out){
  if(!ct::state.pushes)return 1;
  --ct::state.pushes;*out=&ct::state;return CUDA_SUCCESS;
}
CUresult cuCtxSynchronize(){++ct::state.context_drains;ct::complete();return CUDA_SUCCESS;}
CUresult cuStreamSynchronize(CUstream){ct::complete();return CUDA_SUCCESS;}
CUresult cuMemAlloc(CUdeviceptr* out,std::size_t bytes){
  if(++ct::state.allocation_calls==ct::state.fail_allocation)return 1;
  auto* value=std::malloc(bytes);
  if(!value)return 1;
  *out=reinterpret_cast<CUdeviceptr>(value);++ct::state.allocations;return CUDA_SUCCESS;
}
CUresult cuMemFree(CUdeviceptr value){
  ct::check(!ct::state.upload_source && !ct::state.reduction_output,"device rows freed before completion");
  std::free(reinterpret_cast<void*>(value));--ct::state.allocations;return CUDA_SUCCESS;
}
CUresult cuMemHostAlloc(void** out,std::size_t bytes,unsigned){
  if(++ct::state.allocation_calls==ct::state.fail_allocation)return 1;
  *out=std::malloc(bytes);
  if(!*out)return 1;
  ++ct::state.allocations;return CUDA_SUCCESS;
}
CUresult cuMemFreeHost(void* value){
  ct::check(!ct::state.upload_source,"borrowed staging freed before completion");
  std::free(value);--ct::state.allocations;return CUDA_SUCCESS;
}
CUresult cuMemcpyDtoHAsync(void* out,CUdeviceptr in,std::size_t bytes,CUstream){
  ++ct::state.readbacks;std::memcpy(out,reinterpret_cast<const void*>(in),bytes);return CUDA_SUCCESS;
}
CUresult cuMemcpyHtoDAsync(CUdeviceptr out,const void* in,std::size_t bytes,CUstream){
  if(ct::state.upload_source)return 1;
  ++ct::state.uploads;ct::state.upload_source=in;ct::state.upload_bytes=bytes;
  ct::state.upload_destination=reinterpret_cast<void*>(out);return CUDA_SUCCESS;
}

namespace mirage::experiments::qwen3_moe::dual_node {
class LifecycleOwner {
 public:
  LifecycleOwner(std::unique_ptr<PackageRuntime> pool,std::span<const std::uint32_t> layers,
                 std::uint32_t owner,std::uint32_t owners){
    ct::check(!pool && owner==0 && owners==1 && layers.size()==48,"N1 Owner construction differs");
    ct::check(!ct::state.fail_owner_construction,"injected Owner construction failure");
    ++ct::state.owners;++ct::state.owner_creates;
  }
  LifecycleOwner(const std::filesystem::path&,std::span<const std::uint32_t>,std::uint32_t,std::uint32_t){
    throw std::runtime_error("Worker execution is outside this N1 fixture");
  }
  ~LifecycleOwner(){
    ct::check(!ct::state.upload_source && !ct::state.reduction_output,"Owner destroyed before Head completion");
    --ct::state.owners;
  }
  std::array<std::byte,16> device_uuid() const{return {};}
  ExpertPoolRuntimeContractV1 contract() const{return {"fixture","sm_121","fixture",4096,expert_block_bytes,44844,1024,true};}
  void validate_routed_node(const ResidentNodeDescriptorV1& node,const RoutedDomainDescriptorV1& domain) const{
    ct::check(node.input_count==3 && node.output_count==1 && domain.layer_id==3 &&
      domain.top_k==8 && domain.expert_count==128,"Owner node admission differs");
  }
  OwnerMetrics execute(std::uint32_t layer,std::uint32_t tokens,std::span<const Route> routes,
      std::span<const std::byte> hidden,std::span<std::byte> outputs,const std::atomic_bool& cancelled){
    ++ct::state.owner_calls;
    ct::check(layer==3 && tokens==ct::state.expected_tokens && routes.size()==tokens*8 &&
      hidden.size()==tokens*hidden_bytes && outputs.size()==routes.size()*hidden_bytes && !cancelled.load(),
      "N1 Owner must receive full actual token/route shape");
    ct::check(unique_experts(routes,tokens)==ct::state.expected_unique,"unique Demand differs from token-route count");
    for(std::size_t i=0;i<routes.size();++i){
      ct::check(routes[i].ordinal==i && routes[i].expert_id==ct::state.expected_ids[i],"Owner lost original route order");
      const auto marker=std::byte(routes[i].expert_id)^hidden[(i/8)*hidden_bytes];
      std::fill_n(outputs.data()+i*hidden_bytes,hidden_bytes,marker);
    }
    // Finish all row work, then change external state immediately before
    // returning to the Store. Its post-Owner guards must still reject commit.
    ++ct::state.owner_returns;
    switch(ct::state.after_owner){
      case ct::AfterOwner::none:break;
      case ct::AfterOwner::cancel:ct::state.cancelled->store(true);break;
      case ct::AfterOwner::stop:ct::state.store->shutdown();break;
      case ct::AfterOwner::deadline:
        // Real steady-clock deadline, not a replacement for Store time code.
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));break;
    }
    return {0,0,ct::state.expected_unique,0,0};
  }
  KernelStatusV1 reduce(const void* rows,const void* weights,void* output,std::uint32_t tokens,void* stream) noexcept{
    if(!ct::state.upload_source || rows!=ct::state.upload_destination ||
       ct::state.upload_bytes!=tokens*8*hidden_bytes || weights!=ct::state.expected_weights ||
       output!=ct::state.expected_output || stream!=&ct::state || tokens!=ct::state.expected_tokens)
      return KernelStatusV1::invalid_launch;
    ++ct::state.reductions;
    if(ct::state.fail_reduction)return KernelStatusV1::launch_failure;
    ct::state.reduction_output=output;ct::state.reduction_tokens=tokens;
    return KernelStatusV1::success;
  }
  void shutdown() noexcept{++ct::state.shutdowns;}
};
} // namespace mirage::experiments::qwen3_moe::dual_node
namespace mirage::expert_transport {
class LifecyclePeer {
 public:
  LifecyclePeer(bool,const PeerEndpoint&,expert_transport::Deadline,const std::atomic_bool&){
    ++ct::state.connections;throw std::runtime_error("N1 must not establish a Peer");
  }
  int fd() const{return -1;}
  void close() noexcept{}
};
} // namespace mirage::expert_transport

// All headers precede these external substitutions. No Store statement,
// Runtime ABI, route codec, file reader or transport method is replaced.
#define OwnerExecutor LifecycleOwner
#define PeerConnection LifecyclePeer
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
#include "cluster_store.cpp"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#undef PeerConnection
#undef OwnerExecutor

namespace ct {
using Json=nlohmann::json;
struct Fixture {
  std::filesystem::path root;
  m::PlanSpec plan{};
  Json deployment;
  std::unique_ptr<d::ClusterStore> store;
  mirage::ResidentNodeDescriptorV1 node{};
  mirage::RoutedDomainDescriptorV1 domain{3,0,128,8};
  std::array<std::uint32_t,16> ids{127,2,63,4,95,6,31,8,2,10,63,12,95,14,31,16};
  std::array<mirage::ExpertKey,12> demand{{{3,127},{3,2},{3,63},{3,4},{3,95},{3,6},
                                        {3,31},{3,8},{3,10},{3,12},{3,14},{3,16}}};
  std::array<std::byte,2*d::hidden_bytes> hidden{},output{};
  std::array<float,16> weights{};
  const void* inputs[3]{hidden.data(),ids.data(),weights.data()};
  void* outputs[1]{output.data()};
  std::atomic_bool cancelled{false};
  Fixture(){
    retired();state={};
    auto name=(std::filesystem::temp_directory_path()/"mirage-qwen-cluster-life.XXXXXX").string();
    check(::mkdtemp(name.data()),"mkdtemp failed");root=std::filesystem::canonical(name);
    try{
      write("activation","activation");write("key",std::string(32,'Z'));
      deployment={{"schema_version",1},{"connection",std::string(64,'1')},
        {"owners",Json::array({{{"rank",0},{"ip","10.1.0.1"},{"port",0},
          {"activation_sha256",mirage::detail::sha256_hex(std::string("activation"))},
          {"gpu_uuid_hex",std::string(32,'0')}}})},
        {"domains",Json::array()},{"positions",8},{"sessions",2},{"timeout_ms",1000}};
      plan.max_positions=8;plan.max_sessions=2;
      for(unsigned layer=0;layer<48;++layer){
        deployment["domains"].push_back({{"layer",layer},{"node",100+layer}});
        plan.routed_domains.push_back({"fixture",layer,0,100+layer,0,0,0,128,8,"fixture","fixture",0});
      }
      node.input_count=3;node.output_count=1;
      std::fill_n(hidden.data(),d::hidden_bytes,std::byte{0x5a});
      std::fill_n(hidden.data()+d::hidden_bytes,d::hidden_bytes,std::byte{0x3c});
      output.fill(std::byte{0xa5});weights.fill(0.125F);
      state.expected_ids=ids.data();state.expected_weights=weights.data();state.expected_output=output.data();
    }catch(...){cleanup();throw;}
  }
  ~Fixture(){cleanup();}
  void write(const char* name,const std::string& bytes){
    std::ofstream file(root/name,std::ios::binary|std::ios::trunc);file.write(bytes.data(),bytes.size());file.close();
    check(file.good() && ::chmod((root/name).c_str(),0600)==0,"fixture write failed");
  }
  void activate(){
    write("deployment",deployment.dump());
    store=std::make_unique<d::ClusterStore>(nullptr,plan,root/"activation",root/"deployment",root/"key");
    state.store=store.get();state.cancelled=&cancelled;
    store->validate_routed_node(node,domain);
  }
  m::RoutedDispatch request(unsigned tokens){
    state.expected_tokens=tokens;state.expected_unique=tokens==1?8:12;
    m::RoutedDispatch result{};
    result.launch.descriptor=&node;result.launch.inputs=inputs;result.launch.outputs=outputs;
    result.launch.tokens=tokens;result.launch.session_id=11;result.launch.position=0;result.launch.stream=&state;
    result.domain=&domain;result.route_ids=std::span(ids).first(tokens*8);
    result.demand=std::span(demand).first(state.expected_unique);return result;
  }
  void cleanup() noexcept{
    store.reset();for(const auto* name:{"activation","key","deployment"})::unlink((root/name).c_str());
    ::rmdir(root.c_str());
  }
};
void check_rows(const void* rows,unsigned tokens){
  constexpr std::array<unsigned char,16> markers{0x25,0x58,0x65,0x5e,0x05,0x5c,0x45,0x52,
                                                0x3e,0x36,0x03,0x30,0x63,0x32,0x23,0x2c};
  const auto* bytes=static_cast<const std::byte*>(rows);
  for(unsigned route=0;route<tokens*8;++route)
    check(std::all_of(bytes+route*d::hidden_bytes,bytes+(route+1)*d::hidden_bytes,
      [&](auto value){return value==std::byte(markers[route]);}),"Head changed original unweighted row ordering/lifetime");
}
void local_dispatch_retains_staging_until_completion_and_release(){
  Fixture f;f.activate();
  check(state.owners==1 && state.allocations==2 && f.store->contract().session_capacity==2,"activation resources differ");
  const void* staging{};
  for(unsigned tokens:{1U,2U}){
    auto request=f.request(tokens);f.store->dispatch_routed(0,request,f.cancelled);
    check(state.upload_source && state.owner_calls==tokens && state.uploads==tokens && state.reductions==tokens,
      "dispatch must retain an asynchronous row upload and Head reduction");
    if(staging)check(staging==state.upload_source,"completed dispatch did not reuse bounded staging");
    staging=state.upload_source;check_rows(staging,tokens);
    check(state.allocation_calls==2 && !state.connections,"N1 dispatch allocated device resources or contacted a Peer");
    f.store->release(1); // An unrelated idle session cannot release slot0's borrow.
    rejected([&]{f.store->dispatch_routed(1,request,f.cancelled);},"previous cluster step has not retired");
    rejected([&]{static_cast<void>(f.store->statistics());},"completed forward");
    rejected([&]{f.store->finish();},"before retirement");
    check(state.owner_calls==tokens && state.readbacks==tokens && state.upload_source==staging,
      "pending dispatch overwrote in-flight staging");
    complete();check_rows(state.upload_destination,tokens);
    rejected([&]{f.store->dispatch_routed(0,request,f.cancelled);},"previous cluster step has not retired");
    f.store->release(0);
    auto report=Json::parse(f.store->statistics());
    check(report.at("calls")==tokens && report.at("owners").size()==1 &&
      report.at("owners")[0].at("routes")== (tokens==1?8:24) &&
      report.at("owners")[0].at("hit_experts")== (tokens==1?8:20),"route and unique-Expert totals were conflated");
  }
  f.store->finish();check(Json::parse(f.store->statistics()).at("authenticated_close")==true,"N1 finish differs");
  f.store.reset();retired();check(state.context_drains==1,"destruction did not drain the owned context");
}
void owner_return_cannot_commit_after_cancel_stop_or_deadline(){
  for(auto event:{AfterOwner::cancel,AfterOwner::stop,AfterOwner::deadline}){
    Fixture f;f.activate();auto request=f.request(2);state.after_owner=event;
    const auto expected=event==AfterOwner::cancel?m::ExpertStoreErrorCode::cancelled:
      event==AfterOwner::stop?m::ExpertStoreErrorCode::shutting_down:m::ExpertStoreErrorCode::io_failure;
    bool refused=false;
    try{f.store->dispatch_routed(0,request,f.cancelled);}
    catch(const m::ExpertStoreError& error){
      check(error.code()==expected && std::string_view(error.what()).find("before reduction")!=std::string_view::npos,
        "post-Owner failure code/timing differs");refused=true;
    }
    check(refused && state.owner_calls==1 && state.owner_returns==1 && state.readbacks==1 &&
      !state.uploads && !state.reductions && !state.upload_source && !state.reduction_output &&
      !state.pushes && state.allocations==2 && state.owners==1,
      "post-Owner failure uploaded/reduced partial results or retired live resources");
    check(std::all_of(f.output.begin(),f.output.end(),[](auto b){return b==std::byte{0xa5};}),
      "post-Owner failure changed caller output");
    f.store->release(1);
    rejected([&]{f.store->dispatch_routed(1,request,f.cancelled);},"previous cluster step has not retired");
    f.store->release(0);f.cancelled=false;state.after_owner=AfterOwner::none;
    rejected([&]{f.store->dispatch_routed(0,request,f.cancelled);},"not dispatchable");
    rejected([&]{static_cast<void>(f.store->statistics());},"completed forward");
    rejected([&]{f.store->finish();},"after failure");
    f.store.reset();retired();
  }
}
void invalid_routes_and_shapes_do_not_reach_owner_or_device_copies(){
  for(unsigned fault=0;fault<23;++fault){
    Fixture f;f.activate();auto request=f.request(2);auto other_node=f.node;
    std::size_t slot=0;const char* reason="shape differs";
    switch(fault){
      case 0:request.route_ids={};break;
      case 1:request.route_ids=request.route_ids.first(15);break;
      case 2:request.demand={};reason="demand/route mismatch";break;
      case 3:f.demand[1]=f.demand[0];reason="demand/route mismatch";break;
      case 4:request=f.request(1);request.demand=f.demand;reason="extra demand Expert";break;
      case 5:f.ids[0]=128;reason="Expert outside domain";break;
      case 6:f.ids[1]=f.ids[0];reason="duplicate Expert in token";break;
      case 7:f.demand[0].layer_id=4;reason="demand/route mismatch";break;
      case 8:request.launch.tokens=0;break;
      case 9:request.launch.tokens=1025;break;
      case 10:request.launch.tokens=std::numeric_limits<std::size_t>::max();break;
      case 11:request.launch.position=8;break;
      case 12:request.launch.position=7;break;
      case 13:slot=2;break;
      case 14:request.domain=nullptr;break;
      case 15:request.launch.descriptor=&other_node;reason="node not admitted";break;
      case 16:f.domain.top_k=7;reason="node not admitted";break;
      case 17:f.domain.expert_count=129;reason="node not admitted";break;
      case 18:f.inputs[0]=nullptr;reason="missing routed operand";break;
      case 19:f.outputs[0]=nullptr;reason="missing routed operand";break;
      case 20:request.launch.inputs=nullptr;break;
      case 21:request.launch.stream=nullptr;break;
      case 22:f.domain.expert_id_start=1;reason="node not admitted";break;
    }
    rejected([&]{f.store->dispatch_routed(slot,request,f.cancelled);},reason);
    check(!state.owner_calls && !state.readbacks && !state.uploads && !state.reductions &&
      !state.upload_source && !state.pushes && state.allocation_calls==2,
      "invalid dispatch reached Owner/copies or changed bounded resources");
    check(std::all_of(f.output.begin(),f.output.end(),[](auto b){return b==std::byte{0xa5};}),
      "invalid dispatch changed caller output");
    rejected([&]{static_cast<void>(f.store->statistics());},"completed forward");
    f.store.reset();retired();
  }
}
void partial_construction_retires_every_acquired_resource(){
  constexpr std::array<const char*,8> reasons{"one or two Owners","deployment/Plan differ",
    "routed Plan node differs","activation SHA differs","Owner construction failure",
    "Head GPU differs","Head rows allocation failed","Head staging allocation failed"};
  for(unsigned fault=0;fault<reasons.size();++fault){
    Fixture f;
    switch(fault){
      case 0:f.deployment["owners"]=Json::array();break;
      case 1:f.plan.max_positions=7;break;
      case 2:f.plan.routed_domains[0].expert_pool=1;break;
      case 3:f.deployment["owners"][0]["activation_sha256"]=std::string(64,'2');break;
      case 4:state.fail_owner_construction=true;break;
      case 5:f.deployment["owners"][0]["gpu_uuid_hex"]=std::string(32,'1');break;
      case 6:state.fail_allocation=1;break;
      case 7:state.fail_allocation=2;break;
    }
    rejected([&]{f.activate();},reasons[fault]);retired();
    check(!f.store && !state.owner_calls && !state.readbacks && !state.uploads && !state.reductions &&
      state.owner_creates==(fault>=5?1U:0U) && state.context_drains==(fault>=4?1U:0U) &&
      state.allocation_calls==(fault>=6?fault-5:0),"partial activation skipped admission or leaked resources");
  }
}
void destruction_drains_deferred_upload_even_after_reduce_failure(){
  for(bool fail:{false,true}){
    Fixture f;f.activate();auto request=f.request(2);state.fail_reduction=fail;
    if(fail)rejected([&]{f.store->dispatch_routed(0,request,f.cancelled);},"fixed-order reduction failed");
    else f.store->dispatch_routed(0,request,f.cancelled);
    check(state.upload_source && state.uploads==1 && state.reductions==1 && state.allocations==2 &&
      state.owners==1 && !state.context_drains,"dispatch freed or synchronously retired deferred Head work");
    check_rows(state.upload_source,2);
    f.store.reset(); // No explicit completion/release: destruction must drain first.
    retired();check(state.context_drains==1,"destructor did not complete pending upload before retirement");
    if(fail)check(std::all_of(f.output.begin(),f.output.end(),[](auto b){return b==std::byte{0xa5};}),
      "failed reduction committed caller output during destruction");
    else check(f.output.front()==std::byte{0x25} && f.output[d::hidden_bytes]==std::byte{0x3e},
      "destruction lost deferred row data before completion");
  }
}
} // namespace ct

int main(){
  try{
    ct::local_dispatch_retains_staging_until_completion_and_release();
    ct::owner_return_cannot_commit_after_cancel_stop_or_deadline();
    ct::invalid_routes_and_shapes_do_not_reach_owner_or_device_copies();
    ct::partial_construction_retires_every_acquired_resource();
    ct::destruction_drains_deferred_upload_even_after_reduce_failure();
    std::cout<<"Qwen ClusterStore host lifecycle PASS; actual Owner/Package/CUDA qualification=false\n";return 0;
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
