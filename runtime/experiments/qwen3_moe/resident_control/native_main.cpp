// Native composition for the complete resident engine control. No checkpoint,
// tokenizer, Python or vLLM online dependency. Not a second ModelRuntime.
#include "generation.hpp"
#include "model_package_loader.hpp"
#include "package_runtime_adapter.hpp"
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "../dual_node/cluster_store.hpp"
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
#include "resident_decode_store.hpp"
#endif
#include "strict_json.hpp"
#include "sha256.hpp"
#include "mirage/backends/qwen3_moe_resident/basic_plugin.hpp"
#include "mirage/backends/qwen3_moe_resident/linear_plugin.hpp"
#include "mirage/backends/qwen3_moe_resident/gqa_plugin.hpp"
#include "mirage/backends/qwen3_moe_resident/qk_rope_plugin.hpp"
#include "mirage/backends/qwen3_moe_resident/routed_plugin.hpp"
#include <cuda.h>
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#include <array>
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <csignal>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace model = mirage::model_runtime_candidate;
namespace gpu = model::cuda;
namespace native = mirage::backends::qwen3_moe_resident;
namespace gen = mirage::experiments::full_target_runtime;
namespace dual = mirage::experiments::qwen3_moe::dual_node;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace {
void require(bool value, const char* why) { if (!value) throw std::runtime_error(why); }
std::uint64_t elapsed(Clock::time_point start) {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());
}
struct Context {
  CUdevice device{};
  CUcontext context{};
  Context() {
    require(cuInit(0)==CUDA_SUCCESS && cuDeviceGet(&device,0)==CUDA_SUCCESS, "CUDA device unavailable");
    int major{}, minor{}, sms{};
    require(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device)==CUDA_SUCCESS &&
            cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device)==CUDA_SUCCESS &&
            cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device)==CUDA_SUCCESS &&
            major==12 && minor==1 && sms==48, "control requires the admitted GB10 device");
    require(cuDevicePrimaryCtxRetain(&context,device)==CUDA_SUCCESS, "retain primary CUDA context");
    if(cuCtxPushCurrent(context)!=CUDA_SUCCESS) {
      if(cuDevicePrimaryCtxRelease(device)!=CUDA_SUCCESS) std::terminate();
      throw std::runtime_error("push CUDA context");
    }
  }
  ~Context() {
    CUcontext current{};
    if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=context || cuCtxSynchronize()!=CUDA_SUCCESS ||
       cuCtxPopCurrent(&current)!=CUDA_SUCCESS || current!=context ||
       cuDevicePrimaryCtxRelease(device)!=CUDA_SUCCESS) std::terminate();
  }
};
struct ResidentCopyAudit {
  std::atomic_size_t live_bytes{0};
  std::size_t copied_bytes{0};
  bool byte_verified{false};
};
struct DeviceResidentOwner {
  std::shared_ptr<Context> context;
  std::shared_ptr<ResidentCopyAudit> audit;
  CUdeviceptr base{};
  std::size_t allocation_bytes{};
  bool accounted{false};
  ~DeviceResidentOwner(){
    if(!base)return;
    CUcontext current{};
    if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS)std::terminate();
    const bool push=current!=context->context;
    if(push && cuCtxPushCurrent(context->context)!=CUDA_SUCCESS)std::terminate();
    if(cuMemFree(base)!=CUDA_SUCCESS)std::terminate();
    if(accounted)audit->live_bytes.fetch_sub(allocation_bytes);
    if(push && (cuCtxPopCurrent(&current)!=CUDA_SUCCESS || current!=context->context))std::terminate();
  }
};
volatile std::sig_atomic_t interrupted{};
void stop(int) noexcept { interrupted=1; }
struct Signals {
  using Handler=void(*)(int);
  Handler interrupt{}, terminate{};
  Signals() {
    interrupted=0;
    interrupt=std::signal(SIGINT,stop);
    require(interrupt!=SIG_ERR,"install SIGINT handler");
    terminate=std::signal(SIGTERM,stop);
    if(terminate==SIG_ERR) {
      if(std::signal(SIGINT,interrupt)==SIG_ERR) std::terminate();
      throw std::runtime_error("install SIGTERM handler");
    }
  }
  ~Signals() {
    if(std::signal(SIGINT,interrupt)==SIG_ERR || std::signal(SIGTERM,terminate)==SIG_ERR) std::terminate();
  }
};
// Test-composition capture boundary only; no Runtime/Plugin or math change.
struct ProfileRange {
  bool active{};
  ProfileRange(const ProfileRange&)=delete;
  ProfileRange& operator=(const ProfileRange&)=delete;
  explicit ProfileRange(bool enabled) {
    if(enabled){require(cudaProfilerStart()==cudaSuccess,"CUDA profiler start failed");active=true;}
  }
  void stop(){
    if(active){active=false;require(cudaProfilerStop()==cudaSuccess,"CUDA profiler stop failed");}
  }
  ~ProfileRange(){if(active)static_cast<void>(cudaProfilerStop());}
};
struct Io {
  Clock::time_point start{};
  std::size_t prompt_size{}, completed{};
  std::uint64_t first_token_ns{};
  bool range{};
  std::size_t active_tokens{1};
  mirage::PackageRuntime* pool{};
  std::optional<mirage::RuntimeSnapshot> after_prefill{};
  dual::ClusterStore* cluster{};
  std::optional<std::string> cluster_after_prefill{};
  ~Io() { if(range) nvtxRangePop(); }
  static bool write(void* opaque,void* target,std::int64_t value) noexcept {
    return write_span(opaque,target,&value,1);
  }
  static bool write_span(void* opaque,void* target,const std::int64_t* values,std::size_t count) noexcept {
    auto& self=*static_cast<Io*>(opaque);
    if(self.range || !count || count>1024) return false;
    nvtxRangePushA(self.completed<self.prompt_size ? "mirage.control.prefill" : "mirage.control.decode");
    self.range=true;
    self.active_tokens=count;
    return cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(target),values,count*sizeof(*values))==CUDA_SUCCESS;
  }
  static bool sync(void*) noexcept { return cuCtxSynchronize()==CUDA_SUCCESS; }
  static bool read(void* opaque,const void* source,std::int64_t* value) noexcept {
    auto& self=*static_cast<Io*>(opaque);
    if(!self.range) return false;
    const bool ok=cuMemcpyDtoH(value,reinterpret_cast<CUdeviceptr>(source),sizeof(*value))==CUDA_SUCCESS;
    nvtxRangePop(); self.range=false;
    if(ok) {
      self.completed+=self.active_tokens;
      if(self.completed==self.prompt_size){
        self.first_token_ns=elapsed(self.start);
        if(self.pool){
          try{
            self.after_prefill=self.pool->snapshot();
            if(self.cluster)self.cluster_after_prefill=self.cluster->statistics();
          }
          catch(...){return false;}
        }
      }
    }
    return ok;
  }
  static bool cancelled(void*) noexcept { return interrupted!=0; }
};
template<class Input>
void resident(mirage::KernelRegistry& registry,const mirage::ResidentKernelPluginV1& plugin,
              const std::shared_ptr<Context>& context) {
  registry.register_resident_plugin(plugin,std::make_shared<const Input>(Input{context->context,context}));
}
Json pool_snapshot(const mirage::RuntimeSnapshot& s) {
  return {{"expert_pages",s.expert_pages},{"arena_slots",s.arena_slots},{"arena_slot_bytes",s.arena_slot_bytes},
          {"ready_pages",s.ready_pages},{"pinned_pages",s.pinned_pages},{"loading_pages",s.loading_pages},
          {"activation_prewarm_reads",s.activation_prewarm_reads},{"acquisitions",s.acquisitions},
          {"faults",s.faults},{"coalesced_faults",s.coalesced_faults},
          {"filesystem_reads",s.filesystem_reads},{"filesystem_bytes",s.filesystem_bytes},
          {"io_mode",std::string(s.io_mode)},{"fixed_files",s.fixed_files},{"fixed_buffers",s.fixed_buffers}};
}
Json progress(const gen::Progress& p) {
  Json steps=Json::array();
  std::uint64_t prefill{}, decode{};
  for(const auto& s:p.steps) {
    const bool is_prefill=s.phase==gen::Phase::prefill;
    (is_prefill?prefill:decode)+=s.elapsed_ns;
    steps.push_back({{"phase",is_prefill?"prefill":"decode"},{"position",s.position},
                     {"input_token",s.input_token},{"greedy",s.greedy},{"greedy_available",s.greedy_available},
                     {"elapsed_ns",s.elapsed_ns},{"tokens",s.tokens}});
  }
  return {{"complete",p.complete},{"generated_ids",p.generated_ids},{"steps",std::move(steps)},
          {"prefill_forward_sum_ns",prefill},{"decode_forward_sum_ns",decode},
          {"prefill_steps",p.prefill_steps},{"prefill_tokens",p.prefill_tokens},{"decode_steps",p.decode_steps}};
}
std::size_t integer(const Json& value,std::size_t maximum) {
  require(value.is_number_integer() && value>=0 && value<=maximum,"request integer is invalid");
  return value.get<std::size_t>();
}
std::vector<std::int64_t> ids(const Json& value,std::size_t maximum) {
  require(value.is_array() && value.size()<=maximum,"request token array exceeds bound");
  std::vector<std::int64_t> result;
  result.reserve(value.size());
  for(const auto& item:value) result.push_back(static_cast<std::int64_t>(integer(item,INT64_MAX)));
  return result;
}
void execute(const std::filesystem::path& activation,const Json& request,Json& report,gen::Progress& current,
             const std::filesystem::path& deployment={},const std::filesystem::path& keyfile={}) {
  require(request.is_object() && request.contains("prompt_ids") && request.contains("max_new_tokens"),
          "request requires prompt_ids and max_new_tokens");
  for(const auto& [key,value]:request.items()) {
    static_cast<void>(value);
    require(key=="prompt_ids" || key=="max_new_tokens" || key=="eos_ids" || key=="reset_replays" ||
            key=="prefill_chunk_tokens" || key=="host_memory_policy" || key=="resident_storage" ||
            key=="expert_storage" || key=="device_routes" || key=="decode_graph" ||
            key=="residency" || key=="profile_warm_replay", "unknown request field");
  }
  const auto prompt=ids(request.at("prompt_ids"),8192);
  const auto eos=ids(request.value("eos_ids",Json::array()),256);
  const auto count=integer(request.at("max_new_tokens"),8192);
  const auto resets=integer(request.value("reset_replays",Json(0)),2);
  const auto chunk=integer(request.value("prefill_chunk_tokens",Json(1)),1024);
  require(chunk>0,"prefill chunk must be positive");
  const auto policy_name=request.value("host_memory_policy",Json("pinned"));
  require(policy_name.is_string() && (policy_name=="pinned" || policy_name=="registered"),
          "host memory policy must be pinned or registered");
  const auto policy=policy_name=="registered"?gpu::HostMemoryPolicy::registered:gpu::HostMemoryPolicy::pinned;
  report["host_memory_policy"]=policy_name;
  report["host_policy_scope"]="ExecutionPlatform host-visible allocations: Resident Pack and route buffers; Expert Arena unchanged";
  const auto storage=request.value("resident_storage",Json("mapped"));
  require(storage.is_string() && (storage=="mapped" || storage=="device-copy"),"resident storage must be mapped or device-copy");
  report["resident_storage"]=storage;
  const auto expert_storage=request.value("expert_storage",Json("mapped"));
  require(expert_storage.is_string() && (expert_storage=="mapped" || expert_storage=="device-copy"),
          "expert storage must be mapped or device-copy");
  report["expert_storage"]=expert_storage;
  const auto device_routes=request.value("device_routes",Json("off"));
  require(device_routes.is_string() && (device_routes=="off" || device_routes=="layer0" || device_routes=="all"),
          "device_routes must be off, layer0 or all");
#ifndef MIRAGE_QWEN3_RESIDENT_ROUTED
  require(device_routes=="off","device routes require the admitted resident routing build");
#endif
  report["device_routes"]=device_routes;
  const auto decode_graph=request.value("decode_graph",Json(false));
  require(decode_graph.is_boolean(),"decode_graph must be boolean");
  require(!decode_graph.get<bool>() || device_routes=="all",
          "decode_graph requires all routed domains to be device resident");
  report["decode_graph"]=decode_graph;
  const auto residency=request.value("residency",Json("full"));
  require(residency.is_string() && (residency=="full" || residency=="demand"),"residency must be full or demand");
  const bool demand=residency=="demand";
  require(deployment.empty() || demand,"Owner control requires bounded demand mode");
  require(!demand || (device_routes=="off" && !decode_graph.get<bool>() && expert_storage=="mapped"),
          "demand residency requires exact CPU demand, mapped Expert Arena and no resident Graph");
  report["residency"]=residency;
  const auto profile=request.value("profile_warm_replay",Json(false));
  require(profile.is_boolean(),"profile_warm_replay must be boolean");
  require(!profile.get<bool>() || (!demand && decode_graph.get<bool>() && resets==1 &&
          prompt.size()==1024 && count==16 && chunk==1024 && eos.empty()),
          "matched profile requires full Graph,1024/16,one reset and1024 Prefill chunk");
  report["profile_warm_replay"]=profile;
  report["prefill_mode"]=chunk==1?"serial-M1":"chunked";
  require(!prompt.empty() && count && prompt.size()+count-1<=8192,"request exceeds admitted control extent");
  const auto start=Clock::now();
  auto context=std::make_shared<Context>();
  for(const auto& [name,attribute]:std::array<std::pair<const char*,CUdevice_attribute>,5>{{
       {"integrated",CU_DEVICE_ATTRIBUTE_INTEGRATED},
       {"host_register_supported",CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED},
       {"pageable_memory_access",CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS},
       {"pageable_memory_access_uses_host_page_tables",CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES},
       {"concurrent_managed_access",CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS}}}){
    int value{};
    report["cuda_memory_capabilities"][name]=cuDeviceGetAttribute(&value,attribute,context->device)==CUDA_SUCCESS
        ?Json(value):Json(nullptr);
  }
  auto platform=std::make_shared<gpu::CudaExecutionPlatform>(gpu::make_cuda_runtime_api(policy));
  auto copy_audit=std::make_shared<ResidentCopyAudit>();
  model::ResidentImageFactory resident_factory;
  if(storage=="device-copy"){
    // Explicit activation-only ceiling, not a hidden second image or a change
    // to the model's physical weight layout. Loader retains source/FD ownership.
    resident_factory.additional_allocation_bytes=3ULL*1024*1024*1024;
    resident_factory.activate=[context,copy_audit](std::span<const std::byte> bytes,std::size_t alignment){
      constexpr std::size_t budget=3ULL*1024*1024*1024;
      require(alignment && !(alignment&(alignment-1)) && alignment<=budget-65536-sizeof(DeviceResidentOwner) &&
              bytes.size()<=budget-alignment-65536-sizeof(DeviceResidentOwner),
              "device Resident image exceeds the reserved activation budget");
      auto owner=std::make_shared<DeviceResidentOwner>();owner->context=context;owner->audit=copy_audit;
      owner->allocation_bytes=bytes.size()+alignment-1;
      require(cuMemAlloc(&owner->base,owner->allocation_bytes)==CUDA_SUCCESS && owner->base,
              "device Resident allocation failed");
      copy_audit->live_bytes.fetch_add(owner->allocation_bytes);
      owner->accounted=true;
      const auto address=(owner->base+alignment-1)&~static_cast<CUdeviceptr>(alignment-1);
      require(cuMemcpyHtoD(address,bytes.data(),bytes.size())==CUDA_SUCCESS,"device Resident upload failed");
      std::array<std::byte,65536> observed{};
      for(std::size_t offset=0;offset<bytes.size();offset+=observed.size()){
        const auto count=std::min(observed.size(),bytes.size()-offset);
        require(cuMemcpyDtoH(observed.data(),address+offset,count)==CUDA_SUCCESS &&
                std::memcmp(observed.data(),bytes.data()+offset,count)==0,"device Resident copy differs");
      }
      copy_audit->copied_bytes=bytes.size();copy_audit->byte_verified=true;
      return model::ResidentImage{reinterpret_cast<void*>(address),bytes.size(),owner};
    };
  }
  {
    mirage::KernelRegistry registry;
    resident<native::BasicActivationInput>(registry,native::basic_plugin(),context);
    resident<native::LinearActivationInput>(registry,native::linear_plugin(),context);
    resident<native::QkRopeActivationInput>(registry,native::qk_rope_plugin(),context);
    resident<native::GqaActivationInput>(registry,native::gqa_plugin(),context);
    registry.register_routed_expert_plugin(native::routed_plugin(),
        std::make_shared<const native::RoutedActivationInput>(native::RoutedActivationInput{context->context,context}));
    mirage::PackageRuntime* pool=nullptr; // Borrowed only while runtime owns the real store below.
    std::shared_ptr<dual::ClusterStore> cluster;
    std::size_t persistent_window_pages=0;
    const std::size_t expert_copy_budget=expert_storage=="device-copy"?32ULL*1024*1024*1024:0;
    const std::size_t device_route_budget=device_routes=="off"?0:1024ULL*1024*1024;
    const std::size_t cluster_budget=deployment.empty()?0:dual::ClusterStore::additional_allocation_reserve;
    const model::ExpertStoreFactory factory{expert_copy_budget+device_route_budget+cluster_budget,[&](std::unique_ptr<mirage::PackageRuntime> value,
        const model::PlanSpec& plan,std::size_t index)->std::shared_ptr<model::ExpertStorePort> {
      require(index==0 && !pool,"control requires one complete local Expert pool");
      if(expert_copy_budget){
        value->wait_prewarm();  // prewarm is asynchronous; placement needs every page
        const auto copy=value->copy_resident_arena_to_device(expert_copy_budget);
        report["expert_copy"]={{"copied_bytes",copy.copied_bytes},{"allocation_bytes",copy.allocation_bytes},
            {"byte_verified",copy.byte_verified},{"extra_allocation_bound",expert_copy_budget},
            {"original_host_arena_retained",true}};
      }
      pool=value.get();
      if(!deployment.empty()){
        cluster=std::make_shared<dual::ClusterStore>(std::move(value),plan,activation,deployment,keyfile);
        return cluster;
      }
#ifdef MIRAGE_QWEN3_RESIDENT_ROUTED
      if(device_routes!="off"){
        std::vector<std::size_t> selected;
        for(std::size_t d=0;d<plan.routed_domains.size();++d){
          const auto& domain=plan.routed_domains[d];
          if(domain.expert_pool==index && (device_routes=="all" || domain.layer_id==0)){
            selected.push_back(d);persistent_window_pages+=domain.expert_count;
          }
        }
        require(!selected.empty(),"no routed domain selected");
        constexpr std::size_t window_budget=512*1024;
        const auto known=gpu::resident_decode_store_allocation_bound(plan,index,selected,window_budget);
        require(known<=device_route_budget,"resident routing exceeds its activation reservation");
        report["device_route_memory"]={{"reserved_extra_bytes",device_route_budget},{"known_payload_bound",known},
            {"windows",selected.size()},{"persistent_window_pages",persistent_window_pages}};
        return gpu::make_resident_decode_store(std::move(value),plan,index,selected,window_budget,
                                               {context->context,context});
      }
#endif
      return std::make_shared<model::PackageRuntimeExpertStore>(std::move(value),plan.max_sessions);
    }};
    auto runtime=model::activate_model_package(activation,registry,platform,&factory,
                                               resident_factory.activate?&resident_factory:nullptr);
    require(pool!=nullptr,"missing real Expert pool");
    const auto before=pool->snapshot();
    report["pool_before"]=pool_snapshot(before);
    require(before.expert_pages>0 && before.loading_pages==0 && before.pinned_pages==persistent_window_pages,
            "Expert pool activation is incomplete");
    if(!demand)require(before.ready_pages==before.expert_pages && before.arena_slots>=before.expert_pages,
                       "all Experts must already be resident before the control run");
    else require(before.ready_pages<=before.arena_slots && before.arena_slots<=before.expert_pages,
                 "demand control requires a bounded Expert Arena");
    report["configured_partial_cache"]=before.arena_slots<before.expert_pages;
    std::size_t forwards{};
    std::vector<std::int64_t> first;
    {
      auto session=runtime->open_session();
      require(session.input_count()==1,"Qwen control uses implicit ModelSession position");
      if(decode_graph.get<bool>()){
        std::size_t free_before{},free_after{},total{};
        require(cuMemGetInfo(&free_before,&total)==CUDA_SUCCESS,"graph memory observation failed");
        const auto graph_start=Clock::now();
        session.prepare_device_graph();
        report["decode_graph_prepare_ns"]=elapsed(graph_start);
        require(cuMemGetInfo(&free_after,&total)==CUDA_SUCCESS,"graph memory observation failed");
        report["decode_graph_memory"]={{"cuda_free_before",free_before},{"cuda_free_after",free_after},
            {"active_graphs",platform->snapshot().active_graphs},{"complete_uma_ledger",false}};
        require(platform->snapshot().active_graphs==1 && session.snapshot().position==0,
                "decode graph preparation advanced or failed to publish one graph");
      }
      report["model_startup_ns"]=elapsed(start);
      for(std::size_t replay=0;replay<=resets;++replay) {
        if(replay) session.reset();
        const auto execution_before=pool->snapshot();
        ProfileRange range(profile.get<bool>() && replay==1);
        Io io{Clock::now(),prompt.size()};
        io.pool=pool;
        io.cluster=cluster.get();
        const auto cluster_before=cluster?cluster->statistics():std::string{};
        gen::generate(session,{prompt,eos,count,chunk},
                      {&io,&Io::write,&Io::read,&Io::sync,&Io::cancelled,&Io::write_span},current);
        const auto request_ns=elapsed(io.start);
        range.stop();
        require(io.after_prefill.has_value(),"missing completed Prefill cache observation");
        auto result=progress(current);
        result["time_to_first_token_ns"]=io.first_token_ns;
        result["request_wall_ns"]=request_ns;
        result["replay"]=replay;
        result["pool_at_start"]=pool_snapshot(execution_before);
        result["pool_after_prefill"]=pool_snapshot(*io.after_prefill);
        result["pool_at_end"]=pool_snapshot(pool->snapshot());
        if(cluster){
          require(io.cluster_after_prefill.has_value(),"missing Prefill Owner counters");
          result["cluster_at_start"]=Json::parse(cluster_before);
          result["cluster_after_prefill"]=Json::parse(*io.cluster_after_prefill);
          result["cluster_at_end"]=Json::parse(cluster->statistics());
        }
        report["executions"].push_back(std::move(result));
        forwards+=current.steps.size();
        if(replay==0) first=current.generated_ids;
        else require(first==current.generated_ids,"reset produced different tokens");
      }
    }
    const auto after=pool->snapshot();
    report["pool_after"]=pool_snapshot(after);
    const bool zero_io=after.faults==before.faults && after.filesystem_reads==before.filesystem_reads &&
                       after.filesystem_bytes==before.filesystem_bytes;
    require(after.pinned_pages==persistent_window_pages && after.loading_pages==0 &&
            after.ready_pages<=after.arena_slots,"Expert work did not retire within the cache bound");
    if(!demand)require(zero_io && after.ready_pages==before.ready_pages,"control run was not fully resident");
    const auto final=runtime->snapshot();
    require(final.active_sessions==0 && final.successful_steps==forwards && final.failed_steps==0,
            "ModelRuntime forward/session accounting differs");
    report["successful_forwards"]=forwards;
    report["timed_weight_faults_and_reads_zero"]=zero_io;
    if(cluster){
      cluster->finish();report["cluster"]=Json::parse(cluster->statistics());
      bool all_zero=zero_io;
      for(const auto& owner:report["cluster"]["owners"])
        all_zero=all_zero && owner.at("filesystem_reads")==0 && owner.at("filesystem_bytes")==0;
      report["timed_weight_faults_and_reads_zero"]=all_zero;
      report["pool_snapshot_scope"]="head-local; all Owner I/O in cluster counters";
    }
  }
  const auto retired=platform->snapshot();
  require(retired.active_device_allocations==0 && retired.active_host_allocations==0 &&
          retired.active_device_bytes==0 && retired.active_host_bytes==0 &&
          retired.active_streams==0 && retired.active_events==0 && retired.active_graphs==0,
          "ExecutionPlatform resources did not retire");
  report["platform_resources_retired"]=true;
  require(copy_audit->live_bytes.load()==0,"device Resident storage did not retire");
  report["resident_copy"]={{"copied_bytes",copy_audit->copied_bytes},{"byte_verified",copy_audit->byte_verified},
      {"extra_allocation_bound",resident_factory.additional_allocation_bytes},{"live_bytes_after",copy_audit->live_bytes.load()},
      {"original_host_image_retained",storage=="device-copy"}};
}
}
int main(int argc,char** argv) {
  Json report{{"kind","mirage-qwen3-complete-resident-control"},{"execution_completed",false},
              {"executions",Json::array()},{"numeric_comparison_passed",false},
              {"prefill_mode","serial-M1"},{"complete_96gib_ledger",false}};
  gen::Progress current;
  try {
    require(std::endian::native==std::endian::little,"little endian required");
    if(argc==5 && std::strcmp(argv[1],"--owner")==0)
      return dual::run_owner_worker(argv[2],argv[3],argv[4]);
    require(argc==2 || argc==4,
            "usage: mirage_qwen3_resident_control ACTIVATION [DEPLOYMENT KEY] < request.json; or --owner ACTIVATION DEPLOYMENT KEY");
    std::string raw;
    std::array<char,4096> buffer{};
    while(std::cin.read(buffer.data(),buffer.size()) || std::cin.gcount()) {
      require(raw.size()+static_cast<std::size_t>(std::cin.gcount())<=1024*1024,"request exceeds 1MiB");
      raw.append(buffer.data(),static_cast<std::size_t>(std::cin.gcount()));
    }
    require(std::cin.eof(),"request read failed");
    const auto request=mirage::detail::parse_strict_json(raw);
    report["request_sha256"]=mirage::detail::sha256_hex(raw);
    report["request"]=request;
    Signals signals;
    if(argc==4)execute(argv[1],request,report,current,argv[2],argv[3]);
    else execute(argv[1],request,report,current);
    report["execution_completed"]=true;
    std::cout<<report.dump()<<'\n';
    return 0;
  } catch(const std::exception& error) {
    report["error"]=error.what();
    report["current_progress"]=progress(current);
    std::cout<<report.dump()<<'\n';
    return 1;
  }
}
