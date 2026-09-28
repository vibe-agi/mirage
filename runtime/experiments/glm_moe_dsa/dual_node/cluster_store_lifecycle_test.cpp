// Host-only lifecycle regression through the actual ModelSession/ClusterStore.
// Link the real PackageRuntime, route_wire, Peer file reader and transport libs.
// Put backends/deepgemm_aot/tests/fakes before the CUDA SDK include directory.
// Only Owner, Driver and connection establishment are fakes; socket IO/HMAC is
// real. This does not qualify Package admission, actual Owner execution or CUDA.
#include "cluster_store.hpp"
#include "owner_executor.hpp"
#include "peer_connection.hpp"
#include "route_wire.hpp"
#include "model_runtime.hpp"
#include "mirage/backends/deepgemm_aot/routed/driver_routed_bundle.hpp"
#include <cuda.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace ct {
namespace d = mirage::experiments::glm_moe_dsa::dual_node;
namespace t = mirage::expert_transport;
using namespace std::chrono_literals;
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void rejected(F&& f, std::string_view reason) {
  try { f(); } catch(const std::runtime_error& e) {
    check(std::string_view(e.what()).find(reason)!=std::string_view::npos,
          "rejection reason differs"); return;
  }
  throw std::runtime_error("expected lifecycle rejection");
}
struct State {
  int offered_fd{-1}, client_fd{-1};
  std::atomic_uint connections{}, fd_calls{}, closes{}, shutdowns{};
  std::atomic_bool pause_receive{}, at_receive{}, resume_receive{};
  std::atomic_bool pause_completion{}, at_completion{}, resume_completion{};
  std::thread::id close_thread{};
  unsigned allocations{}, uploads{}, reductions{};
  unsigned owner_calls{};
  std::optional<mirage::RuntimeErrorCode> owner_failure;
  std::optional<std::errc> owner_system_error;
  void* upload_destination{};
  const void* upload_source{};
  std::size_t upload_bytes{};
} state;
void complete() {
  if (state.upload_source) {
    std::memcpy(state.upload_destination,state.upload_source,state.upload_bytes);
    state.upload_source=nullptr;
  }
}
void wait_for(const std::atomic_bool& flag) {
  const auto until=std::chrono::steady_clock::now()+2s;
  while(!flag.load()) {
    check(std::chrono::steady_clock::now()<until,"test rendezvous timed out");
    std::this_thread::sleep_for(1ms);
  }
}
struct TailHook final : d::LocalOwnerTailHook {
  std::atomic_uint calls{};
  std::uint32_t layer{};
  std::uint64_t session{}, position{};
  unsigned owner_calls_at_begin{};

  mirage::KernelStatusV1 begin(
      const std::uint32_t actual_layer,
      const mirage::ResidentLaunchV1& launch) noexcept override {
    layer=actual_layer;session=launch.session_id;position=launch.position;
    owner_calls_at_begin=state.owner_calls;
    calls.fetch_add(1,std::memory_order_release);
    return launch.inputs && launch.inputs[0] && launch.stream
        ? mirage::KernelStatusV1::success
        : mirage::KernelStatusV1::invalid_launch;
  }
};
void wait_for(const TailHook& hook) {
  const auto until=std::chrono::steady_clock::now()+2s;
  while(hook.calls.load(std::memory_order_acquire)==0) {
    check(std::chrono::steady_clock::now()<until,"tail hook rendezvous timed out");
    std::this_thread::sleep_for(1ms);
  }
}
} // namespace ct

// Deferred upload is intentional: dispatch returning is not stream completion.
CUresult cuCtxGetCurrent(CUcontext* out) { *out=&ct::state; return CUDA_SUCCESS; }
CUresult cuCtxPushCurrent(CUcontext c) { return c==&ct::state ? CUDA_SUCCESS : 1; }
CUresult cuCtxPopCurrent(CUcontext* out) { *out=&ct::state; return CUDA_SUCCESS; }
CUresult cuCtxSynchronize() { ct::complete(); return CUDA_SUCCESS; }
CUresult cuStreamSynchronize(CUstream) { ct::complete(); return CUDA_SUCCESS; }
CUresult cuMemAlloc(CUdeviceptr* out,std::size_t bytes) {
  auto* p=std::malloc(bytes); if(!p)return 1;
  *out=reinterpret_cast<CUdeviceptr>(p); ++ct::state.allocations; return CUDA_SUCCESS;
}
CUresult cuMemFree(CUdeviceptr p) {
  std::free(reinterpret_cast<void*>(p)); --ct::state.allocations; return CUDA_SUCCESS;
}
CUresult cuMemHostAlloc(void** out,std::size_t bytes,unsigned) {
  *out=std::malloc(bytes); if(!*out)return 1;
  ++ct::state.allocations; return CUDA_SUCCESS;
}
CUresult cuMemFreeHost(void* p) { std::free(p); --ct::state.allocations; return CUDA_SUCCESS; }
CUresult cuMemcpyDtoHAsync(void* out,CUdeviceptr in,std::size_t bytes,CUstream) {
  std::memcpy(out,reinterpret_cast<const void*>(in),bytes); return CUDA_SUCCESS;
}
CUresult cuMemcpyHtoDAsync(CUdeviceptr out,const void* in,std::size_t bytes,CUstream) {
  if(ct::state.upload_source)return 1;
  ++ct::state.uploads;
  ct::state.upload_destination=reinterpret_cast<void*>(out);
  ct::state.upload_source=in;ct::state.upload_bytes=bytes;return CUDA_SUCCESS;
}

namespace mirage::experiments::glm_moe_dsa::dual_node {
class LifecycleOwner {
 public:
  LifecycleOwner(std::unique_ptr<PackageRuntime> pool,const std::filesystem::path&,
                 std::span<const std::uint32_t>,std::uint32_t index,std::uint32_t count)
      :owner_index_(index),owner_count_(count) {
    ct::check(!pool,"host lifecycle fixture must not consume a real CUDA pool");
  }
  LifecycleOwner(const std::filesystem::path&,const std::filesystem::path&,
                 std::span<const std::uint32_t>,std::uint32_t index,std::uint32_t count)
      :owner_index_(index),owner_count_(count),uuid_fill_(std::byte{0x11}) {}
  std::array<std::byte,16> device_uuid() const {
    std::array<std::byte,16> result{};
    result.fill(uuid_fill_);
    return result;
  }
  ExpertPoolRuntimeContractV1 contract() const { return {"fixture","sm_121","fixture",128,128,0,1,true}; }
  void validate_routed_node(const ResidentNodeDescriptorV1&,const RoutedDomainDescriptorV1&) const {}
  OwnerMetrics execute(std::uint32_t layer,std::span<const Route> routes,std::span<const std::byte> hidden,
                       std::span<std::byte> outputs,const std::atomic_bool& cancelled) {
    ++ct::state.owner_calls;
    if(ct::state.owner_failure)
      throw RuntimeError(*ct::state.owner_failure,"injected actual PackageRuntime error");
    if(ct::state.owner_system_error)
      throw std::system_error(std::make_error_code(*ct::state.owner_system_error),"injected Owner system error");
    ct::check(owner_count_ && owner_index_<owner_count_,"synthetic Owner identity differs");
    ct::check(layer==3 && !routes.empty() && routes.size()<=8 && hidden.size()==hidden_bytes &&
                  outputs.size()==routes.size()*hidden_bytes && !cancelled.load(),"synthetic Owner shape differs");
    // Row identity only, not Expert math or real CUDA/Package capability proof.
    evidence_={};evidence_.count=routes.size();
    evidence_.launched=evidence_.completed=evidence_.retired=true;
    for(std::size_t i=0;i<routes.size();++i) {
      ct::check(routes[i].ordinal<8,"Owner lost original route ordinal");
      ct::check(routes[i].expert_id%owner_count_==owner_index_,"Owner received another owner's Expert");
      const auto marker=std::byte(routes[i].expert_id)^hidden[0];
      std::fill_n(outputs.data()+i*hidden_bytes,hidden_bytes,marker);
      evidence_.leases[i]={routes[i],layer,routes[i].expert_id,1,0x1000+i*128,128};
    }
    return {0,0,routes.size(),0,0};
  }
  const OwnerExecutionEvidence& last_execution() const { return evidence_; }
  void shutdown() noexcept { ++ct::state.shutdowns; }
 private:
  std::uint32_t owner_index_{},owner_count_{};
  std::byte uuid_fill_{};
  OwnerExecutionEvidence evidence_{};
};
class LifecyclePeer {
 public:
  LifecyclePeer(bool server,const PeerEndpoint&,expert_transport::Deadline,const std::atomic_bool&)
      :fd_(std::exchange(ct::state.offered_fd,-1)) {
    ++ct::state.connections;
    static_cast<void>(server);
    ct::check(fd_>=0,"fixture socket must be offered exactly once");
    ct::state.client_fd=fd_;
  }
  ~LifecyclePeer() { close(); }
  int fd() const {
    // hello send/ready receive are 1/2; execute send/receive are 3/4.
    if(++ct::state.fd_calls==4) {
      ct::state.at_receive.store(true);
      if(ct::state.pause_receive.load())ct::wait_for(ct::state.resume_receive);
    }
    return fd_;
  }
  void close() noexcept {
    const int owned=std::exchange(fd_,-1);
    if(owned>=0) {
      ct::state.close_thread=std::this_thread::get_id();
      ++ct::state.closes; ::close(owned);
    }
  }
 private: int fd_;
};
} // namespace mirage::experiments::glm_moe_dsa::dual_node
namespace mirage::backends::deepgemm_aot::routed {
class LifecycleDriver {
 public:
  static std::unique_ptr<LifecycleDriver> activate(const std::filesystem::path&) {
    return std::make_unique<LifecycleDriver>();
  }
  KernelStatusV1 weighted_reduce(const GlueReductionLaunch& launch) {
    ct::check(ct::state.upload_source && launch.route_outputs_bf16_bytes==ct::state.upload_bytes,
              "reduction must follow a retained asynchronous upload");
    ++ct::state.reductions; return KernelStatusV1::success;
  }
};
} // namespace mirage::backends::deepgemm_aot::routed

// Headers were read before the three test-only substitutions. No ClusterStore
// statement, ABI struct, wire codec, or Runtime lifetime method is replaced.
#define OwnerExecutor LifecycleOwner
#define PeerConnection LifecyclePeer
#define DriverRoutedM1Bundle LifecycleDriver
#if defined(__GNUC__) && !defined(__clang__)
// This test includes the implementation in exactly one TU; its private Impl
// and anonymous-namespace members are never shared across translation units.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
#include "cluster_store.cpp"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#undef DriverRoutedM1Bundle
#undef PeerConnection
#undef OwnerExecutor

namespace ct {
namespace m = mirage::model_runtime_candidate;
using Json = nlohmann::json;
Json counter_row(std::uint32_t owner,std::uint64_t calls=0,std::uint64_t routes=0,
                 d::OwnerMetrics metrics={}) {
  return {{"owner",owner},{"calls",calls},{"route_count",routes},
      {"filesystem_reads",metrics.filesystem_reads},{"filesystem_bytes",metrics.filesystem_bytes},
      {"hit_experts",metrics.hit_experts},{"acquire_ns",metrics.acquire_ns},
      {"compute_readback_ns",metrics.compute_readback_ns}};
}
struct Fixture {
  std::filesystem::path root;
  int remote{-1};
  t::Digest key{};
  std::atomic_bool cancelled{false};
  std::shared_ptr<d::ClusterStore> store;
  mirage::ResidentNodeDescriptorV1 node{};
  mirage::RoutedDomainDescriptorV1 domain{3,0,256,8};
  std::array<std::uint32_t,8> ids{1,3,5,7,9,11,13,15};
  std::array<mirage::ExpertKey,8> demand{};
  std::array<std::byte,d::hidden_bytes> hidden{},output{};
  std::array<float,8> weights{};
  const void* inputs[3]{hidden.data(),ids.data(),weights.data()};
  void* outputs[1]{output.data()};
  std::array<std::byte,d::maximum_payload> incoming{},outgoing{};
  std::uint64_t sequence{2};
  explicit Fixture(bool model_owned=false,unsigned owner_count=2,
                   std::optional<std::string_view> record_policy=std::nullopt,std::size_t record_limit=8,
                   bool metadata_only=false,bool balanced_replicated=false,
                   std::shared_ptr<d::LocalOwnerTailHook> local_owner_tail={}) {
    check(!state.allocations && state.offered_fd<0 && !state.upload_source,"prior fixture leaked");
    state.client_fd=-1;
    state.connections=0;state.fd_calls=0;state.closes=0;state.shutdowns=0;state.uploads=0;state.reductions=0;
    state.owner_calls=0;state.owner_failure.reset();state.owner_system_error.reset();
    state.pause_receive=false;state.at_receive=false;state.resume_receive=false;
    state.pause_completion=false;state.at_completion=false;state.resume_completion=false;
    std::string name=(std::filesystem::temp_directory_path()/"mirage-cluster-life.XXXXXX").string();
    check(::mkdtemp(name.data()),"mkdtemp failed"); root=std::filesystem::canonical(name);
    auto write=[&](const char* name,const std::string& bytes) {
      std::ofstream out(root/name,std::ios::binary);out.write(bytes.data(),bytes.size());out.close();
      check(out.good() && ::chmod((root/name).c_str(),0600)==0,"fixture write failed");
    };
    std::future<void> ready;
    try {
    write("activation","activation");write("receipt.json","receipt");write("key",std::string(32,'Z'));
    key=d::private_key(root/"key");
    Json owners=Json::array();
    for(unsigned rank=0;rank<owner_count;++rank) owners.push_back({{"rank",rank},{"ip",rank?"10.1.0.2":"10.1.0.1"},
        {"port",rank?12345:0},{"activation_sha256",d::hex(d::hash(std::string("activation")))},
        {"gpu_uuid_hex",std::string(32,rank?'1':'0')}});
    Json deployment{{"schema_version",1},{"connection",std::string(64,'1')},
        {"routed_receipt_sha256",d::hex(d::hash(std::string("receipt")))},{"owners",owners},
        {"domains",Json::array({{{"layer",3},{"node",model_owned?1:7}}})},{"positions",4},{"sessions",2},
        {"record_limit",record_limit},{"timeout_ms",3000}};
    if(record_policy)deployment["record_policy"]=*record_policy;
    if(balanced_replicated)deployment["route_policy"]="balanced-replicated";
    write("deployment",deployment.dump());
    if(metadata_only)return; // CPU preflight gets ordinary deployment bytes, no Owner/Peer/CUDA.
    if(owner_count>1) {
      int sockets[2]{};check(::socketpair(AF_UNIX,SOCK_STREAM,0,sockets)==0,"socketpair failed");
      state.offered_fd=sockets[0];remote=sockets[1];
      check(t::prepare_socket(sockets[0]) && t::prepare_socket(remote),"socket preparation failed");
      ready=std::async(std::launch::async,[&] {
        auto hello=receive();check(hello.header.kind==t::MessageKind::hello && !hello.payload_bytes,"hello differs");
        auto h=hello.header;h.kind=t::MessageKind::ready;send(h,{});
      });
    }
    m::PlanSpec plan{};plan.max_positions=4;plan.max_sessions=2;
    plan.routed_domains.push_back({"fixture",3,0,model_owned?1U:7U,0,0,0,256,8,"fixture","fixture",0});
    store=std::make_shared<d::ClusterStore>(nullptr,plan,root/"activation",root,
        root/"deployment",root/"key",std::move(local_owner_tail));
    if(ready.valid())ready.get();
    node.input_count=3;node.output_count=1;
    if(!model_owned)store->validate_routed_node(node,domain);
    for(std::size_t i=0;i<ids.size();++i)demand[i]={3,ids[i]};
    } catch(...) {
      if(remote>=0)::shutdown(remote,SHUT_RDWR);
      if(ready.valid())try{ready.get();}catch(...){}
      cleanup();throw;
    }
  }
  ~Fixture() {
    state.resume_receive=true;state.resume_completion=true;cleanup();
  }
  void cleanup() noexcept {
    store.reset();if(remote>=0)::close(std::exchange(remote,-1));
    if(state.offered_fd>=0)::close(std::exchange(state.offered_fd,-1));
    for(const auto* name:{"activation","receipt.json","key","deployment"})::unlink((root/name).c_str());
    ::rmdir(root.c_str());
  }
  t::Deadline deadline() const { return std::chrono::steady_clock::now()+3s; }
  t::ReceivedFrame receive() {
    static const std::atomic_bool active{false};
    auto r=t::receive_frame(remote,key,incoming,d::wire_limits,deadline(),active);
    check(r.status==t::IoStatus::success,"fixture peer receive failed");return r;
  }
  void send(const t::FrameHeader& h,std::span<const std::byte> body) {
    static const std::atomic_bool active{false};
    check(t::send_frame(remote,key,h,body,d::wire_limits,deadline(),active)==t::IoStatus::success,"fixture peer send failed");
  }
  void dispatch(std::size_t slot,std::uint64_t position) {
    m::RoutedDispatch request{{&node,inputs,outputs,nullptr,nullptr,nullptr,1,slot+10,position,&state},
                              &domain,ids,demand,{},{},0};
    store->dispatch_routed(slot,request,cancelled);
  }
  void set_modulo_local_count(std::size_t local_count) {
    check(local_count<=ids.size(),"modulo local-count fixture outside Top-K");
    for(std::size_t i=0;i<ids.size();++i) {
      ids[i]=static_cast<std::uint32_t>(2*i+(i<local_count?0:1));
      demand[i]={3,ids[i]};
    }
  }
  void round(std::size_t slot,std::uint64_t position) {
    auto run=std::async(std::launch::async,[&]{dispatch(slot,position);});
    auto r=receive();check(r.header.kind==t::MessageKind::execute && r.header.sequence==sequence++ &&
        r.header.position==position && r.header.session_id==slot+10,"sequence/session/position differs");
    d::RequestView request;check(d::decode_request(std::span(incoming).first(r.payload_bytes),8,1,2,request),"request codec rejected");
    std::array<std::byte,8*d::hidden_bytes> rows{};rows.fill(std::byte(sequence));
    const auto n=d::encode_result(std::span(request.routes).first(8),{0,0,8,0,0},rows,outgoing);
    check(n,"result codec rejected");auto h=r.header;h.kind=t::MessageKind::result;send(h,std::span(outgoing).first(n));run.get();
  }
  void finish() {
    auto close=std::async(std::launch::async,[&]{store->finish();});
    auto r=receive();check(r.header.kind==t::MessageKind::close && r.header.sequence==sequence && !r.payload_bytes,"close sequence differs");
    send(r.header,{});close.get();
  }
};

// The actual ModelSession is the error/cleanup seam; only its external device
// platform and Router Plugin are synthetic. The ClusterStore and framing stay real.
class Platform final : public m::ExecutionPlatform {
 public:
  m::MemoryRegion allocate(m::MemoryKind kind,std::size_t bytes,std::size_t alignment) override {
    if(!bytes)return {};
    alignment=std::max(alignment,alignof(std::max_align_t));void* p{};
    if(::posix_memalign(&p,alignment,bytes)!=0)throw m::PlatformError("fixture allocation failed");
    ++allocations;return {p,kind==m::MemoryKind::host_mapped?p:nullptr,bytes,alignment,reinterpret_cast<std::uintptr_t>(p)};
  }
  void release(m::MemoryRegion r) noexcept override { if(r.handle){std::free(r.device);--allocations;} }
  m::StreamHandle create_stream() override { ++streams;return ++handle; }
  void destroy_stream(m::StreamHandle h) noexcept override { if(h)--streams; }
  m::EventHandle create_event() override { ++events;return ++handle; }
  void destroy_event(m::EventHandle h) noexcept override { if(h)--events; }
  void zero(void* p,std::size_t bytes,m::StreamHandle) override { std::memset(p,0,bytes); }
  void record(m::EventHandle,m::StreamHandle) override {}
  m::WaitResult wait(m::EventHandle,const std::atomic_bool& cancelled) override {
    if(state.pause_completion.load() && state.upload_source) {
      state.at_completion=true;wait_for(state.resume_completion);
    }
    complete();return cancelled.load()?m::WaitResult::cancelled:m::WaitResult::complete;
  }
  void quiesce(m::StreamHandle) noexcept override { complete();++drains; }
  std::size_t allocations{},streams{},events{},drains{};std::uintptr_t handle{};
};
bool validate_router(const mirage::ResidentNodeDescriptorV1* n,const char**) noexcept {
  return n && n->input_count==1 && n->output_count==2 && !n->workspace_bytes;
}
void* create_router(const void* opaque,const mirage::ResidentNodeDescriptorV1* const* nodes,
                    std::size_t count,const char** reason) noexcept {
  return opaque && nodes && count==1 && validate_router(nodes[0],reason)?const_cast<void*>(opaque):nullptr;
}
void destroy_router(void*) noexcept {}
std::int32_t launch_router(void* opaque,const mirage::ResidentLaunchV1* launch) noexcept {
  if(!opaque || !launch || !launch->outputs || launch->tokens!=1)return 1;
  auto& f=*static_cast<Fixture*>(opaque);
  std::memcpy(launch->outputs[0],f.ids.data(),sizeof(f.ids));
  std::fill_n(static_cast<float*>(launch->outputs[1]),8,0.125F);return 0;
}
struct ModelFixture {
  std::shared_ptr<Fixture> peer;
  std::shared_ptr<Platform> platform=std::make_shared<Platform>();
  mirage::KernelRegistry registry;
  std::unique_ptr<m::ModelRuntime> runtime;
  explicit ModelFixture(unsigned owner_count=2,std::optional<std::string_view> record_policy=std::nullopt,
                        std::size_t record_limit=8)
      :peer(std::make_shared<Fixture>(true,owner_count,record_policy,record_limit)) {
    m::PlanSpec p{};p.target_sm="sm_121";p.max_sessions=2;p.max_positions=4;
    auto row=[](const char* id,m::BufferStorage storage,mirage::ScalarType dtype,std::int64_t width,std::size_t bytes) {
      return m::BufferSpec{id,storage,dtype,2,{1,width},{width,1},bytes,128,0,2};
    };
    p.buffers={row("hidden",m::BufferStorage::input,mirage::ScalarType::bf16,d::hidden_bytes/2,d::hidden_bytes),
               row("ids",m::BufferStorage::scratch,mirage::ScalarType::int32,8,32),
               row("weights",m::BufferStorage::scratch,mirage::ScalarType::fp32,8,32),
               row("output",m::BufferStorage::output,mirage::ScalarType::bf16,d::hidden_bytes/2,d::hidden_bytes)};
    p.nodes={{"router",m::NodeKind::router,"fixture.route","fixture.router",{},{0},{1,2},{},{},0,128},
             {"expert",m::NodeKind::routed_expert,"fixture.expert","fixture",{0},{0,1,2},{3},{},{},0,128}};
    p.routed_domains={{"fixture",3,0,1,1,2,0,256,8,"fixture","fixture",0}};p.output_buffers={3};
    const char* ids[]{"fixture.router"};
    registry.register_resident_plugin({mirage::kernel_plugin_abi_v1,"fixture.plugin",ids,1,
        validate_router,create_router,destroy_router,launch_router},peer);
    runtime=m::ModelRuntime::activate({std::move(p),{}},registry,platform,{peer->store});
  }
  void retired() {
    runtime.reset();peer->store.reset();
    check(!platform->allocations && !platform->streams && !platform->events && !state.allocations,
          "ModelSession/ClusterStore resources did not retire");
  }
};

m::ModelRuntimeErrorCode failed_run(m::ModelSession& session) {
  try{session.run(1);}catch(const m::ModelRuntimeError& e){return e.code();}
  throw std::runtime_error("failed ModelSession succeeded");
}
void guard_output(m::ModelSession& session) {
  std::memset(session.output(0).device,0xa5,d::hidden_bytes);
}
void check_failed_session(ModelFixture& f,m::ModelSession& session,
                          m::ModelRuntimeErrorCode expected,std::size_t drains) {
  const auto output=std::span(static_cast<const std::byte*>(session.output(0).device),d::hidden_bytes);
  const auto s=f.runtime->snapshot();const auto cancelled=expected==m::ModelRuntimeErrorCode::cancelled?1U:0U;
  check(s.failed_steps==1 && s.cancellations==cancelled && !s.successful_steps &&
        session.snapshot().poisoned && !session.snapshot().position,"failed session counters/position differ");
  check(state.closes==1 && !state.uploads && !state.reductions && !state.upload_source &&
        f.platform->drains>drains && std::all_of(output.begin(),output.end(),[](auto b){return b==std::byte{0xa5};}),
        "failed session uploaded/reduced/overwrote output or did not drain/quarantine");
  if(s.shutting_down) {
    try{session.reset();throw std::runtime_error("stopped Runtime reset succeeded");}
    catch(const m::ModelRuntimeError& e){check(e.code()==m::ModelRuntimeErrorCode::shutting_down,"shutdown reset code differs");}
  } else {
    const auto calls=state.fd_calls.load();session.reset();
    check(failed_run(session)!=m::ModelRuntimeErrorCode::cancelled,"quarantine was reclassified as cancellation");
    check(state.fd_calls==calls && state.closes==1 && !state.uploads && !state.reductions &&
          f.runtime->snapshot().failed_steps==2 && f.runtime->snapshot().cancellations==cancelled,
          "reset reused failed connection or repeated cleanup");
  }
  rejected([&]{f.peer->store->finish();},"after error");
  rejected([&]{(void)f.peer->store->report();},"not complete");
  rejected([&]{(void)f.peer->store->counters();},"idle unpoisoned");
}
void session_cancellation(bool shutdown) {
  ModelFixture f;
  {
    auto session=f.runtime->open_session();guard_output(session);const auto drains=f.platform->drains;
    auto run=std::async(std::launch::async,[&]{return failed_run(session);});
    auto request=f.peer->receive();check(request.header.kind==t::MessageKind::execute,"session cancel setup differs");
    wait_for(state.at_receive);if(shutdown)f.runtime->shutdown();else session.cancel();
    const auto code=run.get();
    const auto expected=shutdown?m::ModelRuntimeErrorCode::shutting_down:m::ModelRuntimeErrorCode::cancelled;
    check(code==expected,"ModelSession lost cancellation classification");
    check_failed_session(f,session,expected,drains);
  }
  f.retired();
}

void session_owner_error(std::optional<mirage::RuntimeErrorCode> source,std::optional<std::errc> system,
                         m::ModelRuntimeErrorCode expected) {
  ModelFixture f;f.peer->ids[0]=0;state.owner_failure=source;state.owner_system_error=system;
  {
    auto session=f.runtime->open_session();guard_output(session);const auto drains=f.platform->drains;
    check(failed_run(session)==expected,"ModelSession lost PackageRuntime/Owner error classification");
    auto request=f.peer->receive();
    check(request.header.kind==t::MessageKind::execute && request.header.route_count==7 && state.owner_calls==1,
          "Owner error did not traverse the actual local dispatch boundary");
    check_failed_session(f,session,expected,drains);
  }
  f.retired();
}

// Capture the real encoder's wire bytes. No second framing/HMAC implementation.
std::vector<std::byte> encoded_result(Fixture& f,const t::FrameHeader& header,std::span<const std::byte> body) {
  struct Pair {
    int fd[2]{-1,-1};
    ~Pair(){for(int item:fd)if(item>=0)::close(item);}
  } pair;
  check(::socketpair(AF_UNIX,SOCK_STREAM,0,pair.fd)==0 &&
        t::prepare_socket(pair.fd[0]) && t::prepare_socket(pair.fd[1]),"wire capture socket failed");
  const int capacity=2*static_cast<int>(d::maximum_payload+t::wire_header_bytes);
  check(::setsockopt(pair.fd[0],SOL_SOCKET,SO_SNDBUF,&capacity,sizeof(capacity))==0,"wire capture capacity failed");
  check(t::send_frame(pair.fd[0],f.key,header,body,d::wire_limits,f.deadline(),f.cancelled)==t::IoStatus::success,
        "real wire encoder failed");
  std::vector<std::byte> wire(t::wire_header_bytes+body.size());std::size_t used{};
  while(used<wire.size()) {
    const auto n=::recv(pair.fd[1],wire.data()+used,wire.size()-used,MSG_DONTWAIT);
    if(n<0 && errno==EINTR)continue;
    check(n>0,"complete encoded wire was not queued");used+=static_cast<std::size_t>(n);
  }
  return wire;
}
void send_wire(Fixture& f,std::span<const std::byte> wire) {
  const auto deadline=f.deadline();std::size_t sent{};
  while(sent<wire.size()) {
    check(std::chrono::steady_clock::now()<deadline,"fault wire send timed out");
#if defined(__linux__)
    constexpr int flags=MSG_DONTWAIT|MSG_NOSIGNAL;
#else
    constexpr int flags=MSG_DONTWAIT; // prepare_socket sets SO_NOSIGPIPE.
#endif
    const auto n=::send(f.remote,wire.data()+sent,wire.size()-sent,flags);
    if(n>0){sent+=static_cast<std::size_t>(n);continue;}
    if(n<0 && errno==EINTR)continue;
    check(n<0 && (errno==EAGAIN || errno==EWOULDBLOCK),"fault wire send failed");
    std::this_thread::sleep_for(1ms);
  }
}
enum class ResultFault { sequence, routes, truncated, authentication, invalid_frame, timeout };
void session_result_fault(ResultFault fault,m::ModelRuntimeErrorCode expected) {
  ModelFixture f;
  {
    auto session=f.runtime->open_session();guard_output(session);const auto drains=f.platform->drains;
    auto run=std::async(std::launch::async,[&]{return failed_run(session);});
    auto r=f.peer->receive();check(r.header.kind==t::MessageKind::execute,"result fault setup differs");
    d::RequestView request;
    check(d::decode_request(std::span(f.peer->incoming).first(r.payload_bytes),8,1,2,request),"actual request codec rejected");
    if(fault!=ResultFault::timeout) {
      if(fault==ResultFault::routes)std::swap(request.routes[0],request.routes[1]);
      std::array<std::byte,8*d::hidden_bytes> rows{};rows.fill(std::byte{0x5a});
      const auto n=d::encode_result(std::span(request.routes).first(8),{0,0,8,0,0},rows,f.peer->outgoing);
      check(n,"fault result encoding failed");auto header=r.header;header.kind=t::MessageKind::result;
      if(fault==ResultFault::sequence)++header.sequence;
      const auto body=std::span(f.peer->outgoing).first(n);
      if(fault==ResultFault::sequence || fault==ResultFault::routes)f.peer->send(header,body);
      else {
        auto wire=encoded_result(*f.peer,header,body);std::size_t bytes=wire.size();
        if(fault==ResultFault::truncated)bytes=t::wire_header_bytes+1;
        if(fault==ResultFault::authentication)wire[t::wire_header_bytes-1]^=std::byte{1};
        if(fault==ResultFault::invalid_frame){wire[0]^=std::byte{1};bytes=t::wire_header_bytes;}
        send_wire(*f.peer,std::span(wire).first(bytes));
        if(fault==ResultFault::truncated)check(::shutdown(f.peer->remote,SHUT_WR)==0,"truncated result EOF failed");
      }
    }
    check(run.get()==expected,"ModelSession lost transport/protocol classification");
    check(!state.owner_calls,"remote result fixture executed a local Owner");
    check_failed_session(f,session,expected,drains);
  }
  f.retired();
}

void staging_and_reset() {
  Fixture f;f.round(0,0);
  const auto* retained=state.upload_source;check(retained && state.reductions==1,"upload was not deferred");
  rejected([&]{(void)f.store->counters();},"idle unpoisoned");
  f.store->release(1); // Idle B must not release A's staging, nor poison A.
  rejected([&]{f.dispatch(1,0);},"outstanding session work");
  check(state.upload_source==retained && state.closes==0,"idle release changed A resources");
  rejected([&]{f.store->finish();},"before retirement");
  complete();f.store->release(0);f.round(1,1);complete();f.store->release(1);
  // Replay the store boundary of ModelSession.reset: complete/quiesce, release,
  // position back to zero. Actual ModelRuntime reset has separate tests.
  f.store->release(1);f.round(1,0);complete();f.store->release(1);f.finish();
  const auto report=Json::parse(f.store->report());
  check(report.at("records").size()==3 && report.at("retired")==true && state.closes==1,"retirement report differs");
  f.store.reset();check(state.allocations==0 && state.closes==1,"normal lifecycle leaked/double-closed");
}
void cancellation(bool gate) {
  Fixture f;state.pause_receive=gate;
  auto run=std::async(std::launch::async,[&] {
    const auto id=std::this_thread::get_id();
    rejected([&]{f.dispatch(0,0);},"owner receive failed");return id;
  });
  auto request=f.receive();check(request.header.kind==t::MessageKind::execute,"cancel setup differs");
  wait_for(state.at_receive); // execute send has returned before cancellation.
  // Real ModelRuntime publishes Slot.cancel before calling store.shutdown().
  const auto start=std::chrono::steady_clock::now();f.cancelled.store(true);f.store->shutdown();
  if(gate)check(::fcntl(state.client_fd,F_GETFD)>=0 && state.closes==0,
                "shutdown concurrently closed the dispatch-owned FD");
  state.resume_receive=true;
  const auto dispatcher=run.get();
  check(std::chrono::steady_clock::now()-start<1s && state.closes==1 &&
        state.close_thread==dispatcher && state.shutdowns==1 && !state.reductions,
        "cancel failed to retire IO promptly on its owning thread");
  f.store->release(1);rejected([&]{f.dispatch(1,0);},"outstanding session work");
  complete();f.store->release(0);rejected([&]{f.dispatch(0,0);},"not dispatchable");
  rejected([&]{f.store->finish();},"after error");
  rejected([&]{(void)f.store->report();},"not complete");
  char byte{};check(::recv(f.remote,&byte,1,MSG_DONTWAIT)==0,"quarantine did not close remote stream");
  f.store.reset();check(state.allocations==0 && state.closes==1,"cancel lifecycle leaked/double-closed");
}

void local_only_sessions_and_empty_owners() {
  // Exercise public deployment admission, not the private Configuration type.
  rejected([]{Fixture empty(false,0);},"owner count outside bound");
  check(!state.allocations && state.offered_fd<0 && !state.upload_source &&
        !state.connections && !state.fd_calls && !state.closes,"empty deployment leaked resources");

  ModelFixture f(1); // RED until production admits one local owner.
  f.peer->ids={255,0,7,2,13,4,9,6};
  constexpr std::array<unsigned char,2> inputs{0x5a,0x3c};
  // Known row markers for the synthetic Owner's two inputs, in Router order.
  // This tests byte lifetime/permutation, not Expert arithmetic or CUDA numerics.
  constexpr std::array<std::array<unsigned char,8>,2> markers{{
      {0xa5,0x5a,0x5d,0x58,0x57,0x5e,0x53,0x5c},
      {0xc3,0x3c,0x3b,0x3e,0x31,0x38,0x35,0x3a}}};
  {
    auto session=f.runtime->open_session();
    for(std::size_t pass=0;pass<inputs.size();++pass) {
      if(pass)session.reset();
      check(!session.snapshot().position && !session.snapshot().poisoned,"local reset did not restore position");
      std::memset(session.input(0).device,inputs[pass],d::hidden_bytes);
      std::array<std::byte,8*d::hidden_bytes> expected{};
      for(std::size_t ordinal=0;ordinal<8;++ordinal)
        std::fill_n(expected.data()+ordinal*d::hidden_bytes,d::hidden_bytes,std::byte(markers[pass][ordinal]));
      state.at_completion=false;state.resume_completion=false;state.pause_completion=true;
      auto run=std::async(std::launch::async,[&]{session.run(1);});
      wait_for(state.at_completion);
      const auto* retained=state.upload_source;
      const bool queued=retained && state.upload_bytes==expected.size() &&
          state.owner_calls==pass+1 && state.uploads==pass+1 && state.reductions==pass+1 &&
          std::memcmp(retained,expected.data(),expected.size())==0;
      f.peer->store->release(1); // Idle session cannot retire slot 0's host borrow.
      const bool still_retained=state.upload_source==retained;
      const bool no_network=!state.connections && !state.fd_calls && !state.closes &&
          state.offered_fd<0 && state.client_fd<0 && f.peer->remote<0;
      // Release the runner before any assertion can throw while it is paused.
      state.resume_completion=true;run.get();state.pause_completion=false;
      check(queued && still_retained && no_network,"N=1 lost original rows or used a peer before completion");
      check(!state.upload_source &&
            std::memcmp(state.upload_destination,expected.data(),expected.size())==0,
            "N=1 asynchronous upload consumed stale or reordered host rows");
      check(session.snapshot().position==1 && !session.snapshot().poisoned &&
            f.runtime->snapshot().successful_steps==pass+1 && !f.runtime->snapshot().failed_steps,
            "N=1 ModelSession completion/reset counters differ");
    }
  }
  f.peer->store->finish();
  const auto report=Json::parse(f.peer->store->report());
  check(report.at("owner_count")==1 && report.at("retired")==true &&
        report.at("records").size()==2,"N=1 completed dispatch report differs");
  check(Json::parse(f.peer->store->counters())==Json{{"transport","tcp"},
        {"owners",Json::array({counter_row(0,2,16,{0,0,16,0,0})})}},
        "local Owner counters omitted successful execution across reset");
  const auto& records=report.at("records");
  check(records[0].at("session").get<std::uint64_t>()>0 &&
        records[0].at("session")==records[1].at("session"),"reset changed the local session identity");
  for(std::size_t pass=0;pass<records.size();++pass) {
    const auto& record=records[pass];const auto& calls=record.at("calls");
    const auto& local=record.at("local");const auto& leases=local.at("leases");
    check(record.at("position")==0 && record.at("node")==1 && record.at("layer")==3 &&
          record.at("route_ids")==Json(f.peer->ids) && calls.size()==1 &&
          calls[0].at("owner")==0 && calls[0].at("route_count")==8 &&
          calls[0].at("sequence")==pass+2 && calls[0].at("session")==record.at("session") &&
          calls[0].at("position")==0 && calls[0].at("node")==1 && calls[0].at("layer")==3,
          "N=1 report lost routes, owner identity or monotonic reset sequence");
    check(local.at("launched")==true && local.at("completed")==true && local.at("retired")==true &&
          leases.size()==8,"N=1 synthetic Owner evidence was not retained");
    for(std::size_t ordinal=0;ordinal<8;++ordinal)
      check(leases[ordinal].at("ordinal")==ordinal && leases[ordinal].at("expert_id")==f.peer->ids[ordinal] &&
            leases[ordinal].at("layer")==3,"N=1 report changed original ordinal row identity");
  }
  f.retired();
  check(!state.upload_source && !state.connections && !state.fd_calls && !state.closes &&
        state.offered_fd<0 && state.client_fd<0,"N=1 destruction left work or touched network");
}

void balanced_replicated_routes_are_evenly_dispatched() {
  auto tail=std::make_shared<TailHook>();
  Fixture f(false,2,std::nullopt,8,false,true,tail);
  auto run=std::async(std::launch::async,[&]{f.dispatch(0,0);});
  const auto received=f.receive();
  check(received.header.kind==t::MessageKind::execute &&
        received.header.owner==1 && received.header.route_count==4 &&
        received.header.sequence==f.sequence++,
        "balanced replicated remote route count differs");
  d::RequestView request;
  check(d::decode_request(std::span(f.incoming).first(received.payload_bytes),4,0,1,request),
        "replicated full-domain request was rejected");
  for(std::size_t i=0;i<request.count;++i)
    check(request.routes[i]==d::Route{static_cast<std::uint32_t>(2*i+1),f.ids[2*i+1]},
          "balanced replicated remote ordinal differs");
  wait_for(*tail);
  check(tail->calls.load(std::memory_order_acquire)==1 && tail->layer==3 &&
        tail->session==10 && tail->position==0 && tail->owner_calls_at_begin==1,
        "tail hook did not run once after local Owner and before remote join");
  std::array<std::byte,4*d::hidden_bytes> rows{};rows.fill(std::byte{0x5a});
  const auto size=d::encode_result(std::span(request.routes).first(request.count),
      {0,0,4,0,0},rows,f.outgoing);
  check(size,"balanced replicated result encoding failed");
  auto response=received.header;response.kind=t::MessageKind::result;
  f.send(response,std::span(f.outgoing).first(size));run.get();
  complete();f.store->release(0);f.finish();
  const auto report=Json::parse(f.store->report());
  const auto& record=report.at("records").at(0);
  check(state.owner_calls==1 && record.at("calls").size()==2 &&
        record.at("calls").at(0).at("route_count")==4 &&
        record.at("calls").at(1).at("route_count")==4 &&
        record.at("local").at("leases").size()==4,
        "balanced replicated dispatch was not exact 4/4");
  for(std::size_t i=0;i<4;++i) {
    const auto& lease=record.at("local").at("leases").at(i);
    check(lease.at("ordinal")==2*i && lease.at("expert_id")==f.ids[2*i],
          "balanced replicated local ordinal differs");
  }
}

void standalone_worker_executes_each_request_once() {
  Fixture f(false,2,std::nullopt,8,true);
  int sockets[2]{};
  check(::socketpair(AF_UNIX,SOCK_STREAM,0,sockets)==0,"standalone Worker socketpair failed");
  state.offered_fd=sockets[0];f.remote=sockets[1];
  check(t::prepare_socket(sockets[0]) && t::prepare_socket(f.remote),
        "standalone Worker socket preparation failed");
  d::Configuration config(f.root/"deployment");
  auto worker=std::async(std::launch::async,[&] {
    return d::run_owner_worker(f.root/"activation",f.root,f.root/"deployment",f.root/"key",1);
  });

  f.send(config.control(1,t::MessageKind::hello,1),{});
  auto ready=f.receive();
  check(ready.header==config.control(1,t::MessageKind::ready,1) && !ready.payload_bytes,
        "standalone Worker ready identity differs");

  std::array<d::Route,8> routes{};
  for(std::size_t i=0;i<routes.size();++i)routes[i]={static_cast<std::uint32_t>(i),f.ids[i]};
  f.hidden[0]=std::byte{0x42};
  const auto bytes=d::encode_request(routes,f.hidden,f.outgoing);
  check(bytes,"standalone Worker request encoding failed");
  auto execute=config.control(1,t::MessageKind::execute,2);
  execute.session_id=10;execute.position=0;execute.node=7;execute.domain=3;
  execute.tokens=1;execute.route_count=routes.size();
  f.send(execute,std::span(f.outgoing).first(bytes));
  auto result=f.receive();
  check(d::response_matches(execute,result,t::MessageKind::result),
        "standalone Worker result identity differs");
  d::ResultView view;
  check(d::decode_result(std::span(f.incoming).first(result.payload_bytes),routes,view),
        "standalone Worker result payload differs");
  for(std::size_t i=0;i<routes.size();++i) {
    const auto marker=std::byte(routes[i].expert_id)^f.hidden[0];
    check(std::all_of(view.outputs.begin()+i*d::hidden_bytes,
                      view.outputs.begin()+(i+1)*d::hidden_bytes,
                      [=](std::byte value){return value==marker;}),
          "standalone Worker changed an original ordinal row");
  }

  const auto close=config.control(1,t::MessageKind::close,3);
  f.send(close,{});auto closed=f.receive();
  check(closed.header==close && !closed.payload_bytes,"standalone Worker close identity differs");
  check(worker.get()==0,"standalone Worker failed");
  check(state.owner_calls==1,"standalone Worker executed one request more than once");
}

void modulo_routes_support_shared_tail_for_every_split() {
  for(std::size_t local_count=0;local_count<=8;++local_count) {
    auto tail=std::make_shared<TailHook>();
    Fixture f(false,2,std::nullopt,8,false,false,tail);
    f.set_modulo_local_count(local_count);
    f.hidden[0]=std::byte{0x35};
    auto run=std::async(std::launch::async,[&]{f.dispatch(0,0);});
    const auto remote_count=8-local_count;
    if(remote_count) {
      const auto received=f.receive();
      check(received.header.kind==t::MessageKind::execute && received.header.owner==1 &&
            received.header.route_count==remote_count && received.header.sequence==f.sequence++,
            "modulo remote route count/identity differs");
      d::RequestView request;
      check(d::decode_request(std::span(f.incoming).first(received.payload_bytes),
                              static_cast<std::uint32_t>(remote_count),1,2,request),
            "modulo remote request was rejected");
      std::array<std::byte,8*d::hidden_bytes> rows{};
      for(std::size_t i=0;i<request.count;++i) {
        const auto ordinal=local_count+i;
        check(request.routes[i]==d::Route{static_cast<std::uint32_t>(ordinal),f.ids[ordinal]},
              "modulo remote original ordinal differs");
        const auto marker=std::byte(request.routes[i].expert_id)^f.hidden[0];
        std::fill_n(rows.data()+i*d::hidden_bytes,d::hidden_bytes,marker);
      }
      wait_for(*tail);
      check(tail->owner_calls_at_begin==(local_count?1U:0U),
            "modulo tail did not begin after local Owner and before remote join");
      const auto size=d::encode_result(std::span(request.routes).first(request.count),
          {0,0,request.count,0,0},std::span(rows).first(request.count*d::hidden_bytes),f.outgoing);
      check(size,"modulo remote result encoding failed");
      auto response=received.header;response.kind=t::MessageKind::result;
      f.send(response,std::span(f.outgoing).first(size));
    } else {
      wait_for(*tail);
      check(tail->owner_calls_at_begin==1,"all-local modulo tail began before local Owner");
    }
    run.get();complete();
    check(tail->calls.load(std::memory_order_acquire)==1 && tail->layer==3 &&
          tail->session==10 && tail->position==0,"modulo tail did not run exactly once");
    check(state.owner_calls==(local_count?1U:0U),"modulo local Owner execution count differs");
    check(state.upload_bytes==8*d::hidden_bytes,"modulo reduction staging size differs");
    const auto* staged=static_cast<const std::byte*>(state.upload_destination);
    for(std::size_t ordinal=0;ordinal<f.ids.size();++ordinal) {
      const auto marker=std::byte(f.ids[ordinal])^f.hidden[0];
      check(std::all_of(staged+ordinal*d::hidden_bytes,staged+(ordinal+1)*d::hidden_bytes,
                        [=](std::byte value){return value==marker;}),
            "modulo reduction lost an original ordinal row");
    }
    f.store->release(0);f.finish();
    const auto report=Json::parse(f.store->report());
    const auto& record=report.at("records").at(0);
    check(record.at("calls").size()==(local_count&&remote_count?2U:1U),
          "modulo report call count differs");
    const auto& leases=record.at("local").at("leases");
    check(leases.size()==local_count,"modulo local lease count differs");
    for(std::size_t i=0;i<local_count;++i)
      check(leases[i].at("ordinal")==i && leases[i].at("expert_id")==f.ids[i],
            "modulo local original ordinal differs");
  }
  rejected([] {
    auto tail=std::make_shared<TailHook>();
    Fixture f(false,1,std::nullopt,8,false,false,tail);
  },"two-owner");
}

void bounded_records_do_not_limit_model_execution_across_reset() {
  // Real ModelSession, ClusterStore and authenticated socket framing. Only the
  // peer's result rows and CUDA completion are the existing external fixtures.
  ModelFixture f(2,"bounded",2);
  const Json empty{{"transport","tcp"},{"owners",Json::array({counter_row(0),counter_row(1)})}};
  check(Json::parse(f.peer->store->counters())==empty,"new ClusterStore counters are not zero");
  constexpr std::array<std::uint64_t,5> positions{0,1,2,0,1};
  constexpr std::array<std::uint32_t,5> first_experts{17,19,21,23,25};
  constexpr std::array<std::byte,5> markers{
      std::byte{0x50},std::byte{0x51},std::byte{0x52},std::byte{0x53},std::byte{0x54}};
  std::uint64_t session_id{};
  {
    auto session=f.runtime->open_session();
    for(std::size_t pass=0;pass<positions.size();++pass) {
      if(pass==3) {
        const auto before_reset=f.peer->store->counters();
        check(Json::parse(before_reset)==Json{{"transport","tcp"},
              {"owners",Json::array({counter_row(0),counter_row(1,3,24,{3,114130944,21,33,69})})}},
              "bounded counters lost calls when their records were overwritten");
        session.reset();
        check(f.peer->store->counters()==before_reset,"ModelSession reset changed cumulative counters");
      }
      check(session.snapshot().position==positions[pass] && !session.snapshot().poisoned,
            "bounded observation changed/reset the actual Session position");
      f.peer->ids[0]=first_experts[pass];
      std::memset(session.input(0).device,static_cast<int>(pass+1),d::hidden_bytes);
      auto run=std::async(std::launch::async,[&]{session.run(1);});
      const auto received=f.peer->receive();
      const auto& header=received.header;
      if(pass==0)session_id=header.session_id;
      check(session_id && header.kind==t::MessageKind::execute &&
            header.sequence==f.peer->sequence++ && header.sequence==pass+2 &&
            header.session_id==session_id && header.position==positions[pass],
            "bounded wrap/reset rolled back a wire sequence or changed Session identity");
      d::RequestView request;
      check(d::decode_request(std::span(f.peer->incoming).first(received.payload_bytes),8,1,2,request) &&
            request.routes[0].expert_id==first_experts[pass] &&
            request.hidden.front()==std::byte(pass+1),"bounded execution skipped a current Router demand/input");
      std::array<std::byte,8*d::hidden_bytes> rows{};rows.fill(markers[pass]);
      const auto size=d::encode_result(std::span(request.routes).first(8),
          {1,38043648,7,11,23},rows,f.peer->outgoing);
      check(size,"bounded result encoding failed");
      auto response=header;response.kind=t::MessageKind::result;
      f.peer->send(response,std::span(f.peer->outgoing).first(size));run.get();
      check(!state.upload_source && state.uploads==pass+1 && state.reductions==pass+1 &&
            state.upload_bytes==rows.size() &&
            std::memcmp(state.upload_destination,rows.data(),rows.size())==0,
            "bounded wrap dropped execution or reused incomplete/stale row storage");
      check(session.snapshot().position==positions[pass]+1 && !session.snapshot().poisoned &&
            f.runtime->snapshot().successful_steps==pass+1 && !f.runtime->snapshot().failed_steps,
            "bounded trace capacity leaked into actual ModelSession execution");
    }
  }
  check(f.runtime->snapshot().active_sessions==0 && !state.owner_calls,
        "bounded remote test retained a Session or substituted local Expert work");
  const auto before_finish=f.peer->store->counters();
  check(Json::parse(before_finish)==Json{{"transport","tcp"},
        {"owners",Json::array({counter_row(0),counter_row(1,5,40,{5,190218240,35,55,115})})}} &&
        f.peer->store->counters()==before_finish,"counters omitted dropped records or snapshot changed totals");
  f.peer->finish(); // Also checks close sequence == 7, not a wrapped record slot.
  check(f.peer->store->counters()==before_finish,"authenticated close changed cumulative counters");
  const auto report=Json::parse(f.peer->store->report());
  check(report.at("record_policy")=="bounded" && report.at("total_records")==5 &&
        report.at("retained_records")==2 && report.at("dropped_records")==3 &&
        report.at("retired")==true && report.at("records").size()==2 && !report.contains("counters"),
        "bounded report did not disclose exact total/retained/dropped records");
  const auto& records=report.at("records");
  for(std::size_t retained=0;retained<2;++retained) {
    const auto& record=records[retained];const auto& calls=record.at("calls");
    check(record.at("session")==session_id && record.at("position")==retained &&
          record.at("route_ids")[0]==(retained==0?23:25) && calls.size()==1 &&
          calls[0].at("owner")==1 && calls[0].at("sequence")==retained+5 &&
          calls[0].at("position")==retained && calls[0].at("route_count")==8,
          "bounded report is not the latest two complete records in chronological order");
  }
  f.retired();
  check(state.connections==1 && state.closes==1 && !state.upload_source,
        "bounded execution did not retire its one actual socket/staging lifetime");
}

void counter_overflow_rejects_without_another_reduction() {
  ModelFixture f(2,"bounded",1);
  {
    auto session=f.runtime->open_session();
    for(unsigned pass=0;pass<2;++pass) {
      guard_output(session);
      auto run=std::async(std::launch::async,[&] {
        try{session.run(1);return true;}catch(const m::ModelRuntimeError&){return false;}
      });
      const auto received=f.peer->receive();
      d::RequestView request;
      check(d::decode_request(std::span(f.peer->incoming).first(received.payload_bytes),8,1,2,request),
            "counter overflow request differs");
      std::array<std::byte,8*d::hidden_bytes> rows{};
      const auto acquire=pass?std::uint64_t{1}:std::numeric_limits<std::uint64_t>::max();
      const auto size=d::encode_result(std::span(request.routes).first(8),{0,0,8,acquire,0},rows,f.peer->outgoing);
      check(size,"valid U64 metrics were rejected by the wire codec");
      auto response=received.header;response.kind=t::MessageKind::result;
      f.peer->send(response,std::span(f.peer->outgoing).first(size));
      check(run.get()==(pass==0),"cumulative U64 overflow did not fail closed");
      if(pass==0) {
        check(Json::parse(f.peer->store->counters()).at("owners")[1].at("acquire_ns")==acquire,
              "valid maximum U64 counter was narrowed or rejected");
      } else {
        check(state.uploads==1 && state.reductions==1 && !state.upload_source &&
              session.snapshot().poisoned && session.snapshot().position==1 &&
              f.runtime->snapshot().successful_steps==1 && f.runtime->snapshot().failed_steps==1,
              "counter overflow enqueued output or advanced the failed Session");
        const auto output=std::span(static_cast<const std::byte*>(session.output(0).device),d::hidden_bytes);
        check(std::all_of(output.begin(),output.end(),[](auto b){return b==std::byte{0xa5};}),
              "counter overflow overwrote guarded output");
        rejected([&]{(void)f.peer->store->counters();},"idle unpoisoned");
      }
    }
  }
  f.retired();
}

void cpu_execution_capacity_is_checked_before_any_native_activation() {
  Fixture f(false,1,std::nullopt,6,true);
  const auto path=f.root/"deployment";
  Json single;
  {std::ifstream input(path);check(input.good(),"cannot read CPU deployment fixture");input>>single;}
  auto base=single;
  base["domains"].push_back({{"layer",4},{"node",8}}); // Two real parsed domain entries.
  auto write=[&](const Json& value) {
    const auto bytes=value.dump();std::ofstream file(path,std::ios::binary|std::ios::trunc);
    file.write(bytes.data(),bytes.size());file.close();check(file.good(),"cannot write CPU deployment fixture");
  };
  auto idle=[] {
    check(!state.allocations && !state.connections && !state.fd_calls && !state.owner_calls &&
          !state.uploads && !state.reductions && !state.upload_source && state.offered_fd<0,
          "CPU capacity validation activated Owner/Peer/device work");
  };
  auto rejects=[&](std::size_t forwards,const char* why) {
    bool refused=false;
    try{d::ClusterStore::validate_execution_capacity(path,forwards);}
    catch(const std::runtime_error&){refused=true;}
    idle();check(refused,why);
  };
  constexpr auto maximum=std::numeric_limits<std::size_t>::max();
  for(const bool explicit_complete:{false,true}) {
    auto value=base;if(explicit_complete)value["record_policy"]="complete";write(value);
    d::ClusterStore::validate_execution_capacity(path,1);
    d::ClusterStore::validate_execution_capacity(path,3); // 3 forwards * 2 domains == limit6.
    idle();
    rejects(4,"CPU complete policy accepted an execution larger than its record capacity");
    rejects(0,"CPU complete policy accepted zero forwards");
    rejects(maximum/2+1,"CPU complete policy accepted overflowing domain/forward count");
  }
  auto bounded=base;bounded["record_policy"]="bounded";write(bounded);
  d::ClusterStore::validate_execution_capacity(path,4); // Retention may be smaller than execution.
  d::ClusterStore::validate_execution_capacity(path,maximum/2); // Largest nonoverflowing product.
  idle();
  rejects(0,"CPU bounded policy accepted zero forwards");
  rejects(maximum/2+1,"CPU bounded policy accepted overflowing domain/forward count");

  auto full_model=single;full_model["record_policy"]="complete";
  full_model["record_limit"]=10'050;full_model["domains"]=Json::array();
  for(std::uint32_t layer=3;layer<=77;++layer)
    full_model["domains"].push_back({{"layer",layer},{"node",layer+100}});
  write(full_model);
  d::ClusterStore::validate_execution_capacity(path,134); // 134 * 75 == 10,050.
  idle();
  rejects(135,"CPU complete policy accepted more than 10,050 full-model records");

  auto hard_limit=single;hard_limit["record_policy"]="complete";hard_limit["record_limit"]=16'384;
  write(hard_limit);
  d::ClusterStore::validate_execution_capacity(path,16'384);
  idle();
  rejects(16'385,"CPU complete policy accepted execution beyond the hard record limit");
  auto over_limit=hard_limit;over_limit["record_limit"]=16'385;write(over_limit);
  rejects(1,"CPU deployment accepted a record limit above 16,384");

  for(const auto& policy:Json::array({"", "truncate", "Bounded", 1, true, nullptr})) {
    auto invalid=base;invalid["record_policy"]=policy;write(invalid);
    rejects(1,"CPU capacity validation ignored an invalid record policy");
  }
  for(const auto& policy:Json::array({"", "balanced", "replicated", 1, true, nullptr})) {
    auto invalid=base;invalid["route_policy"]=policy;write(invalid);
    rejects(1,"CPU capacity validation ignored an invalid route policy");
  }
  idle();
}

void complete_policy_preserves_full_reports_and_rejects_overflow_at_execution() {
  for(const bool explicit_complete:{false,true}) {
    const std::optional<std::string_view> policy=explicit_complete
        ?std::optional<std::string_view>("complete"):std::nullopt;
    {
      ModelFixture f(1,policy,2);
      {
        auto session=f.runtime->open_session();
        std::memset(session.input(0).device,0x2a,d::hidden_bytes);
        session.run(1);session.run(1);
      }
      f.peer->store->finish();
      const auto report=Json::parse(f.peer->store->report());
      check(report.at("retired")==true && report.at("records").size()==2 &&
            !report.contains("record_policy") && !report.contains("total_records") &&
            !report.contains("retained_records") && !report.contains("dropped_records"),
            "complete/default policy changed the legacy report or silently truncated records");
      for(std::size_t i=0;i<2;++i)
        check(report.at("records")[i].at("position")==i &&
              report.at("records")[i].at("calls")[0].at("sequence")==i+2,
              "complete/default report lost ordered execution records");
      check(f.runtime->snapshot().successful_steps==2 && !f.runtime->snapshot().failed_steps &&
            state.owner_calls==2 && state.uploads==2 && state.reductions==2,
            "complete/default policy skipped execution before reaching its capacity");
      f.retired();
    }
    {
      // Bypass the new CLI preflight deliberately: the original Store-side
      // fail-closed guard must remain, not silently inherit bounded truncation.
      ModelFixture f(1,policy,2);
      {
        auto session=f.runtime->open_session();
        std::memset(session.input(0).device,0x35,d::hidden_bytes);
        session.run(1);session.run(1);guard_output(session);
        static_cast<void>(failed_run(session));
        check(session.snapshot().poisoned && session.snapshot().position==2 &&
              f.runtime->snapshot().successful_steps==2 && f.runtime->snapshot().failed_steps==1 &&
              state.owner_calls==2 && state.uploads==2 && state.reductions==2 && !state.upload_source,
              "complete/default policy executed past its full evidence capacity");
        const auto output=std::span(static_cast<const std::byte*>(session.output(0).device),d::hidden_bytes);
        check(std::all_of(output.begin(),output.end(),[](auto b){return b==std::byte{0xa5};}),
              "complete capacity failure committed a partial output");
      }
      rejected([&]{f.peer->store->finish();},"after error");
      rejected([&]{static_cast<void>(f.peer->store->report());},"not complete");
      f.retired();
    }
  }
  // The execution constructor, independently of the CPU preflight entry,
  // must also reject an unknown policy before creating any native work.
  rejected([]{Fixture f(false,1,"truncate",2);},"record policy");
  check(!state.allocations && !state.connections && !state.fd_calls && !state.owner_calls,
        "invalid record policy reached Owner/Peer/device activation");
}
} // namespace ct

int main() {
  try {
    ct::cpu_execution_capacity_is_checked_before_any_native_activation();
    ct::complete_policy_preserves_full_reports_and_rejects_overflow_at_execution();
    ct::bounded_records_do_not_limit_model_execution_across_reset();
    ct::counter_overflow_rejects_without_another_reduction();
    ct::local_only_sessions_and_empty_owners();
    ct::balanced_replicated_routes_are_evenly_dispatched();
    ct::standalone_worker_executes_each_request_once();
    ct::modulo_routes_support_shared_tail_for_every_split();
    ct::session_cancellation(false);ct::session_cancellation(true);
    using R=mirage::RuntimeErrorCode;using M=mirage::model_runtime_candidate::ModelRuntimeErrorCode;
    for(const auto& [source,expected]:{std::pair{R::io_failure,M::io_failure},
        {R::resource_exhausted,M::resource_exhausted},{R::stale_completion,M::stale_generation},
        {R::shutting_down,M::shutting_down}})ct::session_owner_error(source,std::nullopt,expected);
    ct::session_owner_error(std::nullopt,std::errc::operation_canceled,M::cancelled);
    ct::session_owner_error(std::nullopt,std::errc::io_error,M::launch_failure);
    using F=ct::ResultFault;
    for(auto fault:{F::sequence,F::routes,F::authentication,F::invalid_frame})ct::session_result_fault(fault,M::unsupported_plugin);
    for(auto fault:{F::truncated,F::timeout})ct::session_result_fault(fault,M::io_failure);
    ct::staging_and_reset();ct::cancellation(true);ct::cancellation(false);
    std::cout<<"ClusterStore host lifecycle PASS: CPU execution capacity/overflow admission, "
                 "legacy complete policy and bounded observation across real ModelSession reset, "
                 "cumulative idle Owner counters and checked U64 overflow, "
                 "N=1 local-only and empty-owner rejection, "
                 "standalone Worker single execution and modulo 0..8 shared-tail splits, "
                 "idle release, deferred staging, monotonic reset, "
                 "ModelSession cancellation/PackageRuntime/transport error codes and counters, "
                 "EOF/wrong sequence/no reuse; actual Owner/Package/CUDA qualification=false\n";
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
