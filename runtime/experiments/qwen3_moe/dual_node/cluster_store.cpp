#include "cluster_store.hpp"
#include "owner_executor.hpp"
#include "../../../modules/expert_transport/peer_connection.hpp"
#if defined(MIRAGE_QWEN3_RDMA_CONTROL)
#include "rdma_peer.hpp"
#endif
#include "package_runtime_adapter.hpp"
#include "sha256.hpp"
#include "strict_json.hpp"
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace mirage::experiments::qwen3_moe::dual_node {
namespace {
namespace t=expert_transport;
namespace m=model_runtime_candidate;
// Reuse the already-tested model-independent native connection/file boundary.
namespace connection=mirage::expert_transport;
using Json=nlohmann::json;
using Clock=std::chrono::steady_clock;
constexpr auto idle_slot=std::numeric_limits<std::size_t>::max();
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void cuda(CUresult value,const char* why){require(value==CUDA_SUCCESS,why);}
std::uint64_t elapsed(Clock::time_point start){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();}
t::Digest hash(const std::string& bytes){detail::Sha256 h;const auto data=std::as_bytes(std::span(bytes));h.update(data.data(),data.size());return h.finish();}
std::string hex(std::span<const std::byte> bytes){
  constexpr char digits[]="0123456789abcdef";std::string value(bytes.size()*2,'0');
  for(std::size_t i=0;i<bytes.size();++i){auto b=std::to_integer<unsigned>(bytes[i]);value[2*i]=digits[b>>4];value[2*i+1]=digits[b&15];}
  return value;
}
void fields(const Json& j,std::initializer_list<const char*> names){
  require(j.is_object() && j.size()==names.size(),"deployment fields differ");
  for(auto* name:names)require(j.contains(name),"deployment field missing");
}
std::uint64_t integer(const Json& j,std::uint64_t low,std::uint64_t high){
  require(j.is_number_integer() && j>=low && j<=high,"deployment integer differs");return j.get<std::uint64_t>();
}
struct Domain {std::uint32_t layer,node;};
struct Owner {std::string ip,uuid;t::Digest activation;std::uint16_t port;};
struct Configuration {
  t::Digest deployment,connection_id;
  std::vector<Domain> domains;
  std::vector<Owner> owners;
  std::uint32_t positions{},sessions{},timeout_ms{};
  explicit Configuration(const std::filesystem::path& file){
    const auto raw=connection::read_regular_file(file,1024*1024);deployment=hash(raw);
    auto j=detail::parse_strict_json(raw);
    fields(j,{"schema_version","connection","owners","domains","positions","sessions","timeout_ms"});
    integer(j.at("schema_version"),1,1);
    connection_id=connection::parse_digest(j.at("connection").get<std::string>());
    positions=integer(j.at("positions"),1,8192);sessions=integer(j.at("sessions"),1,16);
    timeout_ms=integer(j.at("timeout_ms"),1000,600000);
    const auto& list=j.at("owners");require(list.is_array() && list.size()>=1 && list.size()<=2,"control requires one or two Owners");
    for(std::size_t i=0;i<list.size();++i){
      const auto& o=list[i];fields(o,{"rank","ip","port","activation_sha256","gpu_uuid_hex"});
      require(integer(o.at("rank"),0,1)==i,"owner ranks must be contiguous");
      Owner value{o.at("ip").get<std::string>(),o.at("gpu_uuid_hex").get<std::string>(),
        connection::parse_digest(o.at("activation_sha256").get<std::string>()),
        static_cast<std::uint16_t>(integer(o.at("port"),i?1024:0,i?65535:0))};
      require(value.uuid.size()==32 && std::all_of(value.uuid.begin(),value.uuid.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');}),"GPU UUID differs");
      for(const auto& prior:owners)require(prior.ip!=value.ip && prior.uuid!=value.uuid,"duplicate Owner endpoint/GPU");
      owners.push_back(std::move(value));
    }
    const auto& nodes=j.at("domains");require(nodes.is_array() && nodes.size()==48,"complete Qwen domains required");
    for(const auto& item:nodes){
      fields(item,{"layer","node"});
      Domain d{static_cast<std::uint32_t>(integer(item.at("layer"),0,47)),static_cast<std::uint32_t>(integer(item.at("node"),0,65535))};
      for(const auto& prior:domains)require(prior.layer!=d.layer && prior.node!=d.node,"duplicate routed domain/node");
      domains.push_back(d);
    }
  }
  const Domain& domain(std::uint32_t layer) const {
    const auto found=std::find_if(domains.begin(),domains.end(),[&](auto d){return d.layer==layer;});
    require(found!=domains.end(),"unknown routed layer");return *found;
  }
  std::vector<std::uint32_t> layers() const {std::vector<std::uint32_t> v;for(auto d:domains)v.push_back(d.layer);return v;}
  void admit(std::size_t rank,const std::filesystem::path& activation) const {
    require(rank<owners.size() && hash(connection::read_regular_file(activation,1024*1024))==owners[rank].activation,"Owner activation SHA differs");
  }
  t::Deadline deadline() const {return Clock::now()+std::chrono::milliseconds(timeout_ms);}
  connection::PeerEndpoint endpoint(bool head) const {
    require(owners.size()==2,"no remote Owner configured");
    return {owners[head?0:1].ip,owners[head?1:0].ip,owners[1].port};
  }
  t::FrameHeader control(t::MessageKind kind,std::uint64_t sequence) const {
    return {kind,deployment,connection_id,sequence,0,0,1,0,0,0,0,t::RemoteStatus::success};
  }
};
void checked(t::IoStatus s){
  if(s==t::IoStatus::success)return;
  using Code=m::ExpertStoreErrorCode;
  throw m::ExpertStoreError(s==t::IoStatus::cancelled?Code::cancelled:Code::io_failure,
      "Qwen owner transport failed; no retry, status="+std::to_string(static_cast<unsigned>(s)));
}
#if defined(MIRAGE_QWEN3_RDMA_CONTROL)
// Private experiment: select one typed channel at build time. No fallback,
// protocol change, runtime transport factory, or RDMA handle disguised as FD.
struct OwnerPeer final {
  t::RdmaPeer native;
  OwnerPeer(bool server,const connection::PeerEndpoint& ep,t::Deadline deadline,const std::atomic_bool& cancel)
    :native(server,ep.local_ip,ep.peer_ip,ep.port,wire_limits,deadline,cancel){}
  void close() noexcept {native.close();}
};
inline constexpr auto transport_name="rdma-rc";
#else
using OwnerPeer=connection::PeerConnection;
inline constexpr auto transport_name="tcp";
#endif
void send(OwnerPeer& peer,const t::Digest& key,const t::FrameHeader& h,
          std::span<const std::byte> body,t::Deadline deadline,const std::atomic_bool& cancel){
#if defined(MIRAGE_QWEN3_RDMA_CONTROL)
  checked(peer.native.send(key,h,body,deadline,cancel));
#else
  checked(t::send_frame(peer.fd(),key,h,body,wire_limits,deadline,cancel));
#endif
}
t::ReceivedFrame receive(OwnerPeer& peer,const t::Digest& key,
    std::span<std::byte> body,t::Deadline deadline,const std::atomic_bool& cancel){
#if defined(MIRAGE_QWEN3_RDMA_CONTROL)
  auto f=peer.native.receive(key,body,deadline,cancel);
#else
  auto f=t::receive_frame(peer.fd(),key,body,wire_limits,deadline,cancel);
#endif
  checked(f.status);return f;
}
struct Totals {
  OwnerMetrics metrics;
  std::uint64_t requests{},routes{};
  void add(const OwnerMetrics& m,std::size_t count){
    metrics.filesystem_reads+=m.filesystem_reads;metrics.filesystem_bytes+=m.filesystem_bytes;
    metrics.hit_experts+=m.hit_experts;metrics.acquire_ns+=m.acquire_ns;metrics.compute_readback_ns+=m.compute_readback_ns;
    ++requests;routes+=count;
  }
  Json json() const {return {{"requests",requests},{"routes",routes},{"filesystem_reads",metrics.filesystem_reads},
    {"filesystem_bytes",metrics.filesystem_bytes},{"hit_experts",metrics.hit_experts},
    {"acquire_ns",metrics.acquire_ns},{"compute_readback_ns",metrics.compute_readback_ns}};}
};
struct ContextScope {
  CUcontext context;
  explicit ContextScope(CUcontext c):context(c){cuda(cuCtxPushCurrent(c),"cluster context push failed");}
  ~ContextScope(){CUcontext popped{};if(cuCtxPopCurrent(&popped)!=CUDA_SUCCESS || popped!=context)std::terminate();}
};
struct Routes {
  std::array<Route,maximum_routes> values{};
  std::size_t count{};
  std::span<const Route> span() const {return std::span(values).first(count);}
};
} // namespace

struct ClusterStore::Impl {
  Configuration config;
  t::Digest key;
  std::unique_ptr<OwnerExecutor> owner;
  std::unique_ptr<OwnerPeer> peer;
  std::vector<std::byte> outgoing,incoming,local_outputs;
  std::array<Routes,2> routes;
  std::array<Totals,2> totals{};
  std::vector<std::pair<const ResidentNodeDescriptorV1*,std::uint32_t>> admitted;
  CUcontext context{};
  CUdeviceptr rows_device{};
  void* staging{};
  std::atomic_size_t pending{idle_slot};
  std::atomic_bool stopped{false};
  std::atomic_flag busy=ATOMIC_FLAG_INIT;
  bool poisoned{},finished{};
  std::uint64_t next{2},calls{},dispatch_ns{},send_ns{},receive_ns{},host_transfer_ns{},reduce_enqueue_ns{};
  Impl(const std::filesystem::path& deployment,const std::filesystem::path& keyfile)
      :config(deployment),key(connection::private_key(keyfile)){}
  void quarantine() noexcept {poisoned=true;stopped.store(true);if(peer)peer->close();}
  ~Impl(){
    quarantine();if(!context)return;ContextScope current(context);
    if(cuCtxSynchronize()!=CUDA_SUCCESS)std::terminate();
    owner.reset();
    if(rows_device && cuMemFree(rows_device)!=CUDA_SUCCESS)std::terminate();
    if(staging && cuMemFreeHost(staging)!=CUDA_SUCCESS)std::terminate();
  }
  void initialize(std::unique_ptr<PackageRuntime> pool,const m::PlanSpec& plan,const std::filesystem::path& activation){
    config.admit(0,activation);
    require(plan.max_positions==config.positions && plan.max_sessions==config.sessions && plan.routed_domains.size()==48,"deployment/Plan differ");
    for(const auto& d:plan.routed_domains)require(d.expert_pool==0 && d.expert_node==config.domain(d.layer_id).node,"routed Plan node differs");
    cuda(cuCtxGetCurrent(&context),"cluster current context failed");require(context,"cluster context missing");
    owner=std::make_unique<OwnerExecutor>(std::move(pool),config.layers(),0,config.owners.size());
    require(hex(owner->device_uuid())==config.owners[0].uuid,"Head GPU differs");
    cuda(cuMemAlloc(&rows_device,maximum_routes*hidden_bytes),"Head rows allocation failed");
    cuda(cuMemHostAlloc(&staging,(maximum_tokens+maximum_routes)*hidden_bytes,0),"Head staging allocation failed");
    local_outputs.resize(maximum_routes*hidden_bytes);
    if(config.owners.size()==2){outgoing.resize(maximum_payload);incoming.resize(maximum_payload);}
    admitted.reserve(48);
    if(config.owners.size()==2){
      auto deadline=config.deadline();peer=std::make_unique<OwnerPeer>(false,config.endpoint(true),deadline,stopped);
      const auto hello=config.control(t::MessageKind::hello,1);send(*peer,key,hello,{},deadline,stopped);
      auto ready=receive(*peer,key,incoming,deadline,stopped);
      require(response_matches(hello,ready,t::MessageKind::ready) && ready.payload_bytes==0,"Owner ready differs");
    }
  }
  void dispatch(std::size_t slot,const m::RoutedDispatch& input,const std::atomic_bool& cancel){
    require(!busy.test_and_set(),"concurrent cluster dispatch");
    struct Guard {std::atomic_flag& flag;~Guard(){flag.clear();}} guard{busy};
    require(pending.load()==idle_slot,"previous cluster step has not retired");
    const auto begin=Clock::now();
    try{
      require(!poisoned && !finished,"cluster is not dispatchable");
      if(stopped.load())throw m::ExpertStoreError(m::ExpertStoreErrorCode::shutting_down,"cluster stopped");
      if(cancel.load())throw m::ExpertStoreError(m::ExpertStoreErrorCode::cancelled,"cluster cancelled");
      const auto& launch=input.launch;const auto tokens=launch.tokens;
      require(slot<config.sessions && input.domain && launch.descriptor && tokens>=1 && tokens<=maximum_tokens &&
        launch.position<config.positions && tokens<=config.positions-launch.position && input.route_ids.size()==tokens*8 &&
        launch.inputs && launch.outputs && launch.stream,"cluster dispatch shape differs");
      const auto& domain=config.domain(input.domain->layer_id);
      require(input.domain->top_k==8 && input.domain->expert_count==128 && input.domain->expert_id_start==0 &&
        std::any_of(admitted.begin(),admitted.end(),[&](auto x){return x.first==launch.descriptor && x.second==domain.layer;}),"cluster node not admitted");
      for(auto& r:routes)r.count=0;
      std::array<bool,128> seen{};std::size_t unique{};
      for(std::size_t i=0;i<input.route_ids.size();++i){
        const auto eid=input.route_ids[i];require(eid<128,"Expert outside domain");
        for(std::size_t j=i-i%8;j<i;++j)require(input.route_ids[j]!=eid,"duplicate Expert in token");
        if(!seen[eid]){seen[eid]=true;++unique;require(std::count(input.demand.begin(),input.demand.end(),ExpertKey{domain.layer,eid})==1,"demand/route mismatch");}
        auto& r=routes[eid%config.owners.size()];r.values[r.count++]={static_cast<std::uint32_t>(i),eid};
      }
      require(unique==input.demand.size(),"extra demand Expert");
      require(launch.inputs[0] && launch.inputs[1] && launch.inputs[2] && launch.outputs[0],"missing routed operand");
      ContextScope current(context);auto stream=static_cast<CUstream>(launch.stream);
      auto* host=static_cast<std::byte*>(staging);auto hidden=std::span(host,tokens*hidden_bytes);
      auto rows=std::span(host+maximum_tokens*hidden_bytes,tokens*8*hidden_bytes);
      auto started=Clock::now();
      cuda(cuMemcpyDtoHAsync(host,reinterpret_cast<CUdeviceptr>(launch.inputs[0]),hidden.size(),stream),"Head hidden readback failed");
      cuda(cuStreamSynchronize(stream),"Head upstream drain failed");host_transfer_ns+=elapsed(started);
      pending.store(slot);const auto deadline=config.deadline();t::FrameHeader request{};
      if(routes[1].count){
        require(peer && next<std::numeric_limits<std::uint64_t>::max(),"remote sequence exhausted");
        request={t::MessageKind::execute,config.deployment,config.connection_id,next++,launch.session_id,launch.position,
          1,domain.node,domain.layer,static_cast<std::uint32_t>(tokens),static_cast<std::uint32_t>(routes[1].count),t::RemoteStatus::success};
        const auto size=encode_request(routes[1].span(),tokens,hidden,outgoing);require(size,"request encode failed");
        started=Clock::now();send(*peer,key,request,std::span(outgoing).first(size),deadline,cancel);send_ns+=elapsed(started);
      }
      if(routes[0].count){
        auto output=std::span(local_outputs).first(routes[0].count*hidden_bytes);
        const auto metrics=owner->execute(domain.layer,tokens,routes[0].span(),hidden,output,cancel);totals[0].add(metrics,routes[0].count);
        for(std::size_t i=0;i<routes[0].count;++i)std::memcpy(rows.data()+routes[0].values[i].ordinal*hidden_bytes,output.data()+i*hidden_bytes,hidden_bytes);
      }
      if(routes[1].count){
        started=Clock::now();auto received=receive(*peer,key,incoming,deadline,cancel);receive_ns+=elapsed(started);
        require(response_matches(request,received,t::MessageKind::result),"Owner response identity differs");
        ResultView result{};require(decode_result(std::span(incoming).first(received.payload_bytes),tokens,routes[1].span(),result),"Owner result differs");
        totals[1].add(result.metrics,routes[1].count);
        for(std::size_t i=0;i<routes[1].count;++i)std::memcpy(rows.data()+routes[1].values[i].ordinal*hidden_bytes,result.outputs.data()+i*hidden_bytes,hidden_bytes);
      }
      if(cancel.load())throw m::ExpertStoreError(m::ExpertStoreErrorCode::cancelled,"cluster cancelled before reduction");
      if(stopped.load())throw m::ExpertStoreError(m::ExpertStoreErrorCode::shutting_down,"cluster stopped before reduction");
      if(Clock::now()>=deadline)throw m::ExpertStoreError(m::ExpertStoreErrorCode::io_failure,"cluster deadline expired before reduction");
      started=Clock::now();cuda(cuMemcpyHtoDAsync(rows_device,rows.data(),rows.size(),stream),"Head row upload failed");
      require(owner->reduce(reinterpret_cast<const void*>(rows_device),launch.inputs[2],launch.outputs[0],tokens,stream)==KernelStatusV1::success,"Top8 fixed-order reduction failed");
      reduce_enqueue_ns+=elapsed(started);++calls;dispatch_ns+=elapsed(begin);
      // ModelRuntime records completion after this enqueue and releases staging.
    }catch(...){quarantine();throw;}
  }
};
ClusterStore::ClusterStore(std::unique_ptr<PackageRuntime> pool,const m::PlanSpec& plan,
    const std::filesystem::path& activation,const std::filesystem::path& deployment,const std::filesystem::path& key)
    :impl_(std::make_unique<Impl>(deployment,key)){impl_->initialize(std::move(pool),plan,activation);}
ClusterStore::~ClusterStore()=default;
m::ExpertStoreContract ClusterStore::contract() const noexcept {
  const auto c=impl_->owner->contract();return {c.kernel_id,c.target_sm,c.quantization_id,c.block_alignment,c.block_bytes,
    c.workspace_bytes_per_token,c.workspace_max_tokens,impl_->config.sessions,c.supports_routed_launch};
}
void ClusterStore::validate_routed_node(const ResidentNodeDescriptorV1& node,const RoutedDomainDescriptorV1& domain) const {
  impl_->config.domain(domain.layer_id);require(impl_->calls==0 && impl_->admitted.size()<48,"cluster admissions sealed");
  require(std::none_of(impl_->admitted.begin(),impl_->admitted.end(),[&](auto prior){return prior.first==&node || prior.second==domain.layer_id;}),"duplicate cluster admission");
  impl_->owner->validate_routed_node(node,domain);impl_->admitted.emplace_back(&node,domain.layer_id);
}
void ClusterStore::dispatch_routed(std::size_t slot,const m::RoutedDispatch& d,const std::atomic_bool& cancel){
  try{impl_->dispatch(slot,d,cancel);}catch(const RuntimeError& e){throw m::translate_package_runtime_error(e);}
  catch(const std::system_error& e){if(e.code()==std::errc::operation_canceled)throw m::ExpertStoreError(m::ExpertStoreErrorCode::cancelled,e.what());throw;}
}
void ClusterStore::release(std::size_t slot) noexcept {auto expected=slot;impl_->pending.compare_exchange_strong(expected,idle_slot);}
void ClusterStore::shutdown() noexcept {impl_->stopped.store(true);if(impl_->owner)impl_->owner->shutdown();}
void ClusterStore::finish(){
  require(impl_->pending.load()==idle_slot && !impl_->poisoned && !impl_->finished && !impl_->stopped.load(),"cluster close before retirement/after failure");
  try{
    if(impl_->peer){
      auto deadline=impl_->config.deadline();auto close=impl_->config.control(t::MessageKind::close,impl_->next++);
      send(*impl_->peer,impl_->key,close,{},deadline,impl_->stopped);
      auto ack=receive(*impl_->peer,impl_->key,impl_->incoming,deadline,impl_->stopped);
      require(ack.header==close && ack.payload_bytes==0,"Owner close differs");impl_->peer->close();
    }
    impl_->finished=true;
  }catch(...){impl_->quarantine();throw;}
}
std::string ClusterStore::statistics() const {
  require(impl_->pending.load()==idle_slot && !impl_->poisoned,"cluster statistics require completed forward");
  Json owners=Json::array();for(std::size_t i=0;i<impl_->config.owners.size();++i)owners.push_back(impl_->totals[i].json());
  return Json{{"kind","qwen3-exact-owner-control-v1"},{"owners",owners},{"calls",impl_->calls},
    {"transport",impl_->peer?transport_name:"none"},
    {"dispatch_ns",impl_->dispatch_ns},{"send_ns",impl_->send_ns},{"receive_wait_ns",impl_->receive_ns},
    {"hidden_readback_ns",impl_->host_transfer_ns},{"row_upload_reduce_enqueue_ns",impl_->reduce_enqueue_ns},
    {"deployment_sha256",hex(impl_->config.deployment)},{"authenticated_close",impl_->finished}}.dump();
}
int run_owner_worker(const std::filesystem::path& activation,const std::filesystem::path& deployment,const std::filesystem::path& keyfile){
  Configuration config(deployment);config.admit(1,activation);auto key=connection::private_key(keyfile);
  OwnerExecutor owner(activation,config.layers(),1,config.owners.size());require(hex(owner.device_uuid())==config.owners[1].uuid,"Worker GPU differs");
  std::vector<std::byte> incoming(maximum_payload),outgoing(maximum_payload),rows(maximum_routes*hidden_bytes);
  std::vector<Route> route_storage(maximum_routes);std::atomic_bool cancel{false};
  auto deadline=config.deadline();OwnerPeer peer(true,config.endpoint(false),deadline,cancel);
  auto hello=receive(peer,key,incoming,deadline,cancel);require(hello.header==config.control(t::MessageKind::hello,1) && !hello.payload_bytes,"Worker hello differs");
  send(peer,key,config.control(t::MessageKind::ready,1),{},deadline,cancel);
  std::uint64_t next=2;Totals totals{};
  for(;;){
    deadline=config.deadline();auto received=receive(peer,key,incoming,deadline,cancel);const auto& h=received.header;
    require(h.sequence==next && next<std::numeric_limits<std::uint64_t>::max(),"Worker stale/exhausted sequence");
    if(h.kind==t::MessageKind::close){
      require(h==config.control(t::MessageKind::close,next) && !received.payload_bytes,"Worker close differs");
      send(peer,key,h,{},deadline,cancel);peer.close();break;
    }
    require(h.kind==t::MessageKind::execute && h.deployment==config.deployment && h.connection==config.connection_id &&
      h.owner==1 && h.status==t::RemoteStatus::success && h.tokens>=1 && h.tokens<=maximum_tokens &&
      h.position<config.positions && h.tokens<=config.positions-h.position && h.node==config.domain(h.domain).node,"Worker execute identity differs");
    RequestView request{};require(decode_request(std::span(incoming).first(received.payload_bytes),h.tokens,h.route_count,1,2,route_storage,request),"Worker routes/ownership differ");
    auto output=std::span(rows).first(h.route_count*hidden_bytes);
    auto metrics=owner.execute(h.domain,h.tokens,request.routes,request.hidden,output,cancel);
    auto size=encode_result(request.routes,h.tokens,metrics,output,outgoing);require(size,"Worker result encoding failed");
    auto response=h;response.kind=t::MessageKind::result;send(peer,key,response,std::span(outgoing).first(size),deadline,cancel);
    totals.add(metrics,h.route_count);++next;
  }
  owner.shutdown();auto result=totals.json();result["authenticated_close"]=true;result["deployment_sha256"]=hex(config.deployment);
  result["transport"]=transport_name;
  std::cout<<result.dump()<<'\n';require(std::cout.good(),"Worker result output failed");return 0;
}
} // namespace mirage::experiments::qwen3_moe::dual_node
