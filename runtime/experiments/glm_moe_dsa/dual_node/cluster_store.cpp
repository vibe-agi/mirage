#include "cluster_store.hpp"
#include "owner_executor.hpp"
#include "peer_connection.hpp"
#if defined(MIRAGE_GLM53_RDMA_CONTROL)
#include "rdma_peer.hpp"
#endif
#include "route_wire.hpp"
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
#include "remote_shared_runtime.hpp"
#include "shared_result_wire.hpp"
#include "shared_worker_executor.hpp"
#endif
#include "package_runtime_adapter.hpp"
#include "sha256.hpp"
#include "strict_json.hpp"
#include "mirage/backends/deepgemm_aot/routed/driver_routed_bundle.hpp"
#include <cuda.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace {
namespace t = expert_transport;
namespace m = model_runtime_candidate;
namespace r = backends::deepgemm_aot::routed;
using Json = nlohmann::json;
// Permit one complete 64-output/reset diagnostic (10,050 dispatches).
// Normal runs still allocate only their explicitly requested bounded retention.
constexpr std::size_t max_owners = 16, max_records = 16'384;
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
constexpr std::size_t cluster_maximum_payload = shared_maximum_payload;
constexpr auto cluster_wire_limits = shared_wire_limits;
#else
constexpr std::size_t cluster_maximum_payload = maximum_payload;
constexpr auto cluster_wire_limits = wire_limits;
#endif
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void cuda(CUresult code, const char* why) { require(code == CUDA_SUCCESS, why); }
void protocol(bool ok,const char* why) {
  if(!ok)throw m::ExpertStoreError(m::ExpertStoreErrorCode::unsupported_contract,why);
}
void check_transport(t::IoStatus status,const char* operation) {
  using Code=m::ExpertStoreErrorCode;
  Code code=Code::io_failure;const char* reason="unknown transport status";
  switch(status) {
    case t::IoStatus::success:return;
    case t::IoStatus::cancelled:code=Code::cancelled;reason="cancelled";break;
    case t::IoStatus::closed:reason="EOF/closed";break;
    case t::IoStatus::timeout:reason="timeout";break;
    case t::IoStatus::io_failure:reason="I/O failure";break;
    case t::IoStatus::invalid_frame:code=Code::unsupported_contract;reason="invalid frame";break;
    case t::IoStatus::authentication_failed:code=Code::unsupported_contract;reason="authentication failed";break;
    default:code=Code::unsupported_contract;break;
  }
  throw m::ExpertStoreError(code,std::string(operation)+": "+reason);
}
t::Digest hash(std::span<const std::byte> bytes) {
  mirage::detail::Sha256 digest; digest.update(bytes.data(), bytes.size()); return digest.finish();
}
t::Digest hash(const std::string& bytes) { return hash(std::as_bytes(std::span(bytes))); }
std::string hex(std::span<const std::byte> bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result(bytes.size()*2, '0');
  for (std::size_t i=0;i<bytes.size();++i) {
    auto value=std::to_integer<unsigned>(bytes[i]);
    result[2*i]=digits[value>>4]; result[2*i+1]=digits[value&15];
  }
  return result;
}
std::uint64_t integer(const Json& item, std::uint64_t low, std::uint64_t high) {
  require(item.is_number_unsigned() || (item.is_number_integer() && item.get<std::int64_t>()>=0),
          "deployment integer type differs");
  auto value=item.get<std::uint64_t>(); require(value>=low && value<=high, "deployment integer outside bound"); return value;
}
void fields(const Json& value, std::initializer_list<const char*> names) {
  require(value.is_object() && value.size()==names.size(), "deployment fields differ");
  for (const auto* name:names) require(value.contains(name), "deployment field missing");
}
struct Domain { std::uint32_t layer, node; };
struct Owner { std::string ip, uuid; std::uint16_t port; t::Digest activation; };
struct Configuration {
  t::Digest deployment, connection, routed_receipt;
  std::vector<Owner> owners;
  std::vector<Domain> domains;
  std::uint64_t positions{}, sessions{};
  std::size_t record_limit{};
  bool bounded_records{};
  bool balanced_replicated{};
  unsigned timeout_ms{};
  explicit Configuration(const std::filesystem::path& path) {
    auto raw=read_regular_file(path, 1024*1024); deployment=hash(raw);
    auto j=mirage::detail::parse_strict_json(raw);
    if(j.contains("record_policy")) {
      const auto& policy=j.at("record_policy");
      require(policy.is_string() && (policy=="complete" || policy=="bounded"),
              "deployment record policy must be complete or bounded");
      bounded_records=policy=="bounded";
      j.erase("record_policy");
    }
    if(j.contains("route_policy")) {
      const auto& policy=j.at("route_policy");
      require(policy.is_string() &&
              (policy=="modulo" || policy=="balanced-replicated"),
              "deployment route policy must be modulo or balanced-replicated");
      balanced_replicated=policy=="balanced-replicated";
      j.erase("route_policy");
    }
    fields(j,{"schema_version","connection","routed_receipt_sha256","owners","domains","positions","sessions","record_limit","timeout_ms"});
    require(integer(j.at("schema_version"),1,1)==1, "deployment v1 required");
    connection=parse_digest(j.at("connection").get<std::string>());
    routed_receipt=parse_digest(j.at("routed_receipt_sha256").get<std::string>());
    positions=integer(j.at("positions"),1,128); sessions=integer(j.at("sessions"),1,16);
    record_limit=integer(j.at("record_limit"),1,max_records);
    timeout_ms=static_cast<unsigned>(integer(j.at("timeout_ms"),1000,3'600'000));
    // N=1 uses this same Owner path without creating any peer connection.
    const auto& list=j.at("owners"); require(list.is_array() && list.size()>=1 && list.size()<=max_owners,"owner count outside bound");
    for (std::size_t i=0;i<list.size();++i) {
      const auto& item=list[i]; fields(item,{"rank","ip","port","activation_sha256","gpu_uuid_hex"});
      require(integer(item.at("rank"),0,max_owners-1)==i,"owner ranks must be contiguous");
      Owner owner{item.at("ip").get<std::string>(),item.at("gpu_uuid_hex").get<std::string>(),
          static_cast<std::uint16_t>(integer(item.at("port"),i?1024:0,i?65535:0)),
          parse_digest(item.at("activation_sha256").get<std::string>())};
      require(owner.uuid.size()==32 && std::all_of(owner.uuid.begin(),owner.uuid.end(),[](char c){ return (c>='0'&&c<='9')||(c>='a'&&c<='f'); }),"owner UUID differs");
      for (const auto& prior:owners) require(prior.ip!=owner.ip && prior.uuid!=owner.uuid,"duplicate owner address/device");
      owners.push_back(std::move(owner));
    }
    require(!balanced_replicated || owners.size()<=maximum_routes,
            "balanced replicated placement has more owners than Top-K routes");
    const auto& nodes=j.at("domains"); require(nodes.is_array() && !nodes.empty() && nodes.size()<=75,"domain count outside bound");
    for (const auto& item:nodes) {
      fields(item,{"layer","node"});
      Domain d{static_cast<std::uint32_t>(integer(item.at("layer"),3,77)),
               static_cast<std::uint32_t>(integer(item.at("node"),0,65535))};
      for(const auto& prior:domains) require(prior.layer!=d.layer && prior.node!=d.node,"duplicate deployment domain");
      domains.push_back(d);
    }
  }
  t::Deadline deadline() const { return std::chrono::steady_clock::now()+std::chrono::milliseconds(timeout_ms); }
  const Domain& domain(std::uint32_t layer) const {
    auto found=std::find_if(domains.begin(),domains.end(),[&](const auto& d){return d.layer==layer;});
    require(found!=domains.end(),"unadmitted routed domain"); return *found;
  }
  std::vector<std::uint32_t> layers() const {
    std::vector<std::uint32_t> result; for(const auto& d:domains) result.push_back(d.layer); return result;
  }
  void admit(std::uint32_t rank,const std::filesystem::path& activation,const std::filesystem::path& bundle) const {
    require(rank<owners.size(),"unadmitted owner rank");
    require(hash(read_regular_file(activation,1024*1024))==owners[rank].activation,"actual activation SHA differs");
    require(hash(read_regular_file(bundle/"receipt.json",4*1024*1024))==routed_receipt,"actual AOT root SHA differs");
  }
  PeerEndpoint endpoint(std::uint32_t rank,bool head) const {
    require(rank && rank<owners.size(),"peer rank outside deployment");
    return {owners[head?0:rank].ip,owners[head?rank:0].ip,owners[rank].port};
  }
  t::FrameHeader control(std::uint32_t rank,t::MessageKind kind,std::uint64_t sequence) const {
    return {kind,deployment,connection,sequence,0,0,rank,0,0,0,0,t::RemoteStatus::success};
  }
};
#if defined(MIRAGE_GLM53_RDMA_CONTROL)
// Same authenticated wire and Owner lifecycle, one typed channel per build.
// There is no fallback, FD emulation, reconnect, or change to Expert execution.
struct OwnerPeer final {
  t::RdmaPeer native;
  OwnerPeer(bool server,const PeerEndpoint& ep,t::Deadline deadline,const std::atomic_bool& cancel)
      :native(server,ep.local_ip,ep.peer_ip,ep.port,cluster_wire_limits,deadline,cancel){}
  void close() noexcept {native.close();}
};
inline constexpr auto transport_name="rdma-rc";
static_assert(2*(t::wire_header_bytes+cluster_maximum_payload)*(max_owners-1)<8*1024*1024);
#else
using OwnerPeer=PeerConnection;
inline constexpr auto transport_name="tcp";
#endif
void send(OwnerPeer& socket,const t::Digest& key,const t::FrameHeader& h,
          std::span<const std::byte> body,t::Deadline deadline,const std::atomic_bool& cancel) {
#if defined(MIRAGE_GLM53_RDMA_CONTROL)
  check_transport(socket.native.send(key,h,body,deadline,cancel),"owner send failed; no retry");
#else
  check_transport(t::send_frame(socket.fd(),key,h,body,cluster_wire_limits,deadline,cancel),"owner send failed; no retry");
#endif
}
t::ReceivedFrame receive(OwnerPeer& socket,const t::Digest& key,std::span<std::byte> body,
                         t::Deadline deadline,const std::atomic_bool& cancel) {
#if defined(MIRAGE_GLM53_RDMA_CONTROL)
  auto value=socket.native.receive(key,body,deadline,cancel);
#else
  auto value=t::receive_frame(socket.fd(),key,body,cluster_wire_limits,deadline,cancel);
#endif
  check_transport(value.status,"owner receive failed; quarantine connection");return value;
}
struct CallRecord {
  t::FrameHeader request{};
  t::Digest request_sha{}, result_sha{};
  OwnerMetrics metrics{};
};
struct OwnerCounters {
  std::uint64_t calls{},route_count{};
  OwnerMetrics metrics{};
  void add(const CallRecord& call) {
    if(!call.request.route_count)return;
    auto accumulate=[](std::uint64_t& value,std::uint64_t delta) {
      require(delta<=std::numeric_limits<std::uint64_t>::max()-value,"owner counters overflow");
      value+=delta;
    };
    accumulate(calls,1);accumulate(route_count,call.request.route_count);
    accumulate(metrics.filesystem_reads,call.metrics.filesystem_reads);
    accumulate(metrics.filesystem_bytes,call.metrics.filesystem_bytes);
    accumulate(metrics.hit_experts,call.metrics.hit_experts);
    accumulate(metrics.acquire_ns,call.metrics.acquire_ns);
    accumulate(metrics.compute_readback_ns,call.metrics.compute_readback_ns);
  }
};
// Fixed payload accounting only; JSON is constructed at idle observation points.
static_assert(sizeof(OwnerCounters)*max_owners<=1024);
Json counters_json(std::span<const OwnerCounters> totals,std::uint32_t first_owner) {
  Json owners=Json::array();
  for(std::size_t i=0;i<totals.size();++i) {
    const auto& c=totals[i];
    owners.push_back({{"owner",first_owner+i},{"calls",c.calls},{"route_count",c.route_count},
        {"filesystem_reads",c.metrics.filesystem_reads},{"filesystem_bytes",c.metrics.filesystem_bytes},
        {"hit_experts",c.metrics.hit_experts},{"acquire_ns",c.metrics.acquire_ns},
        {"compute_readback_ns",c.metrics.compute_readback_ns}});
  }
  return {{"transport",transport_name},{"owners",owners}};
}
Json record_json(const CallRecord& value) {
  const auto& h=value.request;
  return {{"sequence",h.sequence},{"session",h.session_id},{"position",h.position},{"node",h.node},
      {"layer",h.domain},{"owner",h.owner},{"route_count",h.route_count},
      {"request_payload_sha256",hex(value.request_sha)},{"result_payload_sha256",hex(value.result_sha)},
      {"filesystem_reads",value.metrics.filesystem_reads},{"filesystem_bytes",value.metrics.filesystem_bytes},
      {"hit_experts",value.metrics.hit_experts},{"acquire_ns",value.metrics.acquire_ns},
      {"compute_readback_ns",value.metrics.compute_readback_ns}};
}
Json lease_json(const OwnerExecutionEvidence& e) {
  Json routes=Json::array();
  for(std::size_t i=0;i<e.count;++i) {
    const auto& r=e.leases[i]; routes.push_back({{"ordinal",r.route.ordinal},{"expert_id",r.route.expert_id},
        {"layer",r.layer},{"page",r.page},{"generation",r.generation},{"device_block",r.device_block},{"block_bytes",r.block_bytes}});
  }
  return {{"leases",routes},{"launched",e.launched},{"completed",e.completed},{"retired",e.retired}};
}
struct Peer {
  std::unique_ptr<OwnerPeer> socket;
  std::uint64_t next=2;
  std::array<Route,8> routes{};
  std::size_t count{}, request_bytes{};
  std::array<std::byte,cluster_maximum_payload> outgoing{}, incoming{};
  t::FrameHeader request{};
};
struct DispatchRecord {
  std::array<CallRecord,max_owners> calls{};
  OwnerExecutionEvidence local{};
  std::array<std::uint32_t,8> ids{};
  std::uint64_t session{},position{};
  std::uint32_t layer{},node{};
};
struct ContextScope {
  CUcontext context;
  explicit ContextScope(CUcontext c):context(c){cuda(cuCtxPushCurrent(c),"cluster context push failed");}
  ~ContextScope(){ CUcontext popped{}; if(cuCtxPopCurrent(&popped)!=CUDA_SUCCESS || popped!=context) std::terminate(); }
};
} // namespace

struct ClusterStore::Impl {
  Configuration config;
  t::Digest key;
  std::unique_ptr<OwnerExecutor> owner;
  std::unique_ptr<r::DriverRoutedM1Bundle> primitives;
  std::shared_ptr<LocalOwnerTailHook> local_owner_tail;
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
  std::shared_ptr<RemoteSharedCoordinator> remote_shared;
#endif
  std::vector<Peer> peers;
  std::vector<DispatchRecord> records;
  std::array<OwnerCounters,max_owners> totals{};
  std::vector<std::pair<const ResidentNodeDescriptorV1*,std::uint32_t>> admitted_nodes;
  std::size_t used{}, session_capacity{};
  std::atomic_size_t pending_slot{std::numeric_limits<std::size_t>::max()};
  bool poisoned{},finished{};
  std::atomic_flag busy=ATOMIC_FLAG_INIT;
  std::atomic_bool stopped{false};
  CUcontext context{};
  CUdeviceptr rows_device{};
  void* staging{};
  Impl(const std::filesystem::path& deployment,const std::filesystem::path& keyfile,
       std::shared_ptr<LocalOwnerTailHook> tail
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
       ,std::shared_ptr<RemoteSharedCoordinator> shared
#endif
       )
      :config(deployment),key(private_key(keyfile)),local_owner_tail(std::move(tail))
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
      ,remote_shared(std::move(shared))
#endif
      {}
  void quarantine() noexcept {
    poisoned=true; stopped.store(true,std::memory_order_release);
    for(auto& peer:peers) if(peer.socket) peer.socket->close();
  }
  void check_dispatchable(const std::atomic_bool& cancelled) const {
    require(!poisoned && !finished,"cluster is not dispatchable");
    if(stopped.load(std::memory_order_acquire))
      throw m::ExpertStoreError(m::ExpertStoreErrorCode::shutting_down,"cluster is not dispatchable; stopped");
    if(cancelled.load(std::memory_order_acquire))
      throw m::ExpertStoreError(m::ExpertStoreErrorCode::cancelled,"cluster is not dispatchable; cancelled");
  }
  ~Impl(){
    quarantine();
    if(!context) return;
    ContextScope current(context);
    if(cuCtxSynchronize()!=CUDA_SUCCESS) std::terminate();
    owner.reset(); primitives.reset();
    if(rows_device && cuMemFree(rows_device)!=CUDA_SUCCESS) std::terminate();
    if(staging && cuMemFreeHost(staging)!=CUDA_SUCCESS) std::terminate();
  }
  void initialize(std::unique_ptr<PackageRuntime> pool,const m::PlanSpec& plan,
                  const std::filesystem::path& activation,const std::filesystem::path& bundle){
    config.admit(0,activation,bundle);
    if(local_owner_tail)
      require(config.owners.size()==2,
              "local Owner tail gate requires a two-owner deployment");
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
    if(remote_shared)require(config.owners.size()==2,"remote shared gate requires exactly two owners");
#endif
    require(plan.max_positions==config.positions && plan.max_sessions==config.sessions &&
            plan.routed_domains.size()==config.domains.size(),"deployment/actual Plan limits differ");
    for(const auto& d:plan.routed_domains) require(d.expert_pool==0 && d.expert_node==config.domain(d.layer_id).node,
                                                "deployment/actual Plan node differs");
    session_capacity=plan.max_sessions;
    cuda(cuCtxGetCurrent(&context),"cluster requires current context"); require(context,"cluster context missing");
    auto layers=config.layers();
    owner=std::make_unique<OwnerExecutor>(std::move(pool),bundle,layers,0,
        config.balanced_replicated?1:config.owners.size());
    require(hex(owner->device_uuid())==config.owners[0].uuid,"Head actual GPU differs");
    primitives=r::DriverRoutedM1Bundle::activate(bundle);
    cuda(cuMemAlloc(&rows_device,8*hidden_bytes),"Head route-row allocation failed");
    cuda(cuMemHostAlloc(&staging,
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
        (remote_shared?10:9)*hidden_bytes,
#else
        9*hidden_bytes,
#endif
        0),"Head pinned rows allocation failed");
    peers.resize(config.owners.size()); records.resize(config.record_limit);
    admitted_nodes.reserve(config.domains.size());
    for(std::uint32_t rank=1;rank<peers.size();++rank){
      auto& peer=peers[rank]; const auto deadline=config.deadline();
      peer.socket=std::make_unique<OwnerPeer>(false,config.endpoint(rank,true),deadline,stopped);
      auto hello=config.control(rank,t::MessageKind::hello,1);
      send(*peer.socket,key,hello,{},deadline,stopped);
      auto ready=receive(*peer.socket,key,peer.incoming,deadline,stopped);
      require(response_matches(hello,ready,t::MessageKind::ready) && ready.payload_bytes==0,"owner ready identity differs");
    }
  }
  void dispatch(std::size_t slot,const m::RoutedDispatch& input,const std::atomic_bool& cancelled){
    require(!busy.test_and_set(std::memory_order_acquire),"concurrent cluster dispatch rejected");
    struct Busy { std::atomic_flag& flag; ~Busy(){flag.clear(std::memory_order_release);} } guard{busy};
    // Reject another live session without poisoning or changing its transport.
    require(pending_slot.load()==std::numeric_limits<std::size_t>::max(),"cluster has outstanding session work");
    try{
      check_dispatchable(cancelled);
      require(slot<session_capacity && used<std::numeric_limits<std::size_t>::max() &&
              (config.bounded_records || used<records.size()) && input.domain && input.launch.descriptor &&
              input.launch.tokens==1 && input.launch.position<config.positions && input.route_ids.size()==8 &&
              input.domain->top_k==8 && input.launch.inputs && input.launch.outputs && input.launch.stream,
              "cluster logical dispatch shape differs");
      require(input.launch.descriptor->input_count==3 && input.launch.descriptor->output_count==1 &&
              input.domain->expert_id_start==0 && input.domain->expert_count==256 && input.demand.size()==8 &&
              std::any_of(admitted_nodes.begin(),admitted_nodes.end(),[&](const auto& node){
                return node.first==input.launch.descriptor && node.second==input.domain->layer_id;
              }),"cluster route descriptor was not admitted");
      const auto& domain=config.domain(input.domain->layer_id);
      // Only completed records are overwritten, after the previous Runtime
      // completion/release. Ring position is never a transport sequence.
      auto& record=records[used%records.size()]; record={}; record.layer=domain.layer; record.node=domain.node;
      record.session=input.launch.session_id; record.position=input.launch.position;
      for(auto& peer:peers) peer.count=0;
      for(std::size_t i=0;i<8;++i){
        const auto eid=input.route_ids[i]; require(eid<256,"cluster Expert outside fixed domain");
        for(std::size_t j=0;j<i;++j) require(input.route_ids[j]!=eid,"cluster duplicate Expert ID");
        require(std::count(input.demand.begin(),input.demand.end(),ExpertKey{domain.layer,eid})==1,
                "cluster stable-unique demand differs from routes");
        const auto rank=config.balanced_replicated?i%peers.size():eid%peers.size();
        auto& peer=peers[rank]; peer.routes[peer.count++]={static_cast<std::uint32_t>(i),eid}; record.ids[i]=eid;
      }
      // These private FP8 operand ports were accepted by the actual Plugin;
      // no dtype/port dispatch is added to Generic ModelRuntime.
      require(input.launch.inputs[0] && input.launch.inputs[1] && input.launch.inputs[2] && input.launch.outputs[0],
              "cluster admitted operand pointer missing");
      auto stream=static_cast<CUstream>(input.launch.stream); ContextScope current(context);
      auto* host=static_cast<std::byte*>(staging); auto hidden=std::span(host,hidden_bytes);
      auto rows=std::span(host+hidden_bytes,8*hidden_bytes);
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
      auto shared_output=std::span(host+9*hidden_bytes,hidden_bytes);
      bool got_remote_shared=false;
#endif
      cuda(cuMemcpyDtoHAsync(host,reinterpret_cast<CUdeviceptr>(input.launch.inputs[0]),hidden_bytes,stream),"Head hidden readback failed");
      cuda(cuStreamSynchronize(stream),"Head upstream completion failed");
      const auto deadline=config.deadline(); pending_slot.store(slot);
      for(std::uint32_t rank=0;rank<peers.size();++rank){
        auto& peer=peers[rank]; if(!peer.count) continue;
        require(peer.next<std::numeric_limits<std::uint64_t>::max(),"owner sequence exhausted");
        peer.request={t::MessageKind::execute,config.deployment,config.connection,peer.next++,
            input.launch.session_id,input.launch.position,rank,domain.node,domain.layer,1,
            static_cast<std::uint32_t>(peer.count),t::RemoteStatus::success};
        peer.request_bytes=encode_request(std::span(peer.routes).first(peer.count),hidden,peer.outgoing);
        require(peer.request_bytes,"cannot encode bounded owner request");
        record.calls[rank].request=peer.request; record.calls[rank].request_sha=hash(std::span(peer.outgoing).first(peer.request_bytes));
        if(rank) send(*peer.socket,key,peer.request,std::span(peer.outgoing).first(peer.request_bytes),deadline,cancelled);
      }
      auto& local=peers[0];
      if(local.count){
        auto outputs=std::span(local.incoming).first(local.count*hidden_bytes);
        auto metrics=owner->execute(domain.layer,std::span(local.routes).first(local.count),hidden,outputs,cancelled);
        record.local=owner->last_execution(); record.calls[0].metrics=metrics;
        auto result_size=encode_result(std::span(local.routes).first(local.count),metrics,outputs,local.outgoing);
        require(result_size,"cannot record local result"); record.calls[0].result_sha=hash(std::span(local.outgoing).first(result_size));
        for(std::size_t i=0;i<local.count;++i) std::memcpy(rows.data()+local.routes[i].ordinal*hidden_bytes,outputs.data()+i*hidden_bytes,hidden_bytes);
      }
      if(local_owner_tail){
        // The shared input is ready even when this Owner has no routed work.
        require(local_owner_tail->begin(domain.layer,input.launch)==KernelStatusV1::success,
                "local Owner tail launch failed");
      }
      for(std::uint32_t rank=1;rank<peers.size();++rank){
        auto& peer=peers[rank]; if(!peer.count) continue;
        auto received=receive(*peer.socket,key,peer.incoming,deadline,cancelled);
        ResultView result; auto body=std::span(peer.incoming).first(received.payload_bytes);
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
        if(remote_shared && rank==1){
          protocol(shared_response_matches(peer.request,received,t::MessageKind::result),"shared owner response identity differs");
          SharedResultView shared_result;
          protocol(decode_shared_result(body,std::span(peer.routes).first(peer.count),shared_result),"shared owner result shape/route differs");
          result=shared_result.routed;
          std::memcpy(shared_output.data(),shared_result.shared.data(),hidden_bytes);
          got_remote_shared=true;
        }else
#endif
        {
          protocol(response_matches(peer.request,received,t::MessageKind::result),"owner response identity differs");
          protocol(decode_result(body,std::span(peer.routes).first(peer.count),result),"owner result shape/route differs");
        }
        record.calls[rank].metrics=result.metrics; record.calls[rank].result_sha=hash(body);
        for(std::size_t i=0;i<peer.count;++i) std::memcpy(rows.data()+peer.routes[i].ordinal*hidden_bytes,result.outputs.data()+i*hidden_bytes,hidden_bytes);
      }
      check_dispatchable(cancelled);
      if(std::chrono::steady_clock::now()>=deadline)
        throw m::ExpertStoreError(m::ExpertStoreErrorCode::io_failure,"cluster deadline expired before reduction");
      // Check the entire update before enqueue/commit. A failed dispatch never
      // publishes partial totals; record-ring slots are not their storage.
      auto next_totals=totals;
      for(std::size_t rank=0;rank<peers.size();++rank)next_totals[rank].add(record.calls[rank]);
      cuda(cuMemcpyHtoDAsync(rows_device,rows.data(),rows.size(),stream),"Head row upload failed");
      require(primitives->weighted_reduce({rows_device,rows.size(),
          reinterpret_cast<CUdeviceptr>(input.launch.inputs[2]),32,
          reinterpret_cast<CUdeviceptr>(input.launch.outputs[0]),hidden_bytes,stream})==KernelStatusV1::success,
          "original ordinal weighted reduction failed");
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
      if(remote_shared){
        require(got_remote_shared==(peers[1].count!=0),"shared owner result presence differs");
        const auto shared=got_remote_shared
            ? std::span<const std::byte>(shared_output)
            : std::span<const std::byte>{};
        require(remote_shared->stage(domain.layer,input.launch,shared)==KernelStatusV1::success,
                "cannot stage remote shared Expert result");
      }
#endif
      totals=next_totals;
      ++used; // Runtime owns the completion event; staging is held until release.
    }catch(...){quarantine();throw;}
  }
};

ClusterStore::ClusterStore(std::unique_ptr<PackageRuntime> pool,const m::PlanSpec& plan,
    const std::filesystem::path& activation,const std::filesystem::path& bundle,
    const std::filesystem::path& deployment,const std::filesystem::path& key,
    std::shared_ptr<LocalOwnerTailHook> local_owner_tail
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
    ,std::shared_ptr<RemoteSharedCoordinator> remote_shared
#endif
    )
    :impl_(std::make_unique<Impl>(deployment,key,std::move(local_owner_tail)
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
        ,std::move(remote_shared)
#endif
        )){impl_->initialize(std::move(pool),plan,activation,bundle);}
ClusterStore::~ClusterStore()=default;
void ClusterStore::validate_execution_capacity(const std::filesystem::path& deployment,
                                               std::size_t max_forwards) {
  const Configuration config(deployment);
  require(max_forwards && max_forwards<=std::numeric_limits<std::size_t>::max()/config.domains.size(),
          "cluster execution count is zero or overflows the record counter");
  require(config.bounded_records || max_forwards*config.domains.size()<=config.record_limit,
          "complete cluster evidence cannot fit the requested execution; use bounded observation for normal runs");
}
m::ExpertStoreContract ClusterStore::contract() const noexcept {
  const auto c=impl_->owner->contract(); return {c.kernel_id,c.target_sm,c.quantization_id,c.block_alignment,
      c.block_bytes,c.workspace_bytes_per_token,c.workspace_max_tokens,impl_->session_capacity,c.supports_routed_launch};
}
void ClusterStore::validate_routed_node(const ResidentNodeDescriptorV1& node,const RoutedDomainDescriptorV1& domain) const {
  impl_->config.domain(domain.layer_id); impl_->owner->validate_routed_node(node,domain);
  require(impl_->used==0 && impl_->admitted_nodes.size()<impl_->config.domains.size(),"cluster node set already sealed/full");
  require(std::none_of(impl_->admitted_nodes.begin(),impl_->admitted_nodes.end(),[&](const auto& prior){
    return prior.first==&node || prior.second==domain.layer_id;
  }),"duplicate cluster node validation");
  impl_->admitted_nodes.emplace_back(&node,domain.layer_id);
}
void ClusterStore::dispatch_routed(std::size_t slot,const m::RoutedDispatch& request,const std::atomic_bool& cancelled){
  // Impl quarantines transport, and Owner unwinding drains/releases its Lease,
  // before constructing diagnostics. Never guess a cause from quarantine flags.
  try{impl_->dispatch(slot,request,cancelled);}
  catch(const RuntimeError& error){throw m::translate_package_runtime_error(error);}
  catch(const std::system_error& error){
    if(error.code()==std::errc::operation_canceled)
      throw m::ExpertStoreError(m::ExpertStoreErrorCode::cancelled,error.what());
    throw;
  }
}
void ClusterStore::release(std::size_t slot) noexcept {
  // Runtime also releases idle/failed sessions; these do not own another
  // session's pinned upload staging or its completion event.
  auto expected=slot;
  impl_->pending_slot.compare_exchange_strong(expected,std::numeric_limits<std::size_t>::max());
}
void ClusterStore::shutdown() noexcept {
  // ModelRuntime publishes every slot's cancellation before this callback.
  // Do not close/reuse a borrowed FD while its owner is in send/receive; that
  // same dispatch catches cancellation and quarantines after leaving IO.
  impl_->stopped.store(true,std::memory_order_release);
  if(impl_->owner)impl_->owner->shutdown();
}
void ClusterStore::finish(){
  require(impl_->pending_slot.load()==std::numeric_limits<std::size_t>::max() && !impl_->poisoned && !impl_->finished && !impl_->stopped.load(),"cluster close before retirement or after error");
  try{
    for(std::uint32_t rank=1;rank<impl_->peers.size();++rank){
      auto& peer=impl_->peers[rank];auto deadline=impl_->config.deadline();
      auto close=impl_->config.control(rank,t::MessageKind::close,peer.next++);
      send(*peer.socket,impl_->key,close,{},deadline,impl_->stopped);
      auto ack=receive(*peer.socket,impl_->key,peer.incoming,deadline,impl_->stopped);
      require(ack.header==close && ack.payload_bytes==0,"owner close identity differs");peer.socket->close();
    }
    impl_->finished=true;
  }catch(...){impl_->quarantine();throw;}
}
std::string ClusterStore::counters() const {
  require(!impl_->busy.test_and_set(std::memory_order_acquire),"cluster counters require idle unpoisoned store");
  struct Guard {std::atomic_flag& flag;~Guard(){flag.clear(std::memory_order_release);}} guard{impl_->busy};
  require(impl_->pending_slot.load()==std::numeric_limits<std::size_t>::max() && !impl_->poisoned,
          "cluster counters require idle unpoisoned store");
  return counters_json(std::span(impl_->totals).first(impl_->peers.size()),0).dump();
}
std::string ClusterStore::report() const {
  require(impl_->finished && impl_->pending_slot.load()==std::numeric_limits<std::size_t>::max() && !impl_->poisoned,"cluster report is not complete");
  Json records=Json::array();
  const auto retained=std::min(impl_->used,impl_->records.size());
  for(std::size_t i=impl_->used-retained;i<impl_->used;++i){
    const auto& d=impl_->records[i%impl_->records.size()];Json calls=Json::array();
    for(std::size_t rank=0;rank<impl_->peers.size();++rank)if(d.calls[rank].request.route_count)calls.push_back(record_json(d.calls[rank]));
    records.push_back({{"session",d.session},{"position",d.position},{"node",d.node},{"layer",d.layer},
        {"route_ids",d.ids},{"calls",calls},{"local",lease_json(d.local)}});
  }
  Json result={{"kind","owner-dispatch-head-v1"},{"deployment",hex(impl_->config.deployment)},
      {"connection",hex(impl_->config.connection)},{"owner_count",impl_->peers.size()},
      {"gpu_uuid_hex",hex(impl_->owner->device_uuid())},{"retired",true},{"records",records}};
  if(impl_->config.bounded_records) {
    result["record_policy"]="bounded";result["total_records"]=impl_->used;
    result["retained_records"]=retained;result["dropped_records"]=impl_->used-retained;
  }
  return result.dump();
}

namespace {
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
struct SharedWorkerInputs final {
  std::filesystem::path package,w13,w2;
  t::Digest receipt{};
};
#endif
int run_owner_worker_impl(const std::filesystem::path& activation,const std::filesystem::path& bundle,
    const std::filesystem::path& deployment,const std::filesystem::path& keyfile,std::uint32_t rank
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
    ,const SharedWorkerInputs* shared_inputs
#endif
    ){
  Configuration config(deployment); config.admit(rank,activation,bundle);require(rank>0,"Worker rank must be nonzero");
  auto key=private_key(keyfile);auto layers=config.layers();
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
  std::unique_ptr<SharedWorkerExecutor> shared;
  if(shared_inputs){
    require(config.owners.size()==2 && rank==1,"remote shared Worker requires rank 1 of exactly two owners");
    shared=std::make_unique<SharedWorkerExecutor>(shared_inputs->package,shared_inputs->receipt,
                                                  shared_inputs->w13,shared_inputs->w2,layers);
  }
#endif
  OwnerExecutor owner(activation,bundle,layers,
      config.balanced_replicated?0:rank,
      config.balanced_replicated?1:config.owners.size());
  require(hex(owner.device_uuid())==config.owners[rank].uuid,"Worker actual GPU differs");
  std::atomic_bool cancelled{false};auto deadline=config.deadline();
  OwnerPeer socket(true,config.endpoint(rank,false),deadline,cancelled);
  std::array<std::byte,cluster_maximum_payload> incoming{},outgoing{};
  std::array<std::byte,
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
      9*
#else
      8*
#endif
      hidden_bytes> rows{};
  std::vector<CallRecord> calls(config.record_limit);
  std::vector<OwnerExecutionEvidence> leases(config.record_limit);
  OwnerCounters totals{};
  auto hello=receive(socket,key,incoming,deadline,cancelled);
  require(hello.header==config.control(rank,t::MessageKind::hello,1) && !hello.payload_bytes,"Worker hello differs");
  send(socket,key,config.control(rank,t::MessageKind::ready,1),{},deadline,cancelled);
  std::uint64_t next=2;std::size_t used{};
  for(;;){
    deadline=config.deadline();auto received=receive(socket,key,incoming,deadline,cancelled);const auto& h=received.header;
    require(h.sequence==next && next<std::numeric_limits<std::uint64_t>::max(),"Worker stale/exhausted sequence");
    if(h.kind==t::MessageKind::close){
      require(h==config.control(rank,t::MessageKind::close,next) && !received.payload_bytes,"Worker close differs");
      send(socket,key,h,{},deadline,cancelled);socket.close();break;
    }
    require(used<std::numeric_limits<std::size_t>::max() &&
            (config.bounded_records || used<calls.size()),"Worker complete evidence capacity exhausted");
    require(h.kind==t::MessageKind::execute && h.deployment==config.deployment && h.connection==config.connection &&
        h.owner==rank && h.status==t::RemoteStatus::success && h.tokens==1 && h.position<config.positions &&
        h.node==config.domain(h.domain).node,"Worker execution identity differs");
    RequestView request;auto body=std::span(incoming).first(received.payload_bytes);
    require(decode_request(body,h.route_count,
        config.balanced_replicated?0:rank,
        config.balanced_replicated?1:config.owners.size(),request),
        "Worker request shape/ownership differs");
    auto routes=std::span(request.routes).first(request.count);auto output=std::span(rows).first(request.count*hidden_bytes);
    const auto slot=used%calls.size();
    auto& call=calls[slot];call.request=h;call.request_sha=hash(body);
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
    if(shared)shared->begin(h.domain,request.hidden,cancelled);
    try{
#endif
      call.metrics=owner.execute(h.domain,routes,request.hidden,output,cancelled);
      leases[slot]=owner.last_execution();
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
      if(shared)shared->complete(std::span(rows).subspan(8*hidden_bytes,hidden_bytes),cancelled);
    }catch(...){if(shared)shared->cancel();throw;}
    std::size_t size{};
    if(shared){
      auto shared_output=std::span(rows).subspan(8*hidden_bytes,hidden_bytes);
      size=encode_shared_result(routes,call.metrics,output,shared_output,outgoing);
    }else size=encode_result(routes,call.metrics,output,outgoing);
#else
    auto size=encode_result(routes,call.metrics,output,outgoing);
#endif
    require(size,"Worker result encoding failed");
    call.result_sha=hash(std::span(outgoing).first(size));auto response=h;response.kind=t::MessageKind::result;
    auto next_totals=totals;next_totals.add(call);
    send(socket,key,response,std::span(outgoing).first(size),deadline,cancelled);
    totals=next_totals;++used;++next;
  }
  owner.shutdown();Json records=Json::array();
  const auto retained=std::min(used,calls.size());
  for(std::size_t i=used-retained;i<used;++i){const auto slot=i%calls.size();
    auto item=record_json(calls[slot]);item["local"]=lease_json(leases[slot]);records.push_back(std::move(item));}
  Json report={{"kind",
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
      shared?"owner-dispatch-worker-shared-v1":
#endif
      "owner-dispatch-worker-v1"},{"deployment",hex(config.deployment)},
      {"connection",hex(config.connection)},{"owner",rank},{"gpu_uuid_hex",hex(owner.device_uuid())},
      {"authenticated_close",true},{"records",records}};
  if(config.bounded_records) {
    report["record_policy"]="bounded";report["total_records"]=used;
    report["retained_records"]=retained;report["dropped_records"]=used-retained;
  }
  report["counters"]=counters_json(std::span(&totals,1),rank);
  std::cout<<report.dump()<<'\n';
  require(std::cout.good(),"Worker evidence output failed");return 0;
}
} // namespace

int run_owner_worker(const std::filesystem::path& activation,const std::filesystem::path& bundle,
    const std::filesystem::path& deployment,const std::filesystem::path& keyfile,std::uint32_t rank){
  return run_owner_worker_impl(activation,bundle,deployment,keyfile,rank
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
      ,nullptr
#endif
      );
}
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
int run_owner_worker_shared(const std::filesystem::path& activation,const std::filesystem::path& bundle,
    const std::filesystem::path& deployment,const std::filesystem::path& keyfile,std::uint32_t rank,
    const std::filesystem::path& shared_package,const t::Digest& shared_receipt_sha256,
    const std::filesystem::path& shared_w13_bundle,const std::filesystem::path& shared_w2_bundle){
  const SharedWorkerInputs shared{shared_package,shared_w13_bundle,shared_w2_bundle,shared_receipt_sha256};
  return run_owner_worker_impl(activation,bundle,deployment,keyfile,rank,&shared);
}
#endif
} // namespace mirage::experiments::glm_moe_dsa::dual_node
