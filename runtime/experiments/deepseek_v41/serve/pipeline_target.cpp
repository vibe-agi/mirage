#include "pipeline_target.hpp"
#include "strict_json.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sys/stat.h>
#include <unistd.h>

namespace mirage::experiments::deepseek_v41::serve {
namespace fs=std::filesystem;
using Json=nlohmann::json;
namespace {
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
constexpr auto native_profile="deepseek-v41-flash-1017-mxfp4-sm121a-v1";
constexpr auto execution_profile="deepseek-v41-flash-1017-tp2pp2-v1";
constexpr auto native_layout="adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad";
constexpr auto native_config="d7637228d27528f6bd259781b5a27258068f50bf637c9c83aab784d81579669d";
constexpr std::uint64_t mib=1024*1024,floor_bytes=8*1024*mib,slot_bytes=18800640;
std::string digest(const Json& v) { return mirage::detail::sha256_hex(v.dump(-1,' ',true)); }
void fields(const Json& v,std::initializer_list<const char*> names) {
  require(v.is_object() && v.size()==names.size(),"pipeline field set differs");
  for (auto name:names) require(v.contains(name),"pipeline field missing");
}
std::uint64_t u64(const Json& v) {
  require(v.is_number_unsigned() || (v.is_number_integer() && v.get<std::int64_t>()>=0),"pipeline integer required");
  return v.get<std::uint64_t>();
}
std::uint64_t add(std::uint64_t a,std::uint64_t b) { require(a<=UINT64_MAX-b,"pipeline overflow"); return a+b; }
std::uint64_t mul(std::uint64_t a,std::uint64_t b) { require(!b || a<=UINT64_MAX/b,"pipeline overflow"); return a*b; }
bool sha(const Json& v) { return v.is_string() && std::regex_match(v.get<std::string>(),std::regex("[0-9a-f]{64}")); }
void same(const Json& a,const Json& b,const char* why) { require(digest(a)==digest(b),why); }
void pipeline_scheduling(const Json& value) {
  const auto quantum=u64(value.at("quantum")), duty=u64(value.at("duty_percent"));
  require((quantum==16384 && duty==75) || (quantum==32768 && duty==100),"pipeline fixed scheduling candidate differs");
  require(value.at("prefill_overlap").is_boolean(),"pipeline overlap differs");
  same(value,Json{{"joint_decode",0},{"speculation",false},{"lookahead",false},
    {"prefill_overlap",value.at("prefill_overlap")},{"prefill_mode","fixed"},{"quantum",quantum},
    {"duty_percent",duty},{"paired_gathered_quant",false}},"pipeline scheduling differs");
}
PipelineStageSpec spec_for(std::uint32_t r) { require(r<4,"pipeline global rank differs"); return {r/2,r%2,20*(r/2),20*(r/2+1)}; }
Json spec_json(PipelineStageSpec s) { return Json{{"stage",s.stage},{"tp_rank",s.tp_rank},{"layer_begin",s.layer_begin},{"layer_end",s.layer_end}}; }
fs::path relative(const fs::path& root,const std::string& name) {
  const fs::path p(name); require(!name.empty() && !p.is_absolute(),"pipeline relative path required");
  for (const auto& c:p) require(c!="." && c!=".." && !c.empty(),"pipeline unsafe path");
  return root/p;
}
}
struct PipelineAdmissionFiles final {
 public:
  const std::string& bytes(const fs::path& path) {
    auto& entry=observe(path);
    if (!entry.bytes) {
      std::string payload(static_cast<std::size_t>(entry.identity.st_size),'\0');
      std::size_t offset=0;
      while (offset<payload.size()) {
        const auto count=::pread(entry.fd,payload.data()+offset,
          std::min<std::size_t>(payload.size()-offset,64*1024),static_cast<off_t>(offset));
        if (count<0 && errno==EINTR) continue;
        require(count>0,"native document changed or failed during read");
        offset+=static_cast<std::size_t>(count);
      }
      verify_entry(entry);
      entry.bytes=std::move(payload);
    }
    return *entry.bytes;
  }
  std::uint64_t size(const fs::path& path) { return static_cast<std::uint64_t>(observe(path).identity.st_size); }
  std::shared_ptr<PipelineAdmissionFiles> parent;
  std::optional<Json> target_snapshot;
  std::optional<PipelineActivationProjection> activation_snapshot;
  std::optional<AdmittedPipelineRank> rank_snapshot;
  void verify() const { if (parent) parent->verify(); for (const auto& [path,entry]:entries_) { static_cast<void>(path); verify_entry(*entry); } }
 public:
  struct Entry final {
    fs::path path;
    int fd{-1};
    struct stat identity{};
    std::optional<std::string> bytes;
    ~Entry() { if (fd>=0) ::close(fd); }
  };
  static bool same_identity(const struct stat& a,const struct stat& b) {
#if defined(__APPLE__)
    const bool timestamps=a.st_mtimespec.tv_sec==b.st_mtimespec.tv_sec && a.st_mtimespec.tv_nsec==b.st_mtimespec.tv_nsec &&
      a.st_ctimespec.tv_sec==b.st_ctimespec.tv_sec && a.st_ctimespec.tv_nsec==b.st_ctimespec.tv_nsec;
#else
    const bool timestamps=a.st_mtim.tv_sec==b.st_mtim.tv_sec && a.st_mtim.tv_nsec==b.st_mtim.tv_nsec &&
      a.st_ctim.tv_sec==b.st_ctim.tv_sec && a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
#endif
    return S_ISREG(b.st_mode) && a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_size==b.st_size &&
      a.st_mode==b.st_mode && a.st_nlink==b.st_nlink && timestamps;
  }
  static void verify_entry(const Entry& entry) {
    struct stat descriptor{},pathname{};
    require(::fstat(entry.fd,&descriptor)==0 && ::lstat(entry.path.c_str(),&pathname)==0 &&
      same_identity(entry.identity,descriptor) && same_identity(entry.identity,pathname),
      "native consumed file identity changed during admission");
  }
  Entry& observe(const fs::path& path) {
    const auto key=fs::absolute(path);
    for (auto p=key;!p.empty() && p!=p.root_path();p=p.parent_path())
      require(!fs::is_symlink(fs::symlink_status(p)),"pipeline file path contains symlink");
    if (const auto found=entries_.find(key);found!=entries_.end()) { verify_entry(*found->second); return *found->second; }
    auto entry=std::make_unique<Entry>(); entry->path=key;
    entry->fd=::open(key.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    require(entry->fd>=0 && ::fstat(entry->fd,&entry->identity)==0 && S_ISREG(entry->identity.st_mode) && entry->identity.st_size>=0,
      "native consumed file must be ordinary and readable");
    verify_entry(*entry);
    auto* result=entry.get(); entries_.emplace(key,std::move(entry)); return *result;
  }
  std::map<fs::path,std::unique_ptr<Entry>> entries_;
};

namespace {
Json provider(PipelineStageSpec s,bool pipeline=true) {
  const auto r=s.tp_rank;
  Json v{{"execution_topology","spmd-tp2-ep2-v1"},{"tp_world_size",2},{"tp_rank",r},
    {"local_heads",32},{"csa2_head_chunk",16},{"csa2_launches_per_rank",2},{"local_index_heads",16},
    {"local_o_groups",4},{"vocab_shard",{r*64640,64640}},{"expert_owner_range",{r*192,192}},
    {"engram_row_store",r==0 ? "verified-random-access-artifact-v1" : "peer-contributes-zero-v1"},
    {"attention_profile","flash_1017_v1"},{"collectives",Json{{"embedding","bf16-all-reduce"},{"engram_rows","bf16-all-reduce"},
      {"index_score","bf16-all-reduce"},{"wo_b","fp32-all-reduce"},{"routed_experts","fp32-all-reduce"},{"lm_head","fp32-all-gather"}}}};
  if (pipeline) {
    v["execution_topology"]="spmd-tp2-ep2-pp2-v1"; v["execution_profile"]=execution_profile;
    v["pipeline"]={{"schema_version",1},{"stage",s.stage},{"stages",2},{"layer_begin",s.layer_begin},
      {"layer_end",s.layer_end},{"boundary_format","hc4x5120-bf16-pre4-fp32-v1"}};
  }
  return v;
}
std::string graph_digest(const Json& plan,PipelineStageSpec s,bool pipeline=true) {
  Json g{{"config_canonical_sha256",native_config},{"provider_contract",provider(s,pipeline)}};
  for (const auto* k:{"buffers","resident_operands","nodes","routed_domains"}) g[k]=plan.at(k);
  return digest(g);
}
void transport(const Json& deployment,std::uint64_t bytes) {
  fields(deployment,{"transport_links","transport_allocations"});
  fields(deployment.at("transport_links"),{"tp","pipeline"});
  bool rdma=false;
  for (const auto& l:deployment.at("transport_links")) {
    const bool r=l.at("transport")=="rdma"; rdma|=r;
    if (r) { fields(l,{"local_address","peer_address","port","transport","hca","gid_index"}); u64(l.at("gid_index")); }
    else { fields(l,{"local_address","peer_address","port","transport"}); require(l.at("transport")=="tcp","pipeline transport differs"); }
    for (auto k:{"local_address","peer_address"}) require(l.at(k).is_string() && !l.at(k).get<std::string>().empty() &&
      l.at(k).get<std::string>().size()<=256,"pipeline address differs");
    if (r) require(l.at("hca").is_string() && !l.at("hca").get<std::string>().empty() && l.at("hca").get<std::string>().size()<=256,"pipeline HCA differs");
    require(u64(l.at("port"))>0 && u64(l.at("port"))<=65535,"pipeline port differs");
  }
  const auto& a=deployment.at("transport_allocations"); fields(a,{"boundary_staging_bytes","registered_bytes"});
  const auto reg=u64(a.at("registered_bytes"));
  require(u64(a.at("boundary_staging_bytes"))==pipeline_boundary_staging_bytes &&
    bytes==add(pipeline_boundary_staging_bytes,reg) && (!rdma || reg>0),"pipeline transport ledger differs");
}
void pin_shape(const Json& pin) { fields(pin,{"bytes","sha256"}); u64(pin.at("bytes")); require(sha(pin.at("sha256")),"pipeline pin differs"); }
void subset_geometry(const Json& plan,const Json& receipt,PipelineStageSpec s,std::uint64_t resident) {
  fields(receipt,{"schema_version","kind","execution_profile","stage_spec","kernel_layout_sha256","historical_parent","extents","destination","payload_validation"});
  require(u64(receipt.at("schema_version"))==1 && receipt.at("kind")=="mirage.v41.pipeline-subset-receipt" &&
    receipt.at("execution_profile")==execution_profile && receipt.at("kernel_layout_sha256")==native_layout &&
    receipt.at("payload_validation")=="inherited-hash-copy-and-new-destination-pass","pipeline subset identity differs");
  same(receipt.at("stage_spec"),spec_json(s),"pipeline subset stage differs");
  const auto& h=receipt.at("historical_parent");
  fields(h,{"acceptance","documents","historical_document_pins","composition_sha256","source_lock_sha256","overlay_manifest_sha256","runtime_binding"});
  require(h.at("runtime_binding")=="historical-only-not-admitted","pipeline parent cannot confer current runtime approval");
  for (auto k:{"composition_sha256","source_lock_sha256","overlay_manifest_sha256"}) require(sha(h.at(k)),"pipeline parent identity differs");
  pin_shape(h.at("acceptance"));
  const auto& d=receipt.at("destination"); fields(d,{"documents","payloads"});
  for (const auto& pins:{d.at("documents"),d.at("payloads"),h.at("documents"),h.at("historical_document_pins")}) {
    require(pins.is_object(),"pipeline pins require object"); for (const auto& p:pins) pin_shape(p);
  }
  const auto resident_path=std::string("model/resident/resident.pack");
  const auto expert_path="model/experts/rank"+std::to_string(s.tp_rank)+"/experts.pack";
  const auto& payloads=d.at("payloads");
  require(u64(payloads.at(resident_path).at("bytes"))==resident &&
    u64(payloads.at(expert_path).at("bytes"))==3840*slot_bytes,"pipeline pack geometry differs");
  std::map<std::string,Json> views;
  for (const auto& v:plan.at("resident_operands")) require(views.emplace(v.at("view_id"),v).second,"pipeline duplicate view");
  std::set<std::string> seen; std::uint64_t experts=0; std::map<std::string,std::uint64_t> cursors;
  require(receipt.at("extents").is_array(),"pipeline extents require array");
  for (const auto& e:receipt.at("extents")) {
    const auto kind=e.at("kind").get<std::string>();
    if (kind=="resident") fields(e,{"kind","view_id","parent_path","parent_offset","destination_path","destination_offset","length","sha256"});
    else if (kind=="expert") fields(e,{"kind","layer_id","expert_id","parent_path","parent_offset","destination_path","destination_offset","length","sha256"});
    else { require(kind=="artifact","pipeline extent kind differs"); fields(e,{"kind","artifact_id","parent_path","parent_offset","destination_path","destination_offset","length","sha256"}); }
    const auto path=e.at("destination_path").get<std::string>(); static_cast<void>(relative(".",path));
    const auto offset=u64(e.at("destination_offset")), length=u64(e.at("length")), parent=u64(e.at("parent_offset"));
    require(sha(e.at("sha256")) && length>0 && e.at("parent_path")==path && payloads.contains(path) && offset==cursors[path],"pipeline extent coordinates differ");
    if (kind=="resident") {
      const auto id=e.at("view_id").get<std::string>();
      require(path==resident_path && views.contains(id) && seen.insert(id).second && length==u64(views.at(id).at("bytes")) && parent%4096==0,"pipeline resident extent differs");
      cursors[path]=mul(add(add(offset,length),4095)/4096,4096);
    } else if (kind=="expert") {
      require(path==expert_path && experts<3840 && u64(e.at("layer_id"))==s.layer_begin+experts/192 &&
        u64(e.at("expert_id"))==s.tp_rank*192+experts%192 && length==slot_bytes && parent%4096==0,"pipeline expert coordinate differs");
      ++experts; cursors[path]=add(offset,length);
    } else {
      require(s.stage==0 && s.tp_rank==0 && offset==0 && parent==0,"pipeline artifact ownership differs"); cursors[path]=length;
    }
  }
  require(seen.size()==views.size() && experts==3840 && cursors.size()==payloads.size(),"pipeline extent closure differs");
  for (const auto& [path,n]:cursors) require(n==u64(payloads.at(path).at("bytes")),"pipeline extent pack size differs");
}
}
void validate_pipeline_profile(const Json& p) {
  // Optional "expert_prewarm":"adaptive-full-v1" preloads every owned Block
  // when Rule H gives all 3840 cache slots; absent keeps on-demand (prewarm 0).
  const bool adaptive_prewarm=p.contains("expert_prewarm");
  require(!adaptive_prewarm || p.at("expert_prewarm")=="adaptive-full-v1","pipeline expert prewarm policy differs");
  auto closed=p; closed.erase("expert_prewarm");
  fields(closed,{"schema_version","kind","architecture_profile","execution_profile","attention_profile","stage_spec","global_rank",
    "composition_sha256","source_lock_sha256","overlay_manifest_sha256","kernel_layout_sha256","resident_states","positions",
    "active_compute_lanes","mem_total_bytes","additional_host_reserve_bytes","expert_block_count","slot_bytes","slot_count","stream_slots",
    "full_expert_residency","memory_budget","rule_h","memory_budget_sha256","activation","activation_sha256","deployment","scheduling","derivation_inputs","profile_sha256"});
  const auto global=u64(p.at("global_rank")); require(global<4,"pipeline rank differs"); const auto s=spec_for(global);
  same(p.at("stage_spec"),spec_json(s),"pipeline stage differs");
  require(u64(p.at("schema_version"))==1 && p.at("kind")=="deepseek-v41-native-pipeline-stage-profile" &&
    p.at("architecture_profile")==native_profile && p.at("execution_profile")==execution_profile && p.at("attention_profile")=="flash_1017_v1" &&
    p.at("kernel_layout_sha256")==native_layout && u64(p.at("resident_states"))==4 && u64(p.at("active_compute_lanes"))==1 &&
    u64(p.at("additional_host_reserve_bytes"))==floor_bytes && u64(p.at("expert_block_count"))==3840 &&
    u64(p.at("slot_bytes"))==slot_bytes && u64(p.at("stream_slots"))==192,"pipeline profile geometry differs");
  same(p.at("positions"),Json::array({1048576,1048576,1048576,1048576}),"pipeline bank capacities differ");
  const auto& facts=p.at("derivation_inputs"); fields(facts,{"plan","subset_receipt","resident_pack_bytes","transport_bytes"});
  const auto& plan=facts.at("plan"); const auto& receipt=facts.at("subset_receipt"); const auto resident=u64(facts.at("resident_pack_bytes"));
  const auto& identity=plan.at("identity");
  require(identity.at("target_sm")=="sm_121" && u64(identity.at("kernel_plugin_abi"))==1 && identity.at("compute_dtype")=="bf16" &&
    identity.at("accumulation_dtype")=="fp32" && identity.at("router_scoring_dtype")=="fp32" &&
    identity.at("checkpoint_storage_dtype")=="fp8-fp4-mixed","pipeline native arithmetic identity differs");
  subset_geometry(plan,receipt,s,resident); transport(p.at("deployment"),u64(facts.at("transport_bytes")));
  for (auto k:{"composition_sha256","source_lock_sha256","overlay_manifest_sha256"})
    same(p.at(k),receipt.at("historical_parent").at(k),"pipeline profile parent identity differs");
  require(u64(plan.at("schema_version"))==2 && u64(plan.at("limits").at("max_positions"))==1048576 &&
    u64(plan.at("limits").at("max_sessions"))==1 && plan.at("identity").at("graph_variant")==
      "deepseek-v41-flash-1017-text-decode-tp2-pp2-stage"+std::to_string(s.stage)+"-rank"+std::to_string(s.tp_rank) &&
    plan.at("identity").at("graph_sha256")==graph_digest(plan,s),"pipeline graph/lane differs");
  pipeline_scheduling(p.at("scheduling"));
  std::uint64_t payload=0,ba=1,workspace=0,wa=1,checkpoint=0,routed=0;
  for (const auto& b:plan.at("buffers")) {
    const auto bytes=u64(b.at("bytes")), alignment=u64(b.at("alignment"));
    require(alignment>0 && !(alignment&(alignment-1)),"pipeline buffer alignment differs"); ba=std::max(ba,alignment);
    const auto name=b.at("buffer_id").get<std::string>(); const bool state=b.at("storage")=="session-state";
    const bool scratch=name.ends_with(".index_topk") || name.ends_with(".candidates");
    if (state) require(scratch || name.ends_with(".window_kv") || name.ends_with("_tail") || name.ends_with(".compressed_kv") ||
      name.ends_with(".index_k") || name=="state.engram.token_cache","pipeline unknown history");
    payload=add(payload,mul(add(bytes,alignment-1),state && !scratch ? 4 : 1));
    if (state && (name.ends_with(".window_kv") || name.ends_with("_tail"))) checkpoint=add(checkpoint,bytes);
  }
  for (const auto& n:plan.at("nodes")) {
    workspace=std::max(workspace,u64(n.at("workspace_bytes"))); const auto a=u64(n.at("workspace_alignment"));
    require(a>0 && !(a&(a-1)),"pipeline workspace alignment differs"); wa=std::max(wa,a);
    if (n.at("node_kind")=="routed-expert") { ++routed; require(n.at("kernel_id")=="deepseek_v41.fp4_routed_expert.v1" &&
      u64(n.at("workspace_bytes"))==52480,"pipeline routed arithmetic differs"); }
  }
  require(routed==20 && plan.at("routed_domains").size()==20,"pipeline routed count differs");
  std::uint64_t layer=s.layer_begin;
  for (const auto& d:plan.at("routed_domains")) require(u64(d.at("layer_id"))==layer++ && u64(d.at("expert_id_start"))==0 &&
    u64(d.at("expert_count"))==384 && u64(d.at("top_k"))==6 && u64(d.at("owned_expert_start"))==s.tp_rank*192 &&
    u64(d.at("owned_expert_count"))==192 && d.at("expert_kernel_id")=="deepseek_v41.fp4_routed_expert.v1" &&
    u64(d.at("expert_kernel_plugin_abi"))==1 && d.at("quantization_id")=="fp4-e2m1-ue8m0-group32-v1","pipeline domain geometry differs");
  payload=add(add(payload,mul(2,add(workspace,wa-1))),16*mib);
  const auto alignment=add(mul(10,ba-1),mul(2,wa-1));
  const auto& budget=p.at("memory_budget");
  fields(budget,{"schema_version","kind","model_index_sha256","plan_sha256","tp_rank","slot_bytes","minimum_slots","maximum_slots","stream_slots","external_baseline_bytes","os_floor_bytes","terms"});
  require(u64(budget.at("schema_version"))==1 && budget.at("kind")=="mirage-memory-budget-rule-h-v1" &&
    u64(budget.at("tp_rank"))==s.tp_rank && u64(budget.at("slot_bytes"))==slot_bytes && u64(budget.at("minimum_slots"))==192 &&
    u64(budget.at("maximum_slots"))==4032 && u64(budget.at("stream_slots"))==192 && u64(budget.at("os_floor_bytes"))==floor_bytes &&
    u64(budget.at("external_baseline_bytes"))==(global==0 ? 3'000'000'000 : 2'000'000'000)+floor_bytes,"pipeline budget policy differs");
  const auto& docs=receipt.at("destination").at("documents");
  require(budget.at("model_index_sha256")==docs.at("model/model.index.json").at("sha256") &&
    budget.at("plan_sha256")==docs.at("model/plan.json").at("sha256"),"pipeline budget package joins differ");
  struct Term { const char* name; std::uint64_t bytes; const char* source; bool loader, steady=true; };
  const Term expected[]{
    {"resident_mapped_source",resident,"package",true,false},
    {"resident_device_image",mul(add(add(resident,2*mib),mib-1)/mib,mib),"package",true},
    {"runtime_state_bank",payload,"plan",true},{"runtime_state_bank_alignment",alignment,"plan",true},
    {"expert_page_table",mul(3840,24),"package",true},{"expert_store_scratch",64*mib,"declared",true},
    {"aux_slot_state",0,"plan",false},{"checkpoints",mul(20,checkpoint),"plan",false},{"swap_scratch",0,"plan",false},
    {"prefill_workspace",3'970'306'048,"declared",false},{"engram_row_cache",global==0 ? 1'071'378'432ULL : 0,"declared",true},
    {"expert_store_metadata",16*mib,"declared",true},{"cuda_context_collectives",2'000'000'000,"declared",false},
    {"runtime_warmup",1'700'000'000,"measured",false},
    {"pipeline_boundary_staging",pipeline_boundary_staging_bytes,"declared",false},
    {"pipeline_registered_transport",u64(p.at("deployment").at("transport_allocations").at("registered_bytes")),"declared",false}};
  const char* notes[]{
    "released right after device placement, before the Arena",
    "round_up(resident + 2 MiB alignment slack, 1 MiB)",
    "4 resident states: sum((bytes + alignment - 1) x persistent multiplicity; shared scratch x 1) + 2 x (max node workspace + max workspace alignment - 1) + 16 MiB native metadata reserve (launch arrays, bank and optional side-fork records); computed admission ceiling, exact native payload admission required",
    "physical arena alignment bound: 2 x (states + 1) x (max buffer alignment - 1) + 2 x (max workspace alignment - 1)",
    "",
    "owner ExpertStoreFactory host scratch (V3)",
    "resident state bank: no parked auxiliary prefixes",
    "8 main + 4 x 3 other resident states: checkpoints of (40 window rings + compressor tails)",
    "slot switch scratch: the largest single parked buffer prefix",
    "V8 WorkspaceModel: per_row_arrays 2017984512, phase_region 1952321536, attention_scratch 1952321536, ffn_y_and_scratch 1410605056",
    s.stage==1 ? "no Engram row service in pipeline stage 1" : global==0 ? "EngramRowService upper bound, both tables (V9), declared as ModelArtifactFactory.additional_allocation_bytes" : "no Engram row service on rank 1 (P1)",
    "Expert store tables and io_uring rings (V7)",
    "CUDA context, cuBLAS 32 MiB, NCCL/RDMA, pinned staging, heaps",
    "V3 window3 (v3f, NCCL_MAX_NCHANNELS=16): warm-up start to end 1,559 MB per rank (1,605 MB at 64 channels), rank 0 = rank 1; GPU +1,055 MiB at the first layer-major prefill (modules, local memory, cuBLAS) + ~0.43 GiB host; nothing grows after ready; declared max + ~6%","",""};
  const auto& terms=budget.at("terms"); require(terms.is_array() && terms.size()==std::size(expected),"native budget term count differs");
  std::uint64_t steady=192*slot_bytes,outside=0;
  for (std::size_t i=0;i<std::size(expected);++i) {
    const auto& t=terms.at(i); const auto& e=expected[i]; fields(t,{"name","bytes","source","loader_ledger","steady_state","note"});
    require(t.at("name")==e.name && u64(t.at("bytes"))==e.bytes && t.at("source")==e.source &&
      t.at("loader_ledger").is_boolean() && t.at("loader_ledger")==e.loader && t.at("steady_state").is_boolean() &&
      t.at("steady_state")==e.steady && t.at("note")==notes[i],"native budget term differs from package derivation");
    if (e.steady) { steady=add(steady,e.bytes); if (!e.loader) outside=add(outside,e.bytes); }
  }
  const auto mem=u64(p.at("mem_total_bytes")), external=u64(budget.at("external_baseline_bytes"));
  require(mem>add(add(floor_bytes,external),steady),"pipeline host cannot hold fixed terms");
  const auto available=mem-floor_bytes-external, slots=std::min(std::uint64_t{3840},(available-steady)/slot_bytes);
  require(slots>=192,"pipeline memory below declared floor");
  auto rule_terms=terms;
  rule_terms.push_back(Json{{"name","expert_streaming_ring"},{"bytes",192*slot_bytes},{"source","declared"},
    {"loader_ledger",true},{"steady_state",true},{"note","192 ring slots in the Expert Arena"}});
  same(p.at("rule_h"),Json{{"mem_total_bytes",mem},{"os_floor_bytes",floor_bytes},{"external_baseline_bytes",external},
    {"available_bytes",available},{"fixed_steady_state_bytes",steady},{"expert_slots",slots},{"stream_slots",192},
    {"expert_arena_bytes",mul(slots,slot_bytes)},{"slot_bytes",slot_bytes},{"headroom_bytes",available-steady-slots*slot_bytes},
    {"cuda_uma_ceiling_bytes",available-outside},{"terms",rule_terms}},"pipeline independent Rule H differs");
  require(u64(p.at("slot_count"))==slots && p.at("full_expert_residency").is_boolean() &&
    p.at("full_expert_residency")==Json(slots==3840),"pipeline residency claim differs");
  const auto& act=p.at("activation");
  for (auto k:{"model_package_dir","binding_receipt"}) require(act.at(k).is_string() && !act.at(k).get<std::string>().empty(),"pipeline activation path differs");
  same(act,Json{{"schema_version",1},{"runtime_abi","mirage-model-runtime-v1"},{"target",plan.at("identity")},
    {"model_package_dir",act.at("model_package_dir")},{"binding_receipt",act.at("binding_receipt")},
    {"model_index_sha256",budget.at("model_index_sha256")},{"limits",Json{{"sessions",1},{"positions",1048576},{"cuda_uma_ceiling_bytes",available-outside}}},
    {"expert_pools",Json::array({Json{{"pool_id","text-routed"},{"kernel_id","deepseek_v41.fp4_routed_expert.v1"},
      {"quantization_id","fp4-e2m1-ue8m0-group32-v1"},{"slots",slots},{"stream_slots",192},{"demand_slots",1},{"prewarm_blocks",adaptive_prewarm && slots==3840 ? 3840 : 0}}})},
    {"io",Json{{"mode","io-uring-direct"},{"queue_depth",slots+192},{"register_files",true},{"register_buffers","disabled"}}},
    {"integrity",Json{{"activation","verified-model-binding"},{"fault","retained-fd"}}}},"pipeline activation ledger differs");
  require(p.at("memory_budget_sha256")==digest(budget) && p.at("activation_sha256")==digest(act),"pipeline ledger digest differs");
  auto unsigned_profile=p; unsigned_profile.erase("profile_sha256");
  require(p.at("profile_sha256")==digest(unsigned_profile),"pipeline profile digest differs");
}
namespace {
Json topology() {
  auto rows=Json::array();
  for (std::uint32_t r=0;r<4;++r) rows.push_back(Json{{"global_rank",r},{"stage_spec",spec_json(spec_for(r))},
    {"tp_peer",r^1},{"pipeline_peer",r^2}});
  return rows;
}
void target_shape(const Json& t) {
  fields(t,{"schema_version","kind","architecture_profile","execution_profile","model_id","source_revision","served_model",
    "composition_sha256","source_lock_sha256","source_layout_sha256","overlay_manifest_sha256","kernel_layout_sha256",
    "ranks","topology","topology_sha256","performance_policy","performance_sha256","transport_policy","transport_sha256","target_sha256"});
  require(u64(t.at("schema_version"))==1 && t.at("kind")=="mirage.v41.pipeline-target" && t.at("architecture_profile")==native_profile &&
    t.at("execution_profile")==execution_profile && t.at("model_id")=="deepseek-ai/DeepSeek-V4.1-Flash-1017" &&
    t.at("source_revision")=="1bae0e1088993b9b82de08f59de5be5a34e42170" && t.at("kernel_layout_sha256")==native_layout &&
    t.at("served_model").is_string() && !t.at("served_model").get<std::string>().empty(),"pipeline target identity differs");
  for (auto k:{"composition_sha256","source_lock_sha256","source_layout_sha256","overlay_manifest_sha256"}) require(sha(t.at(k)),"pipeline target SHA differs");
  same(t.at("topology"),topology(),"pipeline target topology differs");
  require(t.at("ranks").is_array() && t.at("ranks").size()==4 && t.at("transport_policy").is_array() && t.at("transport_policy").size()==4,
    "pipeline target four rank closure differs");
  std::set<std::string> package_ids,activation_ids,profile_ids,subset_ids,binding_ids;
  for (std::uint32_t r=0;r<4;++r) {
    const auto& row=t.at("ranks").at(r);
    fields(row,{"global_rank","stage_spec","package","activation","profile","subset","binding","acceptance"});
    require(u64(row.at("global_rank"))==r,"pipeline ordered global rank differs"); same(row.at("stage_spec"),spec_json(spec_for(r)),"pipeline target stage differs");
    for (auto k:{"package","activation","profile","subset","binding","acceptance"}) pin_shape(row.at(k));
    require(package_ids.insert(row.at("package").at("sha256")).second && activation_ids.insert(row.at("activation").at("sha256")).second &&
      profile_ids.insert(row.at("profile").at("sha256")).second && subset_ids.insert(row.at("subset").at("sha256")).second &&
      binding_ids.insert(row.at("binding").at("sha256")).second,"pipeline rank artifact pins must be distinct");
    const auto& dep=t.at("transport_policy").at(r); const auto& a=dep.at("transport_allocations");
    transport(dep,add(u64(a.at("boundary_staging_bytes")),u64(a.at("registered_bytes"))));
  }
  for (unsigned r=0;r<4;++r) for (const auto* key:{"tp","pipeline"}) {
    const auto peer=r^(std::string_view(key)=="tp" ? 1 : 2);
    const auto& a=t.at("transport_policy").at(r).at("transport_links").at(key);
    const auto& b=t.at("transport_policy").at(peer).at("transport_links").at(key);
    require(a.at("local_address")==b.at("peer_address") && a.at("peer_address")==b.at("local_address") &&
      a.at("port")==b.at("port") && a.at("transport")==b.at("transport"),"pipeline reciprocal transport link differs");
  }
  pipeline_scheduling(t.at("performance_policy"));
  for (auto k:{"topology","performance","transport"}) {
    const auto object=std::string(k)=="topology" ? "topology" : std::string(k)+"_policy";
    require(t.at(std::string(k)+"_sha256")==digest(t.at(object)),"pipeline target policy digest differs");
  }
  auto unsigned_target=t; unsigned_target.erase("target_sha256");
  require(t.at("target_sha256")==digest(unsigned_target),"pipeline target digest differs");
}
Json pinned(PipelineAdmissionFiles& files,const fs::path& path,const Json& pin) {
  pin_shape(pin); const auto& bytes=files.bytes(path);
  require(bytes.size()==u64(pin.at("bytes")) && mirage::detail::sha256_hex(bytes)==pin.at("sha256").get<std::string>(),"pipeline document byte pin differs");
  return mirage::detail::parse_strict_json(bytes);
}
Json read(PipelineAdmissionFiles& files,const fs::path& path) { return mirage::detail::parse_strict_json(files.bytes(path)); }
Json derive_subset_plan(const Json& parent,PipelineStageSpec s) {
  require(parent.at("identity").at("graph_variant")=="deepseek-v41-flash-1017-text-decode-tp2-rank"+std::to_string(s.tp_rank) &&
    parent.at("identity").at("graph_sha256")==graph_digest(parent,s,false),"pipeline historical parent graph differs");
  Json plan=parent; plan["nodes"]=Json::array(); std::set<std::string> keep,refs,views;
  const std::regex layer_pattern("layer\\.([0-9]+)\\..+");
  for (const auto& node:parent.at("nodes")) {
    const auto id=node.at("node_id").get<std::string>(); std::smatch match; bool selected=false;
    if (std::regex_match(id,match,layer_pattern)) { const auto l=std::stoul(match[1]); selected=l>=s.layer_begin && l<s.layer_end; }
    else selected=s.stage==0 ? id=="embedding" || id=="engram.hash" : id=="final_norm" || id=="lm_head" || id=="greedy";
    if (selected) { keep.insert(id); plan["nodes"].push_back(node); }
  }
  require(plan["nodes"].size()==(s.stage==0 ? 124 : 123),"pipeline exact node inventory differs");
  for (auto& node:plan["nodes"]) {
    auto deps=Json::array();
    for (const auto& dep:node.at("dependencies")) {
      if (keep.contains(dep.get<std::string>())) deps.push_back(dep);
      else require(s.stage==1 && node.at("node_id")=="layer.20.attention" && dep=="layer.19.ffn_finish","pipeline unexpected cross-stage dependency");
    }
    node["dependencies"]=deps;
    for (auto k:{"inputs","outputs","mutable_state"}) for (const auto& id:node.at(k)) refs.insert(id.get<std::string>());
    for (const auto& id:node.at("resident_views")) views.insert(id.get<std::string>());
  }
  plan["buffers"]=Json::array(); plan["resident_operands"]=Json::array(); plan["routed_domains"]=Json::array();
  for (auto b:parent.at("buffers")) if (refs.contains(b.at("buffer_id").get<std::string>())) {
    if (b.at("buffer_id")=="activation.layer.19.output" || b.at("buffer_id")=="activation.layer.19.ffn_pre") {
      b["storage"]=s.stage==0 ? "output" : "input"; b["initialization"]=s.stage==0 ? "undefined" : "caller";
    }
    plan["buffers"].push_back(b);
  }
  for (const auto& v:parent.at("resident_operands")) if (views.contains(v.at("view_id").get<std::string>())) plan["resident_operands"].push_back(v);
  for (const auto& d:parent.at("routed_domains")) if (u64(d.at("layer_id"))>=s.layer_begin && u64(d.at("layer_id"))<s.layer_end) plan["routed_domains"].push_back(d);
  plan["outputs"]=s.stage==0 ? Json::array({Json{{"name","hidden"},{"buffer_id","activation.layer.19.output"}},Json{{"name","pre_mix"},{"buffer_id","activation.layer.19.ffn_pre"}}}) :
    Json::array({Json{{"name","final_hidden"},{"buffer_id","output.final_hidden"}},Json{{"name","logits"},{"buffer_id","output.logits"}},Json{{"name","greedy_token"},{"buffer_id","output.greedy_token"}}});
  std::map<std::string,std::uint64_t> produced,last;
  std::uint64_t ordinal=0;
  for (const auto& n:plan["nodes"]) {
    for (const auto& id:n.at("outputs")) require(produced.emplace(id.get<std::string>(),ordinal).second,"pipeline duplicate producer");
    for (auto k:{"inputs","mutable_state"}) for (const auto& id:n.at(k)) last[id.get<std::string>()]=ordinal;
    ++ordinal;
  }
  for (const auto& out:plan["outputs"]) last[out.at("buffer_id").get<std::string>()]=ordinal;
  for (auto& b:plan["buffers"]) {
    const auto id=b.at("buffer_id").get<std::string>(); const auto storage=b.at("storage");
    const auto start=storage=="input" || storage=="session-state" ? 0 : produced.at(id);
    b["live_from"]=start; b["live_through"]=std::max(start,last[id]);
  }
  plan["schema_version"]=2;
  plan["identity"]["graph_variant"]="deepseek-v41-flash-1017-text-decode-tp2-pp2-stage"+std::to_string(s.stage)+"-rank"+std::to_string(s.tp_rank);
  plan["identity"]["graph_sha256"]=graph_digest(plan,s);
  return plan;
}
// Reconstruct the exact package and receipt inventory from authenticated parent
// metadata. Old parent payloads and historical runtime bindings are never opened.
void authority(PipelineAdmissionFiles& files,const fs::path& stage,const Json& t,
               const Json& row,const Json& receipt,const Json& plan) {
  const auto s=spec_for(u64(row.at("global_rank"))); const auto evidence=stage/"parent-evidence";
  const auto& history=receipt.at("historical_parent");
  same(history.at("acceptance"),row.at("acceptance"),"pipeline accepted parent target pin differs");
  const auto accepted=pinned(files,evidence/"acceptance.json",row.at("acceptance"));
  require(u64(accepted.at("schema_version"))==1 && accepted.at("kind")=="mirage.v41.native.destination-acceptance" &&
    u64(accepted.at("rank"))==s.tp_rank,"pipeline historical acceptance differs");
  const auto& accepted_docs=accepted.at("documents");
  const std::set<std::string> historical_names{
    "activation.json","binding.json","config.json","kernel-layout.json","memory-budget.json","model.safetensors.index.json",
    "model/model.index.json","mounts.json","runtime-profile.json","package-identity.json","source-lock.json","source-verification.json",
    "literal-provenance.json","literal-inputs/rope-generation-receipt.json","literal-inputs/engram-hash-receipt.json","byte-audit.json",
    "stage-provenance.json","overlay-manifest.json","overlay-provenance.json","overlay-verification.json","model/plan.json","composition-lock.json","composition-receipt.json"};
  const std::set<std::string> runtime_only{"activation.json","binding.json","memory-budget.json","runtime-profile.json"};
  Json historical=Json::object(),expected_pins=Json::object(); std::map<std::string,Json> parent;
  for (const auto& name:historical_names) {
    const auto& pin=accepted_docs.at(name); pin_shape(pin); historical[name]=pin;
    if (!runtime_only.contains(name)) { expected_pins[name]=pin; parent[name]=pinned(files,relative(evidence,name),pin); }
  }
  same(history.at("historical_document_pins"),historical,"pipeline historical receipt pins differ");
  const auto root=parent.at("model/model.index.json");
  require(accepted.at("package").at("package_sha256")==accepted_docs.at("model/model.index.json").at("sha256") &&
    root.at("experts").is_array() && root.at("experts").size()==1,"pipeline accepted parent root differs");
  const auto load_child=[&](const Json& child) {
    const auto name="model/"+child.at("relative_path").get<std::string>(); const auto path=relative(evidence,name);
    const auto& bytes=files.bytes(path); require(mirage::detail::sha256_hex(bytes)==child.at("index_sha256").get<std::string>(),"pipeline parent child pin differs");
    const Json pin{{"bytes",bytes.size()},{"sha256",child.at("index_sha256")}};
    if (expected_pins.contains(name)) same(pin,expected_pins.at(name),"pipeline acceptance child join differs");
    expected_pins[name]=pin; parent[name]=mirage::detail::parse_strict_json(bytes); return name;
  };
  require(load_child(root.at("plan"))=="model/plan.json" && load_child(root.at("resident"))=="model/resident/index.json","pipeline parent child path differs");
  const auto expert_name=load_child(root.at("experts").at(0));
  require(expert_name=="model/experts/rank"+std::to_string(s.tp_rank)+"/index.json","pipeline parent expert owner differs");
  same(history.at("documents"),expected_pins,"pipeline parent authority closure differs");
  const auto& parent_plan=parent.at("model/plan.json");
  same(accepted.at("plan").at("plan"),parent_plan,"pipeline accepted parent plan differs");
  same(plan,derive_subset_plan(parent_plan,s),"pipeline stage differs from exact historical subset");
  auto lock=parent.at("composition-lock.json"); fields(lock,{"schema_version","kind","recipe","source","replacement","composition_sha256"});
  require(u64(lock.at("schema_version"))==2 && lock.at("kind")=="mirage.model-composition-lock" && lock.at("composition_sha256")==t.at("composition_sha256"),"pipeline composition lock differs");
  lock.erase("composition_sha256"); require(digest(lock)==t.at("composition_sha256").get<std::string>(),"pipeline composition self digest differs");
  const auto& source=lock.at("source"); same(source,parent.at("source-lock.json"),"pipeline source lock differs");
  require(digest(source)==t.at("source_lock_sha256").get<std::string>() && source.at("model_id")==t.at("model_id") && source.at("revision")==t.at("source_revision") &&
    source.at("config_sha256")==native_config && source.at("audit").at("source_layout_sha256")==t.at("source_layout_sha256"),"pipeline original source identity differs");
  const auto& recipe=lock.at("recipe"); const auto& replacement=lock.at("replacement");
  require(recipe.at("architecture_profile")==native_profile && recipe.at("served_model")==t.at("served_model") &&
    recipe.at("base")==Json{{"model_id",t.at("model_id")},{"revision",t.at("source_revision")}} &&
    !recipe.at("overlay").is_null() && replacement.is_object(),"pipeline selected patched composition required");
  const auto& manifest=parent.at("overlay-manifest.json"); const auto& patch=manifest.at("patch"); const auto& overlay=recipe.at("overlay");
  require(digest(manifest)==t.at("overlay_manifest_sha256").get<std::string>() && manifest.at("kind")=="deepseek-v41-native-overlay-content" &&
    patch.at("sha256")==overlay.at("sha256") && patch.at("sha256")==replacement.at("file").at("sha256") &&
    patch.at("bytes")==replacement.at("file").at("bytes") && patch.at("header_sha256")==replacement.at("header_sha256") &&
    patch.at("filename")==overlay.at("filename") && patch.at("repository")==overlay.at("model_id") &&
    patch.at("revision")==overlay.at("revision") && manifest.at("transform").at("id")==replacement.at("transform") &&
    u64(manifest.at("transform").at("world_size"))==2,"pipeline full selected overlay differs");
  for (auto k:{"composition_sha256","source_lock_sha256","overlay_manifest_sha256"})
    require(history.at(k)==t.at(k),"pipeline target parent selection differs");
  require(accepted.at("plan").at("composition_sha256")==t.at("composition_sha256") &&
    accepted.at("plan").at("source_lock_sha256")==t.at("source_lock_sha256"),"pipeline acceptance selected composition differs");
  const auto& verified=parent.at("overlay-verification.json"); const auto& parent_resident=parent.at("model/resident/index.json");
  require(verified.at("payload_verified")==Json(true) && verified.at("model_index_sha256")==accepted.at("package").at("package_sha256") &&
    verified.at("pack_sha256")==parent_resident.at("pack_sha256") && verified.at("manifest_sha256")==t.at("overlay_manifest_sha256") &&
    u64(verified.at("tp_rank"))==s.tp_rank,"pipeline historical patched payload evidence differs");
  auto identity=manifest.at("base_identity");
  require(identity.at("model_id")==t.at("model_id") && identity.at("revision")==t.at("source_revision") &&
    identity.at("source_layout_sha256")==t.at("source_layout_sha256") && identity.at("tokenizer_sha256")==source.at("tokenizer_sha256"),"pipeline overlay base differs");
  identity["model_id"]=overlay.at("model_id"); identity["revision"]=overlay.at("revision").get<std::string>()+"+native."+digest(manifest);
  identity["source_layout_sha256"]=digest(Json{{"base_layout",t.at("source_layout_sha256")},{"patch",patch},{"transform",manifest.at("transform")}});
  auto actual_identity=parent_plan.at("identity"); actual_identity.erase("graph_variant"); actual_identity.erase("graph_sha256");
  same(actual_identity,identity,"pipeline complete selected logical identity differs");
  std::map<std::string,Json> old_views;
  for (const auto& v:parent_resident.at("views")) require(old_views.emplace(v.at("view_id"),v).second,"pipeline duplicate parent view");
  std::set<std::string> patch_names; Json affected=Json::array();
  require(patch.at("tensors").size()==52 && replacement.at("tensors").size()==52,"pipeline full patch inventory missing");
  for (std::size_t i=0;i<52;++i) {
    const auto& tensor=patch.at("tensors").at(i); auto base=tensor; base.erase("sha256"); base.erase("rank_sha256");
    same(base,replacement.at("tensors").at(i),"pipeline patch tensor lock differs");
    const auto name=tensor.at("name").get<std::string>(); require(patch_names.insert(name).second && sha(tensor.at("sha256")) && tensor.at("rank_sha256").size()==2,"pipeline patch tensor differs"); affected.push_back(name);
    const auto& v=old_views.at("resident."+name+".rank"+std::to_string(s.tp_rank));
    require(v.at("sha256")==tensor.at("rank_sha256").at(s.tp_rank),"pipeline inherited patch half hash differs");
    same(v.at("sources"),Json::array({Json{{"name",name},{"shard",patch.at("filename")},{"offset",tensor.at("offset")},
      {"length",tensor.at("length")},{"sha256",tensor.at("sha256")}}}),"pipeline inherited patch source differs");
  }
  std::set<std::string> required_patch;
  for (unsigned l=10;l<36;++l) for (auto suffix:{"weight","scale"}) required_patch.insert("layers."+std::to_string(l)+".attn.wo_b."+suffix);
  require(patch_names==required_patch,"pipeline selected patch layers differ"); same(affected,manifest.at("transform").at("affected_tensors"),"pipeline selected transform differs");
  // Recreate exact newly packed metadata and ordered inherited extent list.
  auto expected_root=root, expected_resident=parent_resident, expected_expert=parent.at(expert_name);
  const auto& payloads=receipt.at("destination").at("payloads");
  const auto resident_path=std::string("model/resident/resident.pack");
  const auto expert_path="model/experts/rank"+std::to_string(s.tp_rank)+"/experts.pack";
  std::set<std::string> needed; for (const auto& v:plan.at("resident_operands")) needed.insert(v.at("view_id").get<std::string>());
  expected_resident["views"]=Json::array(); Json extents=Json::array(); std::uint64_t cursor=0,data=0;
  for (auto v:parent_resident.at("views")) if (needed.contains(v.at("view_id").get<std::string>())) {
    const auto length=u64(v.at("length")); require(u64(v.at("offset"))%4096==0 && add(u64(v.at("offset")),length)<=u64(parent_resident.at("pack_bytes")),"pipeline parent view out of pack");
    extents.push_back(Json{{"kind","resident"},{"view_id",v.at("view_id")},{"parent_path",resident_path},{"parent_offset",v.at("offset")},
      {"destination_path",resident_path},{"destination_offset",cursor},{"length",length},{"sha256",v.at("sha256")}});
    v["offset"]=cursor; expected_resident["views"].push_back(v); cursor=mul(add(add(cursor,length),4095)/4096,4096); data=add(data,length);
  }
  expected_resident["identity"]=plan.at("identity"); expected_resident["compiler_id"]="mirage.deepseek_v41.pipeline_subset.v1";
  expected_resident["pack_bytes"]=cursor; expected_resident["data_bytes"]=data; expected_resident["padding_bytes"]=cursor-data;
  expected_resident["plan_sha256"]=receipt.at("destination").at("documents").at("model/plan.json").at("sha256");
  expected_resident["pack_sha256"]=payloads.at(resident_path).at("sha256");
  std::map<std::pair<std::uint64_t,std::uint64_t>,Json> blocks;
  auto layout=parent.at("kernel-layout.json"); require(layout.at("layout_sha256")==native_layout,"pipeline registered layout pin differs");
  layout.erase("layout_sha256"); require(digest(layout)==native_layout,"pipeline registered layout differs");
  for (const auto& b:expected_expert.at("blocks")) if (u64(b.at("layer_id"))>=s.layer_begin && u64(b.at("layer_id"))<s.layer_end)
    require(blocks.emplace(std::pair{u64(b.at("layer_id")),u64(b.at("expert_id"))},b).second,"pipeline duplicate expert coordinate");
  require(blocks.size()==3840,"pipeline selected expert count differs"); expected_expert["blocks"]=Json::array(); cursor=0;
  for (unsigned l=s.layer_begin;l<s.layer_end;++l) for (unsigned e=s.tp_rank*192;e<(s.tp_rank+1)*192;++e) {
    auto b=blocks.at({l,e}); require(u64(b.at("stored_bytes"))==slot_bytes && u64(b.at("useful_bytes"))==slot_bytes &&
      u64(b.at("padding_bytes"))==0 && b.at("tensors").size()==6 && u64(b.at("pack_offset"))%4096==0 &&
      add(u64(b.at("pack_offset")),slot_bytes)<=u64(expected_expert.at("pack_bytes")),"pipeline native expert block differs");
    std::set<std::string> roles;
    for (const auto& v:layout.at("views")) {
      bool found=false;
      for (const auto& tensor:b.at("tensors")) if (tensor.at("role")==v.at("role")) {
        require(!found && roles.insert(tensor.at("role").get<std::string>()).second,"pipeline duplicate native expert view"); found=true;
        for (const auto& [k,value]:v.items()) same(tensor.at(k),value,"pipeline native expert view differs");
      }
      require(found,"pipeline missing native expert view");
    }
    extents.push_back(Json{{"kind","expert"},{"layer_id",l},{"expert_id",e},{"parent_path",expert_path},{"parent_offset",b.at("pack_offset")},
      {"destination_path",expert_path},{"destination_offset",cursor},{"length",slot_bytes},{"sha256",b.at("sha256")}});
    b["pack_offset"]=cursor; expected_expert["blocks"].push_back(b); cursor+=slot_bytes;
  }
  expected_expert["compiler_id"]="mirage.deepseek_v41.pipeline_subset.v1"; expected_expert["pack_bytes"]=cursor;
  expected_expert["data_bytes"]=cursor; expected_expert["padding_bytes"]=0; expected_expert["pack_sha256"]=payloads.at(expert_path).at("sha256");
  expected_root["identity"]=plan.at("identity"); expected_root["compiler_id"]="mirage.deepseek_v41.pipeline_subset.v1";
  if (expected_root.contains("artifacts") && !(s.stage==0 && s.tp_rank==0)) expected_root["artifacts"]=Json::array();
  if (expected_root.contains("artifacts")) for (const auto& a:expected_root.at("artifacts")) {
    const auto path="model/"+a.at("relative_path").get<std::string>();
    extents.push_back(Json{{"kind","artifact"},{"artifact_id",a.at("artifact_id")},{"parent_path",path},{"parent_offset",0},
      {"destination_path",path},{"destination_offset",0},{"length",a.at("bytes")},{"sha256",a.at("sha256")}});
    same(payloads.at(path),Json{{"bytes",a.at("bytes")},{"sha256",a.at("sha256")}},"pipeline artifact pin differs");
  }
  expected_root["totals"]["resident_pack_bytes"]=expected_resident.at("pack_bytes");
  expected_root["totals"]["expert_pack_bytes"]=cursor; expected_root["totals"]["expert_blocks"]=3840; expected_root["totals"]["expert_packages"]=1;
  expected_root["plan"]["index_sha256"]=expected_resident.at("plan_sha256");
  expected_root["resident"]["index_sha256"]=mirage::detail::sha256_hex(expected_resident.dump(2,' ',true)+"\n");
  expected_root["experts"][0]["index_sha256"]=mirage::detail::sha256_hex(expected_expert.dump(2,' ',true)+"\n");
  same(receipt.at("extents"),extents,"pipeline exact inherited extent inventory differs");
  std::map<std::string,Json> expected{{"model/model.index.json",expected_root},{"model/plan.json",plan},
    {"model/resident/index.json",expected_resident},{expert_name,expected_expert}};
  const auto& documents=receipt.at("destination").at("documents"); require(documents.size()==expected.size(),"pipeline destination metadata closure differs");
  for (const auto& [name,value]:expected) {
    const auto actual=pinned(files,relative(stage,name),documents.at(name)); same(actual,value,"pipeline destination differs from parent reconstruction");
    const auto encoded=value.dump(2,' ',true)+"\n";
    require(documents.at(name)==Json{{"bytes",encoded.size()},{"sha256",mirage::detail::sha256_hex(encoded)}},"pipeline canonical destination pin differs");
  }
  same(documents.at("model/model.index.json"),row.at("package"),"pipeline target package pin differs");
}
void binding(PipelineAdmissionFiles& files,const fs::path& stage,const fs::path& path,
             const Json& row,const Json& receipt,const Json& model) {
  const auto b=pinned(files,path,row.at("binding"));
  fields(b,{"schema_version","binding_kind","model_index_sha256","content_verified","files"});
  require(u64(b.at("schema_version"))==1 && b.at("binding_kind")=="mirage-model-local-binding" &&
    b.at("content_verified")==Json(true) && b.at("model_index_sha256")==row.at("package").at("sha256"),"pipeline verified local binding required");
  struct Contract { std::string role,path; Json pin; };
  const auto& d=receipt.at("destination"); const auto& documents=d.at("documents"); const auto& payloads=d.at("payloads");
  std::map<std::string,Contract> expected;
  expected.emplace("model-index",Contract{"model-index","model.index.json",documents.at("model/model.index.json")});
  expected.emplace("plan",Contract{"plan","plan.json",documents.at("model/plan.json")});
  expected.emplace("resident-index",Contract{"resident-index","resident/index.json",documents.at("model/resident/index.json")});
  expected.emplace("resident-pack",Contract{"resident-pack","resident/resident.pack",payloads.at("model/resident/resident.pack")});
  const auto expert=model.at("experts").at(0).at("relative_path").get<std::string>();
  const auto pack=(fs::path(expert).parent_path()/"experts.pack").generic_string();
  expected.emplace("expert-index-0",Contract{"expert-index",expert,documents.at("model/"+expert)});
  expected.emplace("expert-pack-0",Contract{"expert-pack",pack,payloads.at("model/"+pack)});
  if (model.contains("artifacts")) for (const auto& a:model.at("artifacts")) {
    const auto name=a.at("relative_path").get<std::string>();
    require(expected.emplace("artifact:"+a.at("artifact_id").get<std::string>(),Contract{a.at("role"),name,payloads.at("model/"+name)}).second,"pipeline duplicate artifact binding");
  }
  require(b.at("files").is_array() && b.at("files").size()==expected.size(),"pipeline binding file closure differs");
  std::set<std::string> seen;
  for (const auto& item:b.at("files")) {
    fields(item,{"file_id","role","relative_path","content_sha256","content_bytes","file"});
    const auto id=item.at("file_id").get<std::string>(); require(expected.contains(id) && seen.insert(id).second,"pipeline binding id differs");
    const auto& c=expected.at(id); require(item.at("relative_path")==c.path && item.at("role")==c.role &&
      item.at("content_sha256")==c.pin.at("sha256") && item.at("content_bytes")==c.pin.at("bytes"),"pipeline binding content contract differs");
    const auto fpath=relative(stage/"model",c.path); require(files.size(fpath)==u64(c.pin.at("bytes")),"pipeline bound file size differs");
    const auto& st=files.observe(fpath).identity;
#if defined(__APPLE__)
    const auto mt=st.st_mtimespec,ct=st.st_ctimespec;
#else
    const auto mt=st.st_mtim,ct=st.st_ctim;
#endif
    const Json actual{{"device",st.st_dev},{"inode",st.st_ino},{"size",st.st_size},
      {"mtime_ns",add(mul(mt.tv_sec,1'000'000'000),mt.tv_nsec)},
      {"ctime_ns",add(mul(ct.tv_sec,1'000'000'000),ct.tv_nsec)}};
    same(item.at("file"),actual,"pipeline bound file identity is stale");
  }
}
}
PipelineTarget read_pipeline_target(const fs::path& path) {
  auto files=std::make_shared<PipelineAdmissionFiles>();
  const auto t=read(*files,path); target_shape(t); files->target_snapshot=t; files->verify();
  return {t,t.at("target_sha256").get<std::string>(),std::move(files)};
}
AdmittedPipelineRank admit_pipeline_rank(const PipelineTarget& target,std::uint32_t global,const fs::path& activation_path) {
  const auto s=spec_for(global); target_shape(target.document);
  require(target.document.at("target_sha256")==target.sha256 && target.retained_files!=nullptr,"pipeline target must retain its authenticated file");
  target.retained_files->verify();
  require(target.retained_files->target_snapshot.has_value(),"pipeline target has no retained snapshot");
  same(target.document,*target.retained_files->target_snapshot,"pipeline in-memory target differs from retained file");
  const auto& t=target.document; const auto& row=t.at("ranks").at(global);
  auto files=std::make_shared<PipelineAdmissionFiles>(); files->parent=target.retained_files;
  const auto activation=pinned(*files,activation_path,row.at("activation"));
  const auto resolve=[&](const std::string& name) { const fs::path p(name); return fs::absolute(p.is_absolute() ? p : activation_path.parent_path()/p).lexically_normal(); };
  const auto model_dir=resolve(activation.at("model_package_dir"));
  require(model_dir.filename()=="model","pipeline model directory differs"); const auto stage=model_dir.parent_path();
  const auto binding_path=resolve(activation.at("binding_receipt"));
  require(binding_path!=stage && !binding_path.lexically_relative(stage).empty() &&
    *binding_path.lexically_relative(stage).begin()=="..","pipeline binding must be external to portable subset");
  const auto receipt=pinned(*files,stage/"subset-receipt.json",row.at("subset"));
  const auto profile=pinned(*files,activation_path.parent_path()/"runtime-profile.json",row.at("profile"));
  validate_pipeline_profile(profile); same(profile.at("stage_spec"),spec_json(s),"pipeline selected global rank differs");
  same(profile.at("activation"),activation,"pipeline actual activation/profile differs");
  same(profile.at("deployment"),t.at("transport_policy").at(global),"pipeline selected transport differs");
  same(profile.at("scheduling"),t.at("performance_policy"),"pipeline selected performance policy differs");
  same(profile.at("derivation_inputs").at("subset_receipt"),receipt,"pipeline profile/subset differs");
  const auto& docs=receipt.at("destination").at("documents");
  const auto plan=pinned(*files,stage/"model/plan.json",docs.at("model/plan.json"));
  same(profile.at("derivation_inputs").at("plan"),plan,"pipeline actual plan/profile differs");
  authority(*files,stage,t,row,receipt,plan);
  const auto model=pinned(*files,stage/"model/model.index.json",row.at("package"));
  binding(*files,stage,binding_path,row,receipt,model);
  files->verify();
  const auto attention=attention_profile_for_architecture(t.at("architecture_profile").get<std::string>());
  files->activation_snapshot=PipelineActivationProjection{fs::absolute(activation_path).lexically_normal(),
    t.at("model_id"),t.at("source_revision"),t.at("source_layout_sha256"),profile};
  AdmittedPipelineRank result{s,global,attention,u64(profile.at("slot_count")),192,profile.at("full_expert_residency"),target.sha256,
    row.at("package").at("sha256"),row.at("activation").at("sha256"),row.at("profile").at("sha256"),row.at("subset").at("sha256"),files};
  files->rank_snapshot=result;
  files->rank_snapshot->retained_files.reset(); // snapshot must not own itself
  return result;
}
void AdmittedPipelineRank::verify_unchanged() const {
  require(retained_files && retained_files->rank_snapshot && retained_files->activation_snapshot,
          "pipeline admission has no retained activation snapshot");
  retained_files->verify();
  const auto& r=*retained_files->rank_snapshot;
  require(spec_json(spec)==spec_json(r.spec) && global_rank==r.global_rank && attention_profile==r.attention_profile &&
    cache_slots==r.cache_slots && stream_slots==r.stream_slots && full_expert_residency==r.full_expert_residency &&
    target_sha256==r.target_sha256 && package_sha256==r.package_sha256 && activation_sha256==r.activation_sha256 &&
    profile_sha256==r.profile_sha256 && subset_sha256==r.subset_sha256,"pipeline admitted rank was modified");
}
const PipelineActivationProjection& AdmittedPipelineRank::activation() const {
  verify_unchanged(); return *retained_files->activation_snapshot;
}
std::uint64_t PipelineActivationProjection::budget_term(std::string_view name) const {
  for (const auto& term:profile.at("memory_budget").at("terms"))
    if (term.at("name")==name) return u64(term.at("bytes"));
  throw std::runtime_error("pipeline admitted budget term missing");
}
}
