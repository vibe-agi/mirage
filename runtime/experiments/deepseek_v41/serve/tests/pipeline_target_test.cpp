#include "pipeline_target.hpp"
#include "pipeline_session.hpp"
#include "model_package_plan.hpp"
#include <cstring>
#include "sha256.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
using namespace mirage::experiments::deepseek_v41::serve;
namespace fs=std::filesystem;
using J=nlohmann::json;
namespace {
void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void rejects(F&& f) {
  bool rejected=false; try { f(); } catch (const std::exception&) { rejected=true; }
  check(rejected,"inconsistent pipeline metadata admitted");
}
std::string hash(const J& v) { return mirage::detail::sha256_hex(v.dump(-1,' ',true)); }
void resign(J& v,const char* k="profile_sha256") { v.erase(k); v[k]=hash(v); }
J load(const fs::path& p) { J v; std::ifstream(p)>>v; return v; }
void write(const fs::path& p,const J& v) { std::ofstream(p)<<v.dump(); }
J write_pin(const fs::path& p,const J& v) {
  const auto bytes=v.dump(); std::ofstream(p)<<bytes;
  return J{{"bytes",bytes.size()},{"sha256",mirage::detail::sha256_hex(bytes)}};
}
// Project the actual Python-derived native stage plan, then instantiate only
// its unmodified public BufferSpecs on a host platform. No Resident/payload
// allocation or numerical/payload acceptance is conferred by this fixture.
namespace model=mirage::model_runtime_candidate;
struct PortPlatform final:model::ExecutionPlatform {
  model::MemoryRegion allocate(model::MemoryKind kind,std::size_t bytes,std::size_t alignment) override {
    void* p{};check(posix_memalign(&p,std::max(alignment,sizeof(void*)),bytes)==0,"port allocation failed");
    return {p,kind==model::MemoryKind::host_mapped?p:nullptr,bytes,alignment,reinterpret_cast<std::uintptr_t>(p)};
  }
  void release(model::MemoryRegion r) noexcept override {std::free(r.device);}
  model::StreamHandle create_stream() override {return 1;}
  void destroy_stream(model::StreamHandle) noexcept override {}
  model::EventHandle create_event() override {return 1;}
  void destroy_event(model::EventHandle) noexcept override {}
  void zero(void* p,std::size_t n,model::StreamHandle) override {std::memset(p,0,n);}
  void record(model::EventHandle,model::StreamHandle) override {}
  model::WaitResult wait(model::EventHandle,const std::atomic_bool&) override {return model::WaitResult::complete;}
  void quiesce(model::StreamHandle) noexcept override {}
};
void projected_ports(const J& profile) {
  const auto& native=profile.at("derivation_inputs").at("plan");
  J views=J::array();std::uint64_t size=0,data=0;
  for(auto v:native.at("resident_operands")) {
    const auto bytes=v.at("bytes").get<std::uint64_t>();v.erase("bytes");
    v.update(J{{"offset",size},{"length",bytes},{"alignment",256},{"sha256",std::string(64,'a')},
      {"sources",J::array()},{"source_set_sha256",std::string(64,'b')}});
    views.push_back(v);size=(size+bytes+255)/256*256;data+=bytes;
  }
  const J resident{{"schema_version",1},{"package_kind","mirage-resident-execution-package"},
    {"compiler_id","metadata-only-port-fixture"},{"identity",native.at("identity")},
    {"plan_sha256",std::string(64,'c')},{"build_contract_sha256",std::string(64,'d')},
    {"pack_relative_path","resident.pack"},{"pack_sha256",std::string(64,'e')},
    {"alignment",256},{"data_bytes",data},{"padding_bytes",size-data},{"pack_bytes",size},{"views",views}};
  const auto& domain=native.at("routed_domains").at(0);
  const std::array<model::ExpertPoolKey,1> pools{{{domain.at("expert_kernel_id"),domain.at("quantization_id")}}};
  const auto projected=model::project_model_plan(native,resident,pools,1,1048576);
  model::PlanSpec ports;ports.target_sm=projected.target_sm;ports.max_sessions=1;ports.max_positions=1048576;
  std::vector<std::size_t> inputs;std::map<std::size_t,std::size_t> ordinal;
  for(std::size_t i=0;i<projected.buffers.size();++i) {
    auto b=projected.buffers[i];
    if(b.storage!=model::BufferStorage::input && b.storage!=model::BufferStorage::output) continue;
    const auto index=ports.buffers.size();ordinal[i]=index;
    // The fake graph has one node; only liveness changes, never port geometry,
    // buffer-table ordering or the projected explicit output ordering.
    b.live_from=0;b.live_through=b.storage==model::BufferStorage::output?1:0;
    if(b.storage==model::BufferStorage::input) inputs.push_back(index);
    ports.buffers.push_back(std::move(b));
  }
  for(const auto output:projected.output_buffers) ports.output_buffers.push_back(ordinal.at(output));
  const auto& row=profile.at("stage_spec");
  const StageSpec spec{row.at("stage"),row.at("tp_rank"),row.at("layer_begin"),row.at("layer_end")};
  if(spec.stage==1) check(ports.buffers.at(inputs.at(0)).buffer_id=="activation.layer.19.ffn_pre" &&
    ports.buffers.at(inputs.at(1)).buffer_id=="activation.layer.19.output","native consumer input table order changed");
  ports.nodes.push_back({"ports",model::NodeKind::resident,"ports","pipeline.ports.fixture",{},inputs,ports.output_buffers,{}, {},0,16});
  mirage::KernelRegistry registry;const char* kernels[]={"pipeline.ports.fixture"};
  registry.register_resident_plugin({mirage::kernel_plugin_abi_v1,"pipeline.ports.fixture",kernels,1,
    [](const mirage::ResidentNodeDescriptorV1*,const char**){return true;},
    [](const void*,const mirage::ResidentNodeDescriptorV1* const*,std::size_t,const char**)->void*{return new int;},
    [](void* p){delete static_cast<int*>(p);},
    [](void*,const mirage::ResidentLaunchV1*)->std::int32_t{return 0;}});
  const auto run=[&](model::PlanSpec plan) {
    auto runtime=model::ModelRuntime::activate({std::move(plan),{}},registry,std::make_shared<PortPlatform>(),{});
    auto session=runtime->open_session();validate_pipeline_ports(spec,session);
  };
  run(ports);
  if(spec.stage==1) {
    const auto rejection=[&](model::PlanSpec plan,std::initializer_list<std::string_view> fields) {
      std::string message;
      try {run(std::move(plan));} catch(const std::exception& e) {message=e.what();}
      for(auto field:fields) check(message.find(field)!=std::string::npos,"port diagnostic omits observed/expected geometry");
    };
    auto wrong=ports;std::swap(wrong.buffers[inputs[0]],wrong.buffers[inputs[1]]);
    rejection(std::move(wrong),{"stage=1","input[0] pre_mix (activation.layer.19.ffn_pre)",
      "expected device=non-null dtype=fp32 rank=2 shape=[1,4] bytes=16",
      "observed device=non-null dtype=bf16 rank=3 shape=[1,4,5120] bytes=40960"});
    wrong=ports;wrong.buffers[inputs[1]].dtype=mirage::ScalarType::fp16;
    rejection(std::move(wrong),{"input[1] hidden (activation.layer.19.output)","expected device=non-null dtype=bf16","observed device=non-null dtype=fp16"});
    wrong=ports;auto& pre=wrong.buffers[inputs[0]];
    pre.rank=3;pre.shape={1,2,2,0};pre.element_strides={4,2,1,0};
    rejection(std::move(wrong),{"input[0] pre_mix","rank=2 shape=[1,4] bytes=16","rank=3 shape=[1,2,2] bytes=16"});
    wrong=ports;wrong.buffers[inputs[0]].bytes=32;
    rejection(std::move(wrong),{"input[0] pre_mix","bytes=16; observed","bytes=32"});
  }
}
J target_fixture(const J& profile) {
  J t{{"schema_version",1},{"kind","mirage.v41.pipeline-target"},
    {"architecture_profile","deepseek-v41-flash-1017-mxfp4-sm121a-v1"},{"execution_profile","deepseek-v41-flash-1017-tp2pp2-v1"},
    {"model_id","deepseek-ai/DeepSeek-V4.1-Flash-1017"},{"source_revision","1bae0e1088993b9b82de08f59de5be5a34e42170"},
    {"served_model","deepseek-v4.1-flash"},{"composition_sha256",std::string(64,'d')},{"source_lock_sha256",std::string(64,'e')},
    {"source_layout_sha256",std::string(64,'a')},{"overlay_manifest_sha256",std::string(64,'f')},
    {"kernel_layout_sha256","adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad"},
    {"ranks",J::array()},{"topology",J::array()},{"performance_policy",profile.at("scheduling")},{"transport_policy",J::array()}};
  for (unsigned r=0;r<4;++r) {
    const J spec{{"stage",r/2},{"tp_rank",r%2},{"layer_begin",20*(r/2)},{"layer_end",20*(r/2+1)}};
    J row{{"global_rank",r},{"stage_spec",spec}};
    unsigned kind=0; for (auto k:{"package","activation","profile","subset","binding","acceptance"}) {
      row[k]=J{{"bytes",10+r},{"sha256",hash(J{{"rank",r},{"artifact",kind++}})}};
    }
    t["ranks"].push_back(row); t["topology"].push_back(J{{"global_rank",r},{"stage_spec",spec},{"tp_peer",r^1},{"pipeline_peer",r^2}});
    auto deployment=profile.at("deployment");
    for (const auto* key:{"tp","pipeline"}) {
      auto& link=deployment["transport_links"][key];
      link["local_address"]="127.0.0."+std::to_string(r+1);
      link["peer_address"]="127.0.0."+std::to_string((r^(std::string_view(key)=="tp" ? 1 : 2))+1);
    }
    t["transport_policy"].push_back(deployment);
  }
  for (auto k:{"topology","performance","transport"}) t[std::string(k)+"_sha256"]=hash(t.at(std::string(k)=="topology" ? "topology" : std::string(k)+"_policy"));
  resign(t,"target_sha256"); return t;
}
}
int main(int argc,char** argv) {
  try {
    // Optional real-artifact gate for independently built/verified new subsets.
    if (argc==5 && std::string(argv[1])=="--admit") {
      auto admitted=admit_pipeline_rank(read_pipeline_target(argv[2]),std::stoul(argv[3]),argv[4]);
      admitted.verify_unchanged();
      const auto& projection=admitted.activation();
      check(projection.activation_manifest==fs::absolute(argv[4]).lexically_normal(),"activation path not retained");
      check(projection.profile.at("stage_spec").at("stage")==admitted.spec.stage,"profile not retained");
      const auto banks=pipeline_bank_config(admitted);
      check(banks.count==4 && banks.max_reserved_bytes==projection.budget_term("runtime_state_bank"),"admitted bank budget differs");
      check(banks.lane_state_buffers.size()==(admitted.spec.stage==0?3U:6U),"stage lane inventory differs");
      for(const auto& id:banks.lane_state_buffers) {
        const auto layer=std::stoul(id.substr(std::string("state.layer.").size()));
        check(layer>=admitted.spec.layer_begin && layer<admitted.spec.layer_end,"foreign lane state admitted");
      }
      auto changed=admitted; changed.spec.stage^=1;
      rejects([&]{static_cast<void>(changed.activation());});
      changed=admitted; changed.attention_profile=V41AttentionProfile::september_v1;
      rejects([&]{changed.verify_unchanged();});
      check(admitted.spec.tp_rank<2 && admitted.spec.layer_end-admitted.spec.layer_begin==20,"admitted stage differs");
      std::cout<<"admitted "<<admitted.global_rank<<" cache="<<admitted.cache_slots<<"\n"; return 0;
    }
    AdmittedPipelineRank forged;
    rejects([&]{static_cast<void>(forged.activation());});
    const auto dir=fs::canonical(fs::temp_directory_path())/("mirage-pipeline-target-"+std::to_string(::getpid())); fs::create_directory(dir);
    struct Cleanup { fs::path p; ~Cleanup(){fs::remove_all(p);} } cleanup{dir};
    const auto child=::fork(); check(child>=0,"fixture fork failed");
    if (child==0) {
      std::string import_path=MIRAGE_PIPELINE_TEST_ROOT "/src:" MIRAGE_PIPELINE_TEST_ROOT;
      if (const auto* inherited=std::getenv("PYTHONPATH"); inherited && *inherited) {
        import_path+=':'; import_path+=inherited;
      }
      if (::setenv("PYTHONPATH",import_path.c_str(),1)!=0) ::_exit(126);
      ::execl(MIRAGE_PIPELINE_TEST_PYTHON,MIRAGE_PIPELINE_TEST_PYTHON,MIRAGE_PIPELINE_TEST_ROOT "/tests/test_deepseek_v41_pipeline_profile.py","--write-cpp-profiles",dir.c_str(),nullptr);
      ::_exit(127);
    }
    int status=0; check(::waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==0,"metadata-only fixture generation failed");
    for (unsigned r=0;r<4;++r) {
      auto profile=load(dir/("profile-"+std::to_string(r)+".json"));
      validate_pipeline_profile(profile);projected_ports(profile);
    }
    auto p=load(dir/"minimum.json"); validate_pipeline_profile(p); check(p.at("slot_count")==192,"minimum cache differs");
    p["mem_total_bytes"]=p.at("mem_total_bytes").get<std::uint64_t>()-1; resign(p); rejects([&]{validate_pipeline_profile(p);});
    p=load(dir/"full.json"); validate_pipeline_profile(p); check(p.at("slot_count")==3840 && p.at("full_expert_residency")==true,"full cache missing stream ring");
    const auto prewarm=[](const J& v){return v.at("activation").at("expert_pools").at(0).at("prewarm_blocks").get<std::uint64_t>();};
    check(prewarm(p)==0,"on-demand profile preloads");
    p=load(dir/"adaptive-full.json"); validate_pipeline_profile(p); check(prewarm(p)==3840 && p.at("slot_count")==3840,"adaptive full residency not preloaded");
    auto forged_profile=p; forged_profile.erase("expert_prewarm"); resign(forged_profile); rejects([&]{validate_pipeline_profile(forged_profile);});
    forged_profile=p; forged_profile["expert_prewarm"]="always"; resign(forged_profile); rejects([&]{validate_pipeline_profile(forged_profile);});
    p=load(dir/"adaptive-partial.json"); validate_pipeline_profile(p); check(prewarm(p)==0 && p.at("slot_count")==3839,"adaptive partial cache preloads");
    forged_profile=p; forged_profile["activation"]["expert_pools"][0]["prewarm_blocks"]=3839; forged_profile["activation_sha256"]=hash(forged_profile.at("activation")); resign(forged_profile); rejects([&]{validate_pipeline_profile(forged_profile);});
    const auto original=load(dir/"profile-0.json");
    for(const auto& [quantum,duty]:{std::pair{16384,75},std::pair{32768,100}}) {
      auto candidate=original;candidate["scheduling"]["quantum"]=quantum;candidate["scheduling"]["duty_percent"]=duty;
      resign(candidate);validate_pipeline_profile(candidate);
      check(candidate.at("memory_budget")==original.at("memory_budget"),"prefill candidate changed memory budget");
      auto target_candidate=target_fixture(candidate);write(dir/"policy-target.json",target_candidate);
      const auto selected=read_pipeline_target(dir/"policy-target.json");
      check(selected.document.at("performance_policy")==candidate.at("scheduling"),"target did not retain selected prefill policy");
    }
    for(const auto& [quantum,duty]:{std::pair{32768,75},std::pair{16384,100},std::pair{65536,100},std::pair{32768,0}}) {
      auto candidate=original;candidate["scheduling"]["quantum"]=quantum;candidate["scheduling"]["duty_percent"]=duty;
      resign(candidate);rejects([&]{validate_pipeline_profile(candidate);});
      write(dir/"policy-target.json",target_fixture(candidate));
      rejects([&]{static_cast<void>(read_pipeline_target(dir/"policy-target.json"));});
    }
    auto adaptive=original;adaptive["scheduling"]["prefill_mode"]="adaptive";resign(adaptive);
    rejects([&]{validate_pipeline_profile(adaptive);});
    write(dir/"policy-target.json",target_fixture(adaptive));
    rejects([&]{static_cast<void>(read_pipeline_target(dir/"policy-target.json"));});
    const auto incomplete=dir/"incomplete-subset"; fs::create_directories(incomplete/"model");
    const auto runtime=dir/"runtime"; fs::create_directory(runtime);
    const char* reasons[]={"pipeline stage differs","pipeline stage differs","pipeline pack geometry differs",
      "pipeline bank capacities differ","pipeline transport ledger differs","pipeline expert coordinate differs",
      "pipeline profile parent identity differs","pipeline profile parent identity differs",
      "native budget term differs from package derivation","pipeline transport ledger differs","pipeline native arithmetic identity differs","pipeline extent coordinates differ"};
    for (unsigned fault=0;fault<12;++fault) {
      p=original;
      if (fault==0) p["stage_spec"]["stage"]=1;
      if (fault==1) p["stage_spec"]["tp_rank"]=1;
      if (fault==2) p["derivation_inputs"]["resident_pack_bytes"]=1;
      if (fault==3) p["positions"][0]=1048575;
      if (fault==4) p["derivation_inputs"]["transport_bytes"]=1;
      if (fault==5) p["derivation_inputs"]["subset_receipt"]["extents"].back()["expert_id"]=1;
      if (fault==6) p["composition_sha256"]=std::string(64,'0');
      if (fault==7) p["overlay_manifest_sha256"]=std::string(64,'0');
      if (fault==8) p["memory_budget"]["terms"][2]["bytes"]=1;
      if (fault==9) p["deployment"]["transport_allocations"]["boundary_staging_bytes"]=1342701568;
      if (fault==10) {
        p["derivation_inputs"]["plan"]["identity"]["compute_dtype"]="fp32";
        p["activation"]["target"]["compute_dtype"]="fp32";
        p["activation_sha256"]=hash(p.at("activation"));
      }
      if (fault==11) {
        auto& extents=p["derivation_inputs"]["subset_receipt"]["extents"];
        for (auto i=extents.begin();i!=extents.end();++i) if (i->value("view_id",std::string())=="resident.layers.10.attn.wo_b.weight.rank0") {
          extents.erase(i); break;
        }
      }
      p["memory_budget_sha256"]=hash(p.at("memory_budget")); resign(p);
      rejects([&]{validate_pipeline_profile(p);});
      // The actual admission API must reject at the independent profile check,
      // before looking for any native authority/payload in this incomplete fixture.
      // No acceptance or content_verified=true binding is ever manufactured.
      auto t=target_fixture(original);
      p["activation"]["model_package_dir"]=(incomplete/"model").string();
      p["activation"]["binding_receipt"]=(dir/"external-binding.json").string();
      p["activation_sha256"]=hash(p.at("activation")); resign(p);
      t["ranks"][0]["activation"]=write_pin(runtime/"activation.json",p.at("activation"));
      t["ranks"][0]["profile"]=write_pin(runtime/"runtime-profile.json",p);
      t["ranks"][0]["subset"]=write_pin(incomplete/"subset-receipt.json",p.at("derivation_inputs").at("subset_receipt"));
      resign(t,"target_sha256"); write(dir/"mutation-target.json",t);
      bool correct_rejection=false;
      try { static_cast<void>(admit_pipeline_rank(read_pipeline_target(dir/"mutation-target.json"),0,runtime/"activation.json")); }
      catch (const std::exception& e) { correct_rejection=std::string(e.what()).find(reasons[fault])!=std::string::npos; }
      check(correct_rejection,"admission did not reject mutation before missing authority");
    }
    const auto path=dir/"target.json"; const auto good=target_fixture(original); write(path,good);
    auto target=read_pipeline_target(path); check(!target.sha256.empty(),"four-row target rejected");
    for (unsigned fault=0;fault<9;++fault) {
      auto t=good;
      if (fault==0) t["kind"]="mirage.v41.target";
      if (fault==1) t["ranks"][2]["stage_spec"]["tp_rank"]=1;
      if (fault==2) t["ranks"][2]["global_rank"]=0;
      if (fault==3) t["ranks"].erase(3);
      if (fault==4) t["topology"][0]["pipeline_peer"]=3;
      if (fault==5) t["execution_profile"]="tp4";
      if (fault==6) { t["transport_policy"][0]["transport_links"]["pipeline"]["peer_address"]="127.0.0.4"; t["transport_sha256"]=hash(t.at("transport_policy")); }
      if (fault==7) { t["performance_policy"]["joint_decode"]=2; t["performance_sha256"]=hash(t.at("performance_policy")); }
      if (fault==8) t["ranks"][2]["package"]=t["ranks"][0]["package"];
      resign(t,"target_sha256"); write(path,t); rejects([&]{static_cast<void>(read_pipeline_target(path));});
    }
    rejects([&]{static_cast<void>(admit_pipeline_rank(target,4,dir/"activation.json"));});
    auto altered=target; altered.document["served_model"]="altered"; resign(altered.document,"target_sha256"); altered.sha256=altered.document.at("target_sha256");
    rejects([&]{static_cast<void>(admit_pipeline_rank(altered,0,dir/"activation.json"));});
    // Replacing an already admitted target pathname must fail before activation.
    fs::remove(path); write(path,good);
    rejects([&]{static_cast<void>(admit_pipeline_rank(target,0,dir/"activation.json"));});
    check(attention_profile_for_architecture("deepseek-v41-flash-1017-mxfp4-sm121a-v1")==V41AttentionProfile::flash_1017_v1,"native arithmetic differs");
    check(attention_profile_for_architecture("deepseek-v41-flash-nvfp4-sm121a-v1")==V41AttentionProfile::september_v1,"pair arithmetic differs");
    for (const auto* a:{"","deepseek-v41-flash-1017-tp2pp2-v1","alias"}) rejects([&]{static_cast<void>(attention_profile_for_architecture(a));});
    std::cout<<"pipeline profile, target, memory boundary and mutation cases passed\n";
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
