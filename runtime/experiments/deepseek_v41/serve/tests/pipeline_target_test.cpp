#include "pipeline_target.hpp"
#include "pipeline_session.hpp"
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
    for (unsigned r=0;r<4;++r) validate_pipeline_profile(load(dir/("profile-"+std::to_string(r)+".json")));
    auto p=load(dir/"minimum.json"); validate_pipeline_profile(p); check(p.at("slot_count")==192,"minimum cache differs");
    p["mem_total_bytes"]=p.at("mem_total_bytes").get<std::uint64_t>()-1; resign(p); rejects([&]{validate_pipeline_profile(p);});
    p=load(dir/"full.json"); validate_pipeline_profile(p); check(p.at("slot_count")==3840 && p.at("full_expert_residency")==true,"full cache missing stream ring");
    const auto original=load(dir/"profile-0.json");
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
