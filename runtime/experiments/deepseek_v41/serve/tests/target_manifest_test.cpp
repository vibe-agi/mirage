#include "target_manifest.hpp"
#include "sha256.hpp"
#include "../../../../modules/expert_transport/transport.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <atomic>
#include <chrono>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>

using J = nlohmann::json;
namespace fs = std::filesystem;
using mirage::experiments::deepseek_v41::serve::read_target_manifest;
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void full_replica_without_receipts(const fs::path& dir) {
  using namespace mirage::experiments::deepseek_v41::serve;
  const auto stage=dir/"unverified-full-replica";
  fs::create_directories(stage/"model");
  J plan{{"routed_domains",J::array()}};
  for (int layer=0;layer<40;++layer)
    plan["routed_domains"].push_back(J{{"expert_count",384},{"owned_expert_count",384},{"owned_expert_start",0}});
  { std::ofstream out(stage/"model/plan.json"); out << plan.dump(); }
  const auto target=read_target_manifest(MIRAGE_NATIVE_TARGET_FIXTURE_PATH);
  bool reached=false, refused=false;
  try { admit_rank_execution(stage/"activation.json",target,0,"mxfp4",[&](auto){reached=true;}); }
  catch (const std::exception&) { refused=true; }
  check(refused && !reached,"receipt-free full replica reached plugin creation");
  std::cout << "receipt-free full replica rejection PASS\n";
}
// Host-only startup joins. Payload/binding execution stays in model activation;
// these files exercise the production composition metadata admission seam.
void composition_package_cases(const fs::path& dir, const J& schema2, bool native = false,
    std::uint64_t resident_bytes = 6473715712ULL, std::uint64_t actual_pack_bytes = 6473715712ULL,
    const char* review_mutation = nullptr, std::uint64_t resident_index_bytes = 0) {
  const auto index_bytes=resident_index_bytes ? resident_index_bytes : resident_bytes;
  using mirage::detail::sha256_hex;
  using mirage::experiments::deepseek_v41::serve::validate_composition_package;
  const auto hash = [](const J& v) { return sha256_hex(v.dump(-1,' ',true)); };
  const auto write = [](const fs::path& p,const J& v) { fs::create_directories(p.parent_path()); std::ofstream out(p); out << v.dump(2); };
  const auto bytes_hash = [](const fs::path& p) { std::ifstream in(p,std::ios::binary); return sha256_hex(std::string((std::istreambuf_iterator<char>(in)),{})); };
  const auto profiles = fs::path(MIRAGE_LAYOUT_PROBE_PATH).parent_path()/"../../../../src/mirage/adapters/profiles";
  std::ifstream probe_input(MIRAGE_LAYOUT_PROBE_PATH);
  const std::string probe((std::istreambuf_iterator<char>(probe_input)),{});
  const auto begin=probe.find("R\"JSON("); const auto end=probe.find(")JSON\"",begin);
  auto kernel_layout=J::parse(probe.substr(begin+7,end-begin-7));
  if (native) { std::ifstream in(profiles/"deepseek_v41_mxfp4_layout.json"); in >> kernel_layout; }
  struct NameCase { bool patched; std::string model_id; std::string filename; bool valid; };
  const std::vector<NameCase> name_cases{
    {false,"compatible/patch","patch.safetensors",true},
    {true,"compatible/patch","patch.safetensors",true},
    {true,"compatible-org/patch_v1.2","patch-v1_2.safetensors",true},
    {true,std::string(256,'a'),"patch.safetensors",true},
    {true,"compatible/patch",std::string(256,'a'),true},
    {true,"compatible/patch","../patch.safetensors",false},
    {true,"compatible/patch","dir/patch.safetensors",false},
    {true,"compatible/patch","/patch.safetensors",false},
    {true,"compatible/patch","",false},
    {true,"compatible/patch",".",false},
    {true,"compatible/patch","..",false},
    {true,"compatible/patch","_patch.safetensors",false},
    {true,"compatible/patch","patch file.safetensors",false},
    {true,"compatible/patch","patch\\file.safetensors",false},
    {true,"compatible/patch",std::string(257,'a'),false},
    {true,"../patch","patch.safetensors",false},
    {true,"compatible/../patch","patch.safetensors",false},
    {true,"compatible/./patch","patch.safetensors",false},
    {true,"compatible//patch","patch.safetensors",false},
    {true,"compatible/","patch.safetensors",false},
    {true,"/compatible/patch","patch.safetensors",false},
    {true,"","patch.safetensors",false},
    {true,"_compatible/patch","patch.safetensors",false},
    {true,"compatible/patch name","patch.safetensors",false},
    {true,std::string(257,'a'),"patch.safetensors",false},
  };
  std::size_t executed=0;
  for (const auto& name_case : name_cases) {
    if (native && (&name_case-name_cases.data())>=2) continue;
    if (native && name_case.patched && (resident_bytes!=6473715712ULL || actual_pack_bytes!=6473715712ULL || index_bytes!=6473715712ULL || review_mutation)) continue;
    ++executed;
    const bool patched = name_case.patched;
    const auto& overlay_model = name_case.model_id;
    const auto& overlay_filename = name_case.filename;
    const auto stage = dir/(native ? (patched ? "native-patched" : "native-base") : (patched ? "patched" : "base")); fs::create_directories(stage/"model");
    J source_files=J::array(); J source;
    for (const auto* name : {"config.json","hf_quant_config.json","model.safetensors.index.json"}) {
      if (native && std::string(name)=="hf_quant_config.json") continue;
      J doc=J::object();
      if (std::string(name)!="model.safetensors.index.json") {
        std::ifstream in(profiles/(std::string(name)=="config.json" ? (native ? "deepseek_v41_flash_1017_native_config.json" : "deepseek_v41_nvfp4_config.json") : "deepseek_v41_nvfp4_quant.json")); in >> doc;
      }
      write(stage/name,doc);
      if (native && std::string(name)=="model.safetensors.index.json") {
        // The same index content has distinct raw and canonical hashes. Match
        // Python's sorted, compact JSON canonicalization without rewriting it.
        std::ofstream out(stage/name);
        out << "{\n  \"weight_map\": {\"fixture.weight\": \"fixture.safetensors\"},\n"
               "  \"metadata\": {\"total_size\": 1}\n}\n";
      }
      source_files.push_back(J{{"path",name},{"bytes",fs::file_size(stage/name)},{"sha256",bytes_hash(stage/name)}});
      if (std::string(name)=="config.json") source["config_sha256"]=hash(doc);
      if (std::string(name)=="hf_quant_config.json") source["quantization_metadata_sha256"]=hash(doc);
    }
    source_files.insert(source_files.begin()+1,J{{"path","fixture.safetensors"},{"bytes",1},{"sha256",std::string(64,'a')}});
    source["model_id"]="compatible/base"; source["revision"]=std::string(40,'1'); source["files"]=source_files;
    if (native) { source["model_id"]=schema2["model_id"]; source["revision"]=schema2["source_revision"]; }
    source["tokenizer_sha256"]="c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";
    source["audit"]=J{{"model_id",source["model_id"]},{"revision",source["revision"]},{"original_index_sha256",std::string(64,'a')},
      {"normalized_index_sha256",std::string(64,'a')},{"source_layout_sha256",std::string(64,'b')},{"declared_bytes",1},{"observed_bytes",1},
      {"inspection_inventory_sha256",std::string(64,'a')},{"shard_headers_sha256",J{{"fixture.safetensors",std::string(64,'a')}}}};
    if (native) {
      J index; { std::ifstream in(stage/"model.safetensors.index.json"); in >> index; }
      source["audit"]["original_index_sha256"]=bytes_hash(stage/"model.safetensors.index.json");
      source["audit"]["normalized_index_sha256"]=hash(index);
      check(source["audit"]["normalized_index_sha256"]=="ebd40f690beef46269d531c7355f1c71f3a65fb4d37121c392d004e701a93971",
        "C++ index canonical hash differs from Python sorted compact JSON");
      check(source["audit"]["original_index_sha256"]!=source["audit"]["normalized_index_sha256"],"index fixture lost raw/canonical distinction");
      if (review_mutation) {
        const std::string mode=review_mutation;
        if (mode=="--index-raw") source["audit"]["original_index_sha256"]=std::string(64,'9');
        if (mode=="--index-normalized") source["audit"]["normalized_index_sha256"]=std::string(64,'9');
        if (mode=="--index-correction") source["audit"]["observed_bytes"]=2;
        if (mode=="--index-total") { source["audit"]["declared_bytes"]=2; source["audit"]["observed_bytes"]=2; }
        if (mode=="--index-zero") { source["audit"]["declared_bytes"]=0; source["audit"]["observed_bytes"]=0; }
      }
    }
    J recipe{{"schema_version",1},{"kind","mirage.model-composition"},{"architecture_profile","deepseek-v41-flash-nvfp4-sm121a-v1"},
      {"served_model","custom/model"},{"base",J{{"model_id",source["model_id"]},{"revision",source["revision"]}}},{"overlay",nullptr}};
    if (native) recipe["architecture_profile"]=schema2["architecture_profile"];
    J replacement=nullptr, manifest, identity{{"model_id",source["model_id"]},{"revision",source["revision"]},
      {"source_layout_sha256",std::string(64,'b')},{"tokenizer_sha256",source["tokenizer_sha256"]}};
    if (native) identity.update(J{{"target_sm","sm_121"},{"kernel_plugin_abi",1},{"checkpoint_storage_dtype","mixed-native"},
      {"compute_dtype","bf16"},{"accumulation_dtype","fp32"},{"router_scoring_dtype","fp32"}});
    J receipt_replacement=nullptr;
    if (patched) {
      recipe["overlay"]=J{{"kind","tensor-replace"},{"model_id",overlay_model},{"revision",std::string(40,'2')},{"filename",overlay_filename},{"sha256",std::string(64,'d')}};
      J scale{{"name","layers.10.attn.wo_b.scale"},{"dtype","F8_E8M0"},{"shape",{160,256}},{"offset",128},{"length",40960}};
      J tensor{{"name","layers.10.attn.wo_b.weight"},{"dtype","F8_E4M3"},{"shape",{5120,8192}},{"offset",41088},{"length",41943040}};
      // Lexically first tensor need not be physically first in safetensors.
      if (native) { scale["offset"]=41943168; tensor["offset"]=128; }
      replacement=J{{"file",J{{"path",overlay_filename},{"bytes",41984128},{"sha256",std::string(64,'d')}}},{"header_sha256",std::string(64,'a')},
        {"tensors",J::array({scale,tensor})},{"transform","tp2-rowwise-column-halves-v1"}};
      auto observed=tensor; observed["sha256"]=std::string(64,'e'); observed["rank_sha256"]={std::string(64,'f'),std::string(64,'a')};
      auto observed_scale=scale; observed_scale["sha256"]=std::string(64,'e'); observed_scale["rank_sha256"]={std::string(64,'f'),std::string(64,'a')};
      J patch{{"repository",overlay_model},{"revision",std::string(40,'2')},{"filename",overlay_filename},{"bytes",41984128},
        {"sha256",std::string(64,'d')},{"header_sha256",std::string(64,'a')},{"tensors",J::array({observed_scale,observed})}};
      manifest=J{{"base_identity",identity},{"patch",patch},{"transform",J{{"id","tp2-rowwise-column-halves-v1"},{"world_size",2},{"affected_tensors",J::array({scale["name"],tensor["name"]})}}}};
      if (native) {
        manifest["schema_version"]=1; manifest["kind"]="deepseek-v41-native-overlay-content";
        manifest["ranks"]=J::array();
        for (int rank=0;rank<2;++rank) manifest["ranks"].push_back(J{{"tp_rank",rank},{"resident_pack_sha256",std::string(64,'a')},
          {"content",J{{"synthetic-base-evidence.json",J{{"bytes",1},{"sha256",std::string(64,'b')}}}}}});
        manifest["patch"]["prefix_bytes"]=128;
      }
      identity["model_id"]=overlay_model; identity["revision"]=std::string(40,'2')+"+native."+hash(manifest);
      identity["source_layout_sha256"]=hash(J{{"base_layout",std::string(64,'b')},{"patch",manifest["patch"]},{"transform",manifest["transform"]}});
      write(stage/"overlay-manifest.json",manifest);
      write(stage/"overlay-provenance.json",J{{"tp_rank",0},{"manifest_sha256",hash(manifest)}});
      const J view_source{{"name",tensor["name"]},{"shard",overlay_filename},{"offset",tensor["offset"]},{"length",tensor["length"]},{"sha256",observed["sha256"]}};
      const J view{{"view_id","resident.layers.10.attn.wo_b.weight.rank0"},{"sha256",std::string(64,'f')},{"sources",J::array({view_source})}};
      auto scale_source=view_source; scale_source["name"]=scale["name"]; scale_source["offset"]=scale["offset"]; scale_source["length"]=scale["length"];
      auto scale_view=view; scale_view["view_id"]="resident.layers.10.attn.wo_b.scale.rank0"; scale_view["sources"]=J::array({scale_source});
      write(stage/"model/resident/index.json",J{{"pack_sha256",std::string(64,'c')},{"views",J::array({scale_view,view})}});
      receipt_replacement=J{{"sha256",std::string(64,'d')},{"transform","tp2-rowwise-column-halves-v1"},{"manifest_sha256",hash(manifest)}};
    }
    J lock{{"schema_version",1},{"kind","mirage.model-composition-lock"},{"recipe",recipe},{"source",source},{"replacement",replacement}};
    if (native) lock["schema_version"]=2;
    lock["composition_sha256"]=hash(lock); write(stage/"composition-lock.json",lock); write(stage/"source-lock.json",source);
    J target=schema2;
    target["build_id"]=hash(J{{"compiler_id","mirage.deepseek_v41.nvfp4.v1"},{"package_schema_version",1},
      {"target_sm",target["target_sm"]},{"kernel_id",target["kernel_id"]},{"quantization_id",target["quantization_id"]},
      {"kernel_layout_sha256",target["layout_sha256"]},{"scratch_bytes",kernel_layout[native ? "workspace_bytes_per_token" : "scratch_bytes"]},{"alignment",kernel_layout["alignment"]}});
    if (native) target["build_id"]=schema2["build_id"];
    target["schema_version"]=3; target["architecture_profile"]=recipe["architecture_profile"];
    target["composition_sha256"]=lock["composition_sha256"]; target["source_layout_sha256"]=std::string(64,'b');
    target["model_id"]=source["model_id"]; target["source_revision"]=source["revision"]; target["served_model"]=recipe["served_model"];
    target["overlay_sha256"]=patched ? J(std::string(64,'d')) : J(nullptr);
    write(stage/"model/model.index.json",J{{"identity",identity}}); write(stage/"model/plan.json",J{{"identity",identity}});
    target["package_sha256"][0]=bytes_hash(stage/"model/model.index.json");
    write(stage/"activation.json",J{{"target",identity},{"model_index_sha256",target["package_sha256"][0]}});
    target["activation_sha256"][0]=bytes_hash(stage/"activation.json");
    if (patched) write(stage/"overlay-verification.json",J{{"tp_rank",0},{"manifest_sha256",hash(manifest)},
      {"model_index_sha256",target["package_sha256"][0]},{"pack_sha256",std::string(64,'c')}});
    const J source_receipt{{"schema_version",1},{"kind",native ? "deepseek-v41-native-source-acquisition" : "deepseek-v41-nvfp4-source-acquisition"},
      {"model_id",source["model_id"]},{"revision",source["revision"]},{"payload_verified",true},
      {"source_tree","composition-lock-adopted-local"},{"source_lock_sha256",hash(source)},{"files",source_files}};
    write(stage/"package-identity.json",J{{"tp_rank",0},{"model_id",source["model_id"]},{"revision",source["revision"]},
      {"source_layout_sha256",target["source_layout_sha256"]},{"source_lock_sha256",hash(source)},{"source_authority","adopted-local-bytes"},
      {"authority_sha256",hash(source)},{"kernel_layout_sha256",target["layout_sha256"]},{"kernel_id",target["kernel_id"]},
      {"quantization_id",target["quantization_id"]},{"build_identity_sha256",target["build_id"]},{"gate_sha256",nullptr},
      {"source_receipt_sha256",sha256_hex(source_receipt.dump(2,' ',true)+"\n")}});
    for (const auto* name : {"binding.json","memory-budget.json","mounts.json","nvfp4-profile.json"}) write(stage/name,J::object());
    if (native) {
      fs::remove(stage/"nvfp4-profile.json");
      J producer; { std::ifstream in(stage/"package-identity.json"); in >> producer; }
      producer.erase("gate_sha256"); producer["schema_version"]=1; producer["kind"]="deepseek-v41-native-rank-package";
      producer["architecture_profile"]=recipe["architecture_profile"]; producer["attention_profile"]="flash_1017_v1";
      producer["config_sha256"]=source["config_sha256"]; write(stage/"package-identity.json",producer);
      J plan{{"identity",identity},{"buffers",J::array()},{"resident_operands",J::array()},
        {"nodes",J::array()},{"routed_domains",J::array()}};
      plan["identity"]["graph_variant"]="deepseek-v41-flash-1017-text-decode-tp2-rank0";
      const J provider{{"execution_topology","spmd-tp2-ep2-v1"},{"tp_world_size",2},{"tp_rank",0},
        {"local_heads",32},{"csa2_head_chunk",16},{"csa2_launches_per_rank",2},{"local_index_heads",16},
        {"local_o_groups",4},{"vocab_shard",{0,64640}},{"expert_owner_range",{0,192}},
        {"engram_row_store","verified-random-access-artifact-v1"},{"attention_profile","flash_1017_v1"},
        {"collectives",J{{"embedding","bf16-all-reduce"},{"engram_rows","bf16-all-reduce"},
          {"index_score","bf16-all-reduce"},{"wo_b","fp32-all-reduce"},{"routed_experts","fp32-all-reduce"},{"lm_head","fp32-all-gather"}}}};
      plan["limits"]=J{{"max_positions",1048576},{"max_sessions",1}};
      plan["buffers"].push_back(J{{"buffer_id","state.layer.0.window_kv"},{"storage","session-state"},{"bytes",1024},{"alignment",256},{"shape",{1,512}}});
      for (int layer=0;layer<40;++layer) {
        plan["nodes"].push_back(J{{"node_kind","routed-expert"},{"kernel_id",target["kernel_id"]},{"workspace_bytes",52480},{"workspace_alignment",256}});
        plan["routed_domains"].push_back(J{{"layer_id",layer},{"expert_count",384},{"owned_expert_start",0},{"owned_expert_count",192},
          {"expert_kernel_id",target["kernel_id"]},{"quantization_id",target["quantization_id"]}});
      }
      J expert{{"blocks",J::array()}};
      for (int layer=0;layer<40;++layer) for (int e=0;e<192;++e) expert["blocks"].push_back(J{
        {"layer_id",layer},{"expert_id",e},{"stored_bytes",18800640},{"useful_bytes",18800640},{"padding_bytes",0},{"tensors",kernel_layout["views"]}});
      write(stage/"model/experts/index.json",expert);
      J graph{{"config_canonical_sha256",source["config_sha256"]},{"provider_contract",provider}};
      for (const auto* name : {"buffers","resident_operands","nodes","routed_domains"}) graph[name]=plan[name];
      plan["identity"]["graph_sha256"]=hash(graph); identity=plan["identity"];
      write(stage/"model/plan.json",plan); { std::ofstream out(stage/"model/plan.json",std::ios::app); out << '\n'; }
      auto original_plan=plan; original_plan["identity"]["model_id"]=source["model_id"]; original_plan["identity"]["revision"]=source["revision"];
      original_plan["identity"]["source_layout_sha256"]=target["source_layout_sha256"];
      producer.update(J{{"target_sm","sm_121"},{"code_arch","sm_121a"},{"layout_sha256",target["layout_sha256"]},
        {"index_sha256",source["audit"]["original_index_sha256"]},{"original_index_sha256",source["audit"]["original_index_sha256"]},
        {"normalized_index_sha256",source["audit"]["normalized_index_sha256"]},{"source_inventory_sha256",source["audit"]["inspection_inventory_sha256"]},
        {"plan_sha256",sha256_hex(original_plan.dump(2,' ',true)+"\n")},{"tokenizer_sha256",source["tokenizer_sha256"]},
        {"source_operand_manifest_sha256",std::string(64,'a')},{"physical_manifest_sha256",std::string(64,'a')},
        {"resident_inputs_sha256",hash(J{{"schema_version",1},{"kind","deepseek-v41-rank-resident-inputs"},
          {"model_id",source["model_id"]},{"revision",source["revision"]},{"tp_rank",0},{"source_layout_sha256",target["source_layout_sha256"]},
          {"kernel_layout_sha256",target["layout_sha256"]},{"index_sha256",source["audit"]["original_index_sha256"]},{"operands",plan["resident_operands"]}})}});
      write(stage/"package-identity.json",producer);
      J resident;
      if (patched) { std::ifstream in(stage/"model/resident/index.json"); in >> resident; }
      else resident=J{{"pack_sha256",std::string(64,'c')},{"views",J::array()}};
      while (resident["views"].size()<1219) resident["views"].push_back(J{{"view_id","synthetic.view."+std::to_string(resident["views"].size())}});
      std::uint64_t resident_offset=0;
      for (std::size_t i=0;i<resident["views"].size();++i) {
        auto& view=resident["views"][i]; view["offset"]=resident_offset;
        view["length"]=index_bytes>=1218*4096ULL ? (i==1218 ? index_bytes-resident_offset : 4096ULL) : (i==1218 ? index_bytes : 0ULL);
        view["alignment"]=4096; resident_offset+=view["length"].get<std::uint64_t>();
      }
      resident.update(J{{"schema_version",1},{"package_kind","mirage-resident-execution-package"},
        {"compiler_id",patched ? "mirage.deepseek_v41.native_overlay.v1" : "mirage.deepseek_v41.rank_resident.v1"},
        {"identity",identity},{"plan_sha256",bytes_hash(stage/"model/plan.json")},{"pack_relative_path","resident.pack"},
        {"pack_bytes",index_bytes},{"data_bytes",index_bytes},{"padding_bytes",0},{"alignment",4096}});
      write(stage/"model/resident/index.json",resident);
      { std::ofstream pack(stage/"model/resident/resident.pack",std::ios::binary); }
      fs::resize_file(stage/"model/resident/resident.pack",actual_pack_bytes); // Ordinary sparse size/identity fixture; no payload claim.
      write(stage/"model/model.index.json",J{{"identity",identity},
        {"totals",J{{"resident_pack_bytes",resident_bytes}}},{"resident",J{{"relative_path","resident/index.json"},{"index_sha256",bytes_hash(stage/"model/resident/index.json")}}},{"plan",J{{"index_sha256",bytes_hash(stage/"model/plan.json")}}},{"experts",J::array({J{{"relative_path","experts/index.json"},{"index_sha256",bytes_hash(stage/"model/experts/index.json")}}})}});
      target["package_sha256"][0]=bytes_hash(stage/"model/model.index.json");
      J activation{{"schema_version",1},{"runtime_abi","mirage-model-runtime-v1"},{"target",identity},
        {"model_package_dir","model"},{"binding_receipt","binding.json"},{"model_index_sha256",target["package_sha256"][0]},
        {"limits",J{{"sessions",1},{"positions",1048576},{"cuda_uma_ceiling_bytes",1}}},
        {"expert_pools",J::array({J{{"pool_id","text-routed"},{"kernel_id",target["kernel_id"]},{"quantization_id",target["quantization_id"]},
          {"slots",192},{"stream_slots",192},{"demand_slots",1},{"prewarm_blocks",0}}})},
        {"io",J{{"mode","io-uring-direct"},{"queue_depth",384},{"register_files",true},{"register_buffers","disabled"}}},
        {"integrity",J{{"activation","verified-model-binding"},{"fault","retained-fd"}}}};
      write(stage/"activation.json",activation); target["activation_sha256"][0]=bytes_hash(stage/"activation.json");
      if (patched) { J verification; std::ifstream in(stage/"overlay-verification.json"); in >> verification;
        verification["model_index_sha256"]=target["package_sha256"][0]; write(stage/"overlay-verification.json",verification); }
      const J facts{{"plan",plan},{"resident_pack_bytes",resident_bytes},{"expert_block_count",7680}};
      J profile{{"schema_version",1},{"kind","deepseek-v41-native-runtime-profile"},{"rank",0},
        {"architecture_profile",recipe["architecture_profile"]},{"attention_profile","flash_1017_v1"},
        {"source_lock_sha256",hash(source)},{"derivation_inputs",facts},{"activation",activation},
        {"activation_sha256",hash(activation)},{"memory_budget",J::object()},{"memory_budget_sha256",hash(J::object())}};
      const J prefill{{"per_row_arrays",2017984512},{"phase_region",1952321536},{"attention_scratch",1952321536},{"ffn_y_and_scratch",1410605056}};
      J terms=J::array();
      const auto term=[&](const char* name,std::uint64_t bytes,const char* source,bool loader,bool steady=true) {
        terms.push_back(J{{"name",name},{"bytes",bytes},{"source",source},{"loader_ledger",loader},{"steady_state",steady},{"note","synthetic CPU ledger"}});
      };
      term("resident_mapped_source",resident_bytes,"package",true,false);
      term("resident_device_image",((resident_bytes+2097152+1048575)/1048576)*1048576,"package",true);
      term("runtime_state_bank",16887802ULL,"plan",true); // 4*(1024+255)+2*(52480+255)+16 MiB
      term("runtime_state_bank_alignment",3060,"plan",true);
      term("expert_page_table",7680*24,"package",true); term("expert_store_scratch",67108864,"declared",true);
      term("aux_slot_state",0,"plan",false); term("checkpoints",20*1024,"plan",false); term("swap_scratch",0,"plan",false);
      term("prefill_workspace",3970306048ULL,"declared",false); term("engram_row_cache",1071378432,"declared",true);
      term("expert_store_metadata",16777216,"declared",true); term("cuda_context_collectives",2000000000,"declared",false);
      term("runtime_warmup",1700000000,"measured",false);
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
        "EngramRowService upper bound, both tables (V9), declared as ModelArtifactFactory.additional_allocation_bytes",
        "Expert store tables and io_uring rings (V7)",
        "CUDA context, cuBLAS 32 MiB, NCCL/RDMA, pinned staging, heaps",
        "V3 window3 (v3f, NCCL_MAX_NCHANNELS=16): warm-up start to end 1,559 MB per rank (1,605 MB at 64 channels), rank 0 = rank 1; GPU +1,055 MiB at the first layer-major prefill (modules, local memory, cuBLAS) + ~0.43 GiB host; nothing grows after ready; declared max + ~6%"};
      for (std::size_t i=0;i<terms.size();++i) terms[i]["note"]=notes[i];
      J budget{{"schema_version",1},{"kind","mirage-memory-budget-rule-h-v1"},{"model_index_sha256",target["package_sha256"][0]},
        {"plan_sha256",bytes_hash(stage/"model/plan.json")},{"tp_rank",0},{"slot_bytes",18800640},{"minimum_slots",192},
        {"maximum_slots",7680},{"stream_slots",192},{"external_baseline_bytes",11589934592ULL},{"os_floor_bytes",8589934592ULL},{"terms",terms}};
      std::uint64_t steady=192ULL*18800640,outside=0;
      for (const auto& t:terms) if (t["steady_state"]) { steady+=t["bytes"].get<std::uint64_t>(); if (!t["loader_ledger"]) outside+=t["bytes"].get<std::uint64_t>(); }
      const std::uint64_t available=130661142528ULL-8589934592ULL-11589934592ULL;
      const auto slots=(available-steady)/18800640;
      auto rule_terms=terms; rule_terms.push_back(J{{"name","expert_streaming_ring"},{"bytes",192ULL*18800640},{"source","declared"},
        {"loader_ledger",true},{"steady_state",true},{"note","192 ring slots in the Expert Arena"}});
      J rule{{"mem_total_bytes",130661142528ULL},{"os_floor_bytes",8589934592ULL},{"external_baseline_bytes",11589934592ULL},
        {"available_bytes",available},{"fixed_steady_state_bytes",steady},{"expert_slots",slots},{"stream_slots",192},
        {"expert_arena_bytes",slots*18800640},{"slot_bytes",18800640},{"headroom_bytes",available-steady-slots*18800640},
        {"cuda_uma_ceiling_bytes",available-outside},{"terms",rule_terms}};
      activation["limits"]["cuda_uma_ceiling_bytes"]=available-outside; activation["expert_pools"][0]["slots"]=slots; activation["io"]["queue_depth"]=slots+192;
      write(stage/"activation.json",activation); target["activation_sha256"][0]=bytes_hash(stage/"activation.json");
      profile["activation"]=activation; profile["activation_sha256"]=hash(activation); profile["memory_budget"]=budget; profile["memory_budget_sha256"]=hash(budget);
      profile.update(J{{"resident_states",4},{"positions",{1048576,1048576,1048576,1048576}},{"active_limit",4},{"mem_total_bytes",130661142528ULL},
        {"additional_host_reserve_bytes",8589934592ULL},{"kernel_id",target["kernel_id"]},{"quantization_id",target["quantization_id"]},
        {"kernel_layout_sha256",target["layout_sha256"]},{"target_sm","sm_121"},{"code_arch","sm_121a"},{"kernel_plugin_abi",1},
        {"slot_bytes",18800640},{"slot_count",slots},{"stream_slots",192},{"protected_floor_bytes",8589934592ULL},
        {"headroom_bytes",8589934592ULL+rule["headroom_bytes"].get<std::uint64_t>()},{"rule_h",rule},
        {"scratch",J{{"prefill",prefill},{"projection_workspace_bytes",52480},{"projection_workspace_shared",true},
          {"history_bank_bytes",16887802},{"history_alignment_bytes",3060},{"checkpoints_bytes",20480},{"expert_store_scratch_bytes",67108864},
          {"streaming_ring_bytes",192ULL*18800640},{"plan_maximum_node_workspace_bytes",52480},{"node_workspace_copies",2},{"native_metadata_reserve_bytes",16777216}}},
        {"deployment",J::object()},{"scheduling",J{{"joint_decode",0},{"speculation",false},{"lookahead",false},{"prefill_overlap",true},
          {"prefill_mode","fixed"},{"quantum",16384},{"duty_percent",75},{"paired_gathered_quant",false}}}});
      profile["deployment_sha256"]=hash(J{{"source",profile["deployment"]},{"activation_sha256",profile["activation_sha256"]},
        {"memory_budget_sha256",profile["memory_budget_sha256"]},{"architecture_profile",recipe["architecture_profile"]},
        {"source_lock_sha256",hash(source)},{"kernel_layout_sha256",target["layout_sha256"]},{"rank",0},{"positions",profile["positions"]},
        {"scratch",profile["scratch"]},{"scheduling",profile["scheduling"]}});
      write(stage/"memory-budget.json",budget);
      if (patched) profile["composition_context"]=J{{"composition_lock",lock},{"overlay_manifest",manifest}};
      profile["profile_sha256"]=hash(profile); write(stage/"runtime-profile.json",profile);
      J verification{{"schema_version",1},{"kind","deepseek-v41-native-source-verification"},
        {"model_id",source["model_id"]},{"revision",source["revision"]},{"source_lock_sha256",hash(source)},
        {"source_authority","adopted-local-bytes"},{"acquisition_sha256",sha256_hex(source_receipt.dump(2,' ',true)+"\n")},
        {"audit",source["audit"]},{"normalized_source_layout_sha256",target["source_layout_sha256"]},{"model_executed",false}};
      verification["files"]=J::object(); for (const auto& f:source_files) verification["files"][f["path"].get<std::string>()]=f;
      write(stage/"source-verification.json",verification);
      const J rope{{"kind","deepseek-v41-compressed-rope-literal"},{"positions",1048576},{"row_bytes",256},
        {"bytes",268435456},{"sha256","05106ae8c428f59e11ea3e53aeda4e5fa8e31b554d2b30c652e0f03e074cd1e8"}};
      write(stage/"literal-inputs/rope-generation-receipt.json",rope);
      fs::copy_file(profiles/"../../../../tests/fixtures/deepseek_v41_engram_hash/receipt.json",
        stage/"literal-inputs/engram-hash-receipt.json",fs::copy_options::overwrite_existing);
      J literal{{"schema_version",1},{"kind","deepseek-v41-native-literal-verification"},{"source_lock_sha256",hash(source)},
        {"model_id",source["model_id"]},{"revision",source["revision"]},{"config_sha256",source["config_sha256"]},
        {"architecture_profile",recipe["architecture_profile"]},{"attention_profile","flash_1017_v1"},
        {"kernel_layout_sha256",target["layout_sha256"]},{"original_receipt_sha256",J::object()},
        {"source_code_sha256",J{{"inference/kernel.py","1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455"},
          {"inference/engram.py","11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"},
          {"inference/config.json","2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809"}}},
        {"rope_inputs",J{{"positions",1048576},{"rope_head_dim",64},{"compress_rope_theta",160000},{"rope_factor",16},
          {"rope_original_seq_len",65536},{"rope_beta_fast",32},{"rope_beta_slow",1}}},
        {"engram_inputs",J{{"layer_ids",{1,14}},{"max_ngram_size",4},{"heads",8},{"num_embeddings",{384006168,384016682}},
          {"vocab_size",129280},{"pad_id",2},{"compressed_vocab_size",99092}}},
        {"mode","verified-existing-literal-bytes"},{"generator_executed",false},{"original_generator_provenance",J{{"rope_receipt",rope}}}};
      for (const auto* name : {"rope-generation-receipt.json","engram-hash-receipt.json"}) literal["original_receipt_sha256"][name]=bytes_hash(stage/"literal-inputs"/name);
      write(stage/"literal-provenance.json",literal); write(stage/"byte-audit.json",J::object()); write(stage/"stage-provenance.json",J::object());
    }
    write(stage/"kernel-layout.json",kernel_layout);
    J files=J::object();
    for (const auto* name : {"activation.json","binding.json","config.json","hf_quant_config.json","kernel-layout.json","memory-budget.json", "model.safetensors.index.json","model/model.index.json","mounts.json","nvfp4-profile.json","package-identity.json","source-lock.json"}) { if (!native || (std::string(name)!="hf_quant_config.json" && std::string(name)!="nvfp4-profile.json")) files[name]=bytes_hash(stage/name); }
    if (native) {
      files.erase("hf_quant_config.json"); files.erase("nvfp4-profile.json");
      for (const auto* name : {"runtime-profile.json","source-verification.json","literal-provenance.json",
          "literal-inputs/rope-generation-receipt.json","literal-inputs/engram-hash-receipt.json","byte-audit.json","stage-provenance.json"}) files[name]=bytes_hash(stage/name);
    }
    if (patched) for (const auto* name : {"overlay-manifest.json","overlay-provenance.json","overlay-verification.json"}) files[name]=bytes_hash(stage/name);
    J receipt{{"schema_version",1},{"kind",native ? "mirage.v41-composition-receipt" : "mirage.nvfp4-composition-receipt"},{"composition_sha256",lock["composition_sha256"]},
      {"source_lock_sha256",hash(source)},{"tp_rank",0},{"model_index_sha256",target["package_sha256"][0]},{"files",files},{"replacement",receipt_replacement}};
    write(stage/"composition-receipt.json",receipt); write(stage/"target.json",target);
    auto admitted=read_target_manifest(stage/"target.json");
    if (native && (resident_bytes!=6473715712ULL || actual_pack_bytes!=6473715712ULL || index_bytes!=6473715712ULL)) {
      bool reached=false, refused=false;
      try { mirage::experiments::deepseek_v41::serve::admit_rank_execution(stage/"activation.json",admitted,0,nullptr,[&](auto){reached=true;}); }
      catch(const std::exception&) { refused=true; }
      check(refused && !reached,"consistently resealed invalid native resident facts reached callback");
      std::cout << "resealed native resident rejection PASS\n"; return;
    }
    // All lock, manifest, receipt and native identity pins above follow the selected
    // names, so malformed names must fail semantic admission rather than stale hashes.
    if (native && review_mutation && std::string(review_mutation).starts_with("--index-")) {
      bool refused=false;
      try { validate_composition_package(stage,admitted,0); }
      catch (const std::exception& e) {
        refused=true;
        const std::string mode=review_mutation;
        const std::string expected=mode=="--index-raw" ? "native original index hash differs" :
          mode=="--index-normalized" ? "native canonical index hash differs" :
          mode=="--index-total" ? "native index total differs" : "native source correction is forbidden";
        check(e.what()==expected,"index tamper rejected by wrong guard");
      }
      check(refused,"native index tamper accepted");
      std::cout << review_mutation << " rejection PASS\n"; return;
    }
    bool accepted = false;
    try { validate_composition_package(stage,admitted,0); accepted = true; }
    catch (const std::exception& e) { if (name_case.valid) std::cerr << "package admission: " << e.what() << "\n"; }
    if (accepted != name_case.valid)
      throw std::runtime_error("composition name acceptance differs: model_id=" + overlay_model + " filename=" + overlay_filename);
    if (!name_case.valid) continue;
    using namespace mirage::experiments::deepseek_v41::serve;
    bool reached=false;
    admit_rank_execution(stage/"activation.json",admitted,0,native ? "mxfp4" : nullptr,[&](auto profile) {
      reached=true; check(profile==(native ? V41AttentionProfile::flash_1017_v1 : V41AttentionProfile::september_v1),"admission selected wrong attention");
    });
    check(reached,"admission never reached plugin creation");
    if (native) {
      // Keep the authenticated target and receipts unchanged while the plan
      // claims full ownership. Self-declared replication cannot bypass their pins.
      const auto plan_path=stage/"model/plan.json";
      std::string original; { std::ifstream in(plan_path); original.assign(std::istreambuf_iterator<char>(in),{}); }
      auto replicated=J::parse(original);
      for (auto& domain : replicated["routed_domains"]) {
        domain["owned_expert_start"]=0; domain["owned_expert_count"]=384;
      }
      write(plan_path,replicated);
      reached=false; bool refused=false;
      try { admit_rank_execution(stage/"activation.json",admitted,0,"mxfp4",[&](auto){reached=true;}); }
      catch (const std::exception&) { refused=true; }
      check(refused && !reached,"replicated plan with stale target hashes reached plugin creation");
      { std::ofstream out(plan_path); out << original; }
      if (review_mutation && std::string(review_mutation)=="--review-replicated-plan") {
        std::cout << "replicated plan with stale target hashes rejection PASS\n"; return;
      }
    }
    if (native && !patched) {
      const auto mutation_case=[&](const char* mode) {
        // The expert-index FD is a controlled phase barrier: config/source and
        // literal bytes were authenticated before that file is opened. The
        // existing long expert checks leave time for the independent mutator.
        struct stat expert_identity{}; check(::stat((stage/"model/experts/index.json").c_str(),&expert_identity)==0,"expert identity missing");
        const bool pack_change=std::string(mode)=="pack-in-place";
        const auto changed_path=stage/(pack_change ? "model/resident/resident.pack" : std::string(mode)=="literal-in-place" ? "literal-inputs/rope-generation-receipt.json" : "config.json");
        std::string original; { std::ifstream in(changed_path,std::ios::binary); if (pack_change) original.push_back(static_cast<char>(in.get())); else original.assign(std::istreambuf_iterator<char>(in),{}); }
        std::atomic<bool> ready=false, stop=false, mutated=false, mutated_at_callback=false;
        std::atomic<std::int64_t> opened_us=-1, mutation_us=-1, callback_us=-1;
        const auto start=std::chrono::steady_clock::now();
        const auto elapsed=[&] { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count(); };
        std::exception_ptr mutation_error;
        std::thread changer([&] {
          ready.store(true);
          try {
            while (!stop.load()) {
              bool opened=false;
              for (int fd=3;fd<256;++fd) { struct stat current{};
                if (::fstat(fd,&current)==0 && current.st_dev==expert_identity.st_dev && current.st_ino==expert_identity.st_ino) { opened=true; break; }
              }
              if (opened) {
                opened_us.store(elapsed());
                if (std::string(mode)=="replace") {
                  { std::ofstream out(stage/"config.replacement"); out << "{}"; }
                  fs::rename(stage/"config.replacement",changed_path);
                } else { std::fstream out(changed_path,std::ios::in|std::ios::out|std::ios::binary); out.put(' '); out.flush(); }
                mutation_us.store(elapsed()); mutated.store(true); break;
              }
              std::this_thread::yield();
            }
          } catch(...) { mutation_error=std::current_exception(); }
        });
        while (!ready.load()) std::this_thread::yield();
        reached=false; bool refused=false; std::string refusal;
        try { admit_rank_execution(stage/"activation.json",admitted,0,nullptr,[&](auto) {
          callback_us.store(elapsed()); mutated_at_callback.store(mutated.load()); reached=true;
        }); }
        catch(const std::exception& e) { refused=true; refusal=e.what(); }
        stop.store(true); changer.join();
        if (pack_change) { std::fstream out(changed_path,std::ios::in|std::ios::out|std::ios::binary); out << original; }
        else { std::ofstream out(changed_path,std::ios::binary|std::ios::trunc); out << original; }
        if (mutation_error) std::rethrow_exception(mutation_error);
        check(mutated.load(),"controlled admission mutation phase not reached");
        if (!refused || reached) throw std::runtime_error("changed consumed file reached plugin callback: "+std::string(mode)+
          " expert_open_us="+std::to_string(opened_us.load())+" mutation_us="+std::to_string(mutation_us.load())+
          " callback_us="+std::to_string(callback_us.load())+" callback_observed_mutated="+std::to_string(mutated_at_callback.load()));
        check(refusal=="native consumed file identity changed during admission","controlled mutation missed final identity boundary");
      };
      if (review_mutation) { mutation_case(review_mutation); std::cout << "controlled mutation rejection PASS\n"; return; }
      mutation_case("replace"); mutation_case("in-place"); mutation_case("literal-in-place"); mutation_case("pack-in-place");
    }
    if (native) {
      // Bootstrap owns this typed snapshot. Replacing the operator path cannot
      // change the target later used by activation or its attention selection.
      write(stage/"target.json",J{{"invalid","replacement after bootstrap"}});
      reached=false;
      admit_rank_execution(stage/"activation.json",admitted,0,nullptr,[&](auto attention) {
        reached=true; check(attention==V41AttentionProfile::flash_1017_v1,"frozen target reread");
      });
      check(reached,"frozen bootstrap target not used"); write(stage/"target.json",target);
    }
    if (native) {
      const auto reject_before_plugins=[&](const std::optional<TargetManifestV1>& t,const char* backend) {
        reached=false; bool refused=false;
        try { admit_rank_execution(stage/"activation.json",t,0,backend,[&](auto){reached=true;}); } catch(const std::exception&) { refused=true; }
        check(refused && !reached,"rejected native admission reached plugins");
      };
      reject_before_plugins(admitted,"nvfp4"); reject_before_plugins(std::nullopt,nullptr);
      for (const auto* name : {"hf_quant_config.json","headers","nvfp4-profile.json","colsplit-provenance.json"}) {
        fs::create_symlink("does-not-exist",stage/name); reject_before_plugins(admitted,nullptr); fs::remove(stage/name);
      }
      // Rehash the receipt and profile after each edit: semantic checks must
      // reject independently of stale self hashes or file-byte receipt pins.
      const auto mutate=[&](const char* filename,const auto& edit) {
        J original; { std::ifstream in(stage/filename); in >> original; }
        auto changed=original; edit(changed);
        if (std::string(filename)=="runtime-profile.json") { changed.erase("profile_sha256"); changed["profile_sha256"]=hash(changed); }
        write(stage/filename,changed); auto changed_receipt=receipt; changed_receipt["files"][filename]=bytes_hash(stage/filename);
        write(stage/"composition-receipt.json",changed_receipt); reject_before_plugins(admitted,nullptr);
        write(stage/filename,original); write(stage/"composition-receipt.json",receipt);
      };
      mutate("runtime-profile.json",[](auto& doc){doc["scheduling"]["quantum"]=4096;});
      mutate("runtime-profile.json",[](auto& doc){doc["derivation_inputs"]["resident_pack_bytes"]=1;});
      mutate("runtime-profile.json",[](auto& doc){doc["derivation_inputs"]["expert_block_count"]=1;});
      mutate("runtime-profile.json",[](auto& doc){doc["derivation_inputs"]["plan"]["nodes"][0]["workspace_bytes"]=52480.0;});
      mutate("runtime-profile.json",[](auto& doc){doc["activation"]["limits"]["positions"]=16;});
      mutate("source-verification.json",[](auto& doc){doc["acquisition_sha256"]=std::string(64,'9');});
      mutate("literal-provenance.json",[](auto& doc){doc["original_receipt_sha256"]["rope-generation-receipt.json"]=std::string(64,'9');});
      mutate("kernel-layout.json",[](auto& doc){doc["views"][0]["shape"][0]=1;});
      J resident; { std::ifstream in(stage/"model/resident/index.json"); in >> resident; }
      auto mismatched=resident; mismatched["pack_bytes"]=1; write(stage/"model/resident/index.json",mismatched);
      reject_before_plugins(admitted,nullptr); write(stage/"model/resident/index.json",resident);
      fs::resize_file(stage/"model/resident/resident.pack",6473715711ULL); reject_before_plugins(admitted,nullptr);
      fs::resize_file(stage/"model/resident/resident.pack",6473715712ULL);
    }
    const auto rejects=[&] { bool rejected=false; try { validate_composition_package(stage,admitted,0); } catch (const std::exception&) { rejected=true; } check(rejected,"stale composition package accepted"); };
    auto bad=receipt; bad.erase("replacement"); write(stage/"composition-receipt.json",bad); rejects();
    bad=receipt; bad["tp_rank"]=1; write(stage/"composition-receipt.json",bad); rejects();
    bad=receipt; bad["extra"]=true; write(stage/"composition-receipt.json",bad); rejects();
    write(stage/"composition-receipt.json",receipt);
    admitted.composition_sha256=std::string(64,'f'); rejects(); admitted.composition_sha256=lock["composition_sha256"].get<std::string>();
    admitted.source_layout_sha256=std::string(64,'a'); rejects(); admitted.source_layout_sha256=std::string(64,'b');
    // Rehash the ordinary receipt after a producer mutation; the semantic join still rejects it.
    std::ifstream producer_stream(stage/"package-identity.json"); auto producer=J::parse(producer_stream); producer["model_id"]="stale/base";
    write(stage/"package-identity.json",producer); receipt["files"]["package-identity.json"]=bytes_hash(stage/"package-identity.json");
    write(stage/"composition-receipt.json",receipt); rejects();
  }
  std::cout << (native ? "native composition package " : "composition package names ") << executed << " cases PASS\n";
}

int main(int argc, char** argv) {
  const auto dir = fs::temp_directory_path() / ("mirage-target-manifest-" + std::to_string(getpid()));
  fs::create_directory(dir);
  const auto path = dir / "target.json";
  std::size_t cases = 0;
  try {
    if (argc==2) {
      if (std::string(argv[1])=="--review-missing-activation") {
        full_replica_without_receipts(dir); fs::remove_all(dir); return 0;
      }
      std::ifstream in(MIRAGE_NATIVE_TARGET_FIXTURE_PATH); const J native=J::parse(in);
      const std::string mode=argv[1];
      if (mode=="--review-resident") composition_package_cases(dir,native,true,1,1);
      else if (mode=="--review-resident-index") composition_package_cases(dir,native,true,6473715712ULL,6473715712ULL,nullptr,1);
      else if (mode=="--review-pack") composition_package_cases(dir,native,true,6473715712ULL,1);
      else composition_package_cases(dir,native,true,6473715712ULL,6473715712ULL,argv[1]);
      fs::remove_all(dir); return 0;
    }
    std::ifstream input(MIRAGE_TARGET_FIXTURE_PATH);
    const J schema1 = J::parse(input);
    auto accepts = [&](const std::string& text, bool valid) {
      { std::ofstream out(path); out << text; }
      bool accepted = false;
      try { static_cast<void>(read_target_manifest(path)); accepted = true; }
      catch (const std::exception&) {}
      if (accepted != valid) throw std::runtime_error("target acceptance differs at case " + std::to_string(cases) + ": " + text);
      ++cases;
    };
    // Pin to the actual public probe's canonical layout, catching stale literals.
    std::ifstream probe_input(MIRAGE_LAYOUT_PROBE_PATH);
    const std::string probe((std::istreambuf_iterator<char>(probe_input)), std::istreambuf_iterator<char>());
    const auto begin = probe.find("R\"JSON(");
    check(begin != std::string::npos, "probe layout missing");
    const auto end = probe.find(")JSON\"", begin);
    check(end != std::string::npos, "probe layout end missing");
    auto layout = J::parse(probe.substr(begin + 7, end - begin - 7));
    const auto layout_hash = layout.at("layout_sha256"); layout.erase("layout_sha256");
    check(layout_hash == mirage::detail::sha256_hex(layout.dump()) &&
          layout_hash == schema1.at("layout_sha256"), "public layout pin differs"); ++cases;
    accepts(schema1.dump(), true);
    auto p = read_target_manifest(path);
    check(p.schema_version == 1 && !p.release_build_id && p.build_id == std::string(64, 'c'), "schema1 changed");
    check(mirage::experiments::deepseek_v41::serve::attention_profile_for(p)==mirage::experiments::deepseek_v41::serve::V41AttentionProfile::september_v1,"legacy selector drift");
    fs::create_symlink(path.filename(),dir/"target-link.json");
    check(read_target_manifest(dir/"target-link.json").schema_version==1,"legacy target symlink drift");
    fs::remove(dir/"target-link.json");
    J schema2 = schema1; schema2["schema_version"] = 2; schema2["release_build_id"] = std::string(64, 'f');
    accepts(schema2.dump(), true); p = read_target_manifest(path);
    check(p.schema_version == 2 && p.release_build_id == std::string(64, 'f') && p.build_id == std::string(64, 'c'), "schema2 changed package ID");
    for (const auto& value : {J(nullptr), J(""), J(4), J(std::string(64, 'F')), J(std::string(64, 'g')), J(std::string(63, 'a')), J(std::string(65, 'a'))}) {
      auto bad = schema2; bad["release_build_id"] = value; accepts(bad.dump(), false);
      bad = schema1; bad["release_build_id"] = value; accepts(bad.dump(), false);
    }
    auto bad = schema1; bad["release_build_id"] = std::string(64, 'f'); accepts(bad.dump(), false);
    bad = schema2; bad.erase("release_build_id"); accepts(bad.dump(), false);
    for (auto base : {schema1, schema2}) {
      for (const auto& item : base.items()) {
        bad = base; bad.erase(item.key()); accepts(bad.dump(), false);
      }
      bad = base; bad["extra"] = 1; accepts(bad.dump(), false);
      for (int schema : {0, 3}) { bad = base; bad["schema_version"] = schema; accepts(bad.dump(), false); }
      auto text = base.dump(); text.insert(1, "\"schema_version\":1,"); accepts(text, false);
      accepts(base.dump() + " {}", false);
    }
    bad = schema2; bad["overlay_sha256"] = std::string(64, 'a'); accepts(bad.dump(), false);
    bad = schema2; bad["package_sha256"] = J::array({std::string(64,'a')}); accepts(bad.dump(), false);
    bad = schema2; bad["workspace_bytes_per_token"] = 1; accepts(bad.dump(), false);
    J schema3 = schema2;
    schema3["schema_version"] = 3;
    schema3["architecture_profile"] = "deepseek-v41-flash-nvfp4-sm121a-v1";
    schema3["composition_sha256"] = std::string(64, 'a');
    schema3["source_layout_sha256"] = std::string(64, 'b');
    schema3["model_id"] = "compatible/base";
    schema3["source_revision"] = std::string(40, '1');
    schema3["served_model"] = "custom/model";
    for (const auto& overlay : {J(nullptr), J(std::string(64, 'd'))}) {
      schema3["overlay_sha256"] = overlay;
      accepts(schema3.dump(), true);
      for (const auto& item : schema3.items()) {
        bad = schema3; bad.erase(item.key()); accepts(bad.dump(), false);
      }
      bad = schema3; bad["extra"] = 1; accepts(bad.dump(), false);
      for (const auto* key : {"architecture_profile", "composition_sha256", "source_layout_sha256", "model_id", "served_model", "source_revision"}) {
        bad = schema3; bad[key] = ""; accepts(bad.dump(), false);
      }
      bad = schema3; bad["overlay_sha256"] = ""; accepts(bad.dump(), false);
      bad = schema3; bad["block_bytes"] = 1; accepts(bad.dump(), false);
      bad = schema3; bad["block_bytes"] = 19910656.0; accepts(bad.dump(), false);
      auto text = schema3.dump(); text.insert(1, "\"overlay_sha256\":null,"); accepts(text, false);
    }
    // TP2 column split (backends/deepseek_v41_ffn/.../nvfp4_colsplit.hpp): its
    // own kernel id and 9,957,376-byte blocks; only the layout digest's format
    // (activation binds it to the package, the colsplit Plugin pins the views).
    // Mixing either identity's kernel, block size or layout is rejected.
    const std::string colsplit_kernel = "deepseek_v41.nvfp4_routed_expert.colsplit2.v1";
    for (auto base : {schema2, schema3}) {
      J colsplit = base;
      colsplit["kernel_id"] = colsplit_kernel;
      colsplit["block_bytes"] = 9957376;
      colsplit["layout_sha256"] = std::string(64, '9');
      accepts(colsplit.dump(), true);
      p = read_target_manifest(path);
      check(p.kernel_id == colsplit_kernel && p.block_bytes == 9957376 &&
            p.layout_sha256 == std::string(64, '9') && p.schema_version == base.at("schema_version"),
            "column-split target changed");
      colsplit["layout_sha256"] = schema1.at("layout_sha256"); accepts(colsplit.dump(), true);
      colsplit["layout_sha256"] = std::string(64, '9');
      bad = colsplit; bad["block_bytes"] = 19910656; accepts(bad.dump(), false);
      bad = colsplit; bad["block_bytes"] = 9957376 + 4096; accepts(bad.dump(), false);
      bad = colsplit; bad["kernel_id"] = "deepseek_v41.nvfp4_routed_expert.v1"; accepts(bad.dump(), false);
      bad = colsplit; bad["kernel_id"] = colsplit_kernel + "x"; accepts(bad.dump(), false);
      bad = colsplit; bad["layout_sha256"] = std::string(63, '9'); accepts(bad.dump(), false);
      bad = colsplit; bad["layout_sha256"] = std::string(64, 'G'); accepts(bad.dump(), false);
      bad = colsplit; bad["workspace_bytes_per_token"] = 11149568 / 2; accepts(bad.dump(), false);
      bad = colsplit; bad["quantization_id"] = "fp4-e2m1-ue8m0-group32-v1"; accepts(bad.dump(), false);
      bad = base; bad["block_bytes"] = 9957376; accepts(bad.dump(), false);
      bad = base; bad["layout_sha256"] = std::string(64, '9'); accepts(bad.dump(), false);
    }
    // Shared synthetic NON-PAYLOAD fixture: only the registered execution tuple
    // and producer build digest are real; package/activation/source-layout,
    // composition and release hashes are synthetic labels, not GPU evidence.
    std::ifstream native_input(MIRAGE_NATIVE_TARGET_FIXTURE_PATH);
    const J native_json = J::parse(native_input);
    accepts(native_json.dump(), true);
    using namespace mirage::experiments::deepseek_v41::serve;
    check(attention_profile_for(read_target_manifest(path))==V41AttentionProfile::flash_1017_v1,"native selector");
    const auto selected=read_target_manifest(path);
    std::array<std::byte,32> nonce{}; nonce[0]=std::byte{1};
    const auto connection=native_target_connection(nonce,selected);
    std::string hex; constexpr char digits[]="0123456789abcdef";
    for (auto byte:connection) { const auto v=std::to_integer<unsigned>(byte); hex+=digits[v>>4]; hex+=digits[v&15]; }
    check(hex=="9d7db8f13726ee686a27f17e29b5857cd1159f5c09b614f9e4fa996a49d5cab6","native connection domain/canonical vector differs");
    auto changed_typed=selected; changed_typed.package_sha256[0]=std::string(64,'9');
    check(connection!=native_target_connection(nonce,changed_typed),"typed target digest cached across mutation");
    changed_typed=selected; changed_typed.architecture_profile="unsupported";
    bool unsupported=false; try { static_cast<void>(native_target_connection(nonce,changed_typed)); } catch(const std::exception&) { unsupported=true; }
    check(unsupported,"unsupported typed profile hashed as admitted target");
    nonce[0]=std::byte{2}; check(connection!=native_target_connection(nonce,selected),"nonce discarded"); nonce[0]=std::byte{1};
    for (const auto* field : {"package_sha256","activation_sha256"}) for (int rank : {0,1}) {
      auto changed=native_json; changed[field][rank]=std::string(64,'9'); accepts(changed.dump(),true);
      check(connection!=native_target_connection(nonce,read_target_manifest(path)),"rank hash omitted from connection");
    }
    for (const auto* field : {"release_build_id","composition_sha256","source_layout_sha256","served_model","overlay_sha256"}) {
      auto changed=native_json; changed[field]=std::string(64,'9'); accepts(changed.dump(),true);
      const auto other=native_target_connection(nonce,read_target_manifest(path));
      check(connection!=other,"target field omitted from connection");
      mirage::expert_transport::FrameHeader a{}, b{}; a.connection=connection; b.connection=other;
      check(a!=b,"different native targets share authenticated header identity");
      b.connection=nonce; check(a!=b,"native and legacy share authenticated header identity");
    }
    accepts(native_json.dump(4),true); check(connection==native_target_connection(nonce,read_target_manifest(path)),"JSON formatting affects connection");
    for (const auto* field : {"architecture_profile","model_id","source_revision","kernel_id","layout_sha256","quantization_id","build_id"}) {
      auto changed=native_json; changed[field]="unsupported"; accepts(changed.dump(),false);
    }
    full_replica_without_receipts(dir);
    composition_package_cases(dir,native_json,true);
    composition_package_cases(dir,native_json,true,1,1);
    composition_package_cases(dir,native_json,true,6473715712ULL,1);
    composition_package_cases(dir,native_json,true,6473715712ULL,6473715712ULL,nullptr,1);
    for (const auto* mode : {"--index-raw","--index-normalized","--index-correction","--index-total","--index-zero"})
      composition_package_cases(dir,native_json,true,6473715712ULL,6473715712ULL,mode);
    composition_package_cases(dir,schema2);
    fs::remove(path);
    bool rejected = false; try { static_cast<void>(read_target_manifest(path)); } catch (const std::exception&) { rejected = true; }
    check(rejected, "missing file accepted"); ++cases;
    rejected = false; try { static_cast<void>(read_target_manifest(dir)); } catch (const std::exception&) { rejected = true; }
    check(rejected, "directory accepted"); ++cases;
    fs::remove_all(dir);
    std::cout << "target_manifest " << cases << " cases PASS\n";
  } catch (const std::exception& e) { fs::remove_all(dir); std::cerr << e.what() << '\n'; return 1; }
}
