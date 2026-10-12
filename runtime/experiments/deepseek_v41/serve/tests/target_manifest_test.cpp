#include "target_manifest.hpp"
#include "sha256.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <unistd.h>

using J = nlohmann::json;
namespace fs = std::filesystem;
using mirage::experiments::deepseek_v41::serve::read_target_manifest;
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
// Host-only startup joins. Payload/binding execution stays in model activation;
// these files exercise the production composition metadata admission seam.
void composition_package_cases(const fs::path& dir, const J& schema2) {
  using mirage::detail::sha256_hex;
  using mirage::experiments::deepseek_v41::serve::validate_composition_package;
  const auto hash = [](const J& v) { return sha256_hex(v.dump(-1,' ',true)); };
  const auto write = [](const fs::path& p,const J& v) { fs::create_directories(p.parent_path()); std::ofstream out(p); out << v.dump(2); };
  const auto bytes_hash = [](const fs::path& p) { std::ifstream in(p,std::ios::binary); return sha256_hex(std::string((std::istreambuf_iterator<char>(in)),{})); };
  const auto profiles = fs::path(MIRAGE_LAYOUT_PROBE_PATH).parent_path()/"../../../../src/mirage/adapters/profiles";
  std::ifstream probe_input(MIRAGE_LAYOUT_PROBE_PATH);
  const std::string probe((std::istreambuf_iterator<char>(probe_input)),{});
  const auto begin=probe.find("R\"JSON("); const auto end=probe.find(")JSON\"",begin);
  const auto kernel_layout=J::parse(probe.substr(begin+7,end-begin-7));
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
  for (const auto& name_case : name_cases) {
    const bool patched = name_case.patched;
    const auto& overlay_model = name_case.model_id;
    const auto& overlay_filename = name_case.filename;
    const auto stage = dir/(patched ? "patched" : "base"); fs::create_directories(stage/"model");
    J source_files=J::array(); J source;
    for (const auto* name : {"config.json","hf_quant_config.json","model.safetensors.index.json"}) {
      J doc=J::object();
      if (std::string(name)!="model.safetensors.index.json") {
        std::ifstream in(profiles/(std::string(name)=="config.json" ? "deepseek_v41_nvfp4_config.json" : "deepseek_v41_nvfp4_quant.json")); in >> doc;
      }
      write(stage/name,doc);
      source_files.push_back(J{{"path",name},{"bytes",fs::file_size(stage/name)},{"sha256",bytes_hash(stage/name)}});
      if (std::string(name)=="config.json") source["config_sha256"]=hash(doc);
      if (std::string(name)=="hf_quant_config.json") source["quantization_metadata_sha256"]=hash(doc);
    }
    source_files.insert(source_files.begin()+1,J{{"path","fixture.safetensors"},{"bytes",1},{"sha256",std::string(64,'a')}});
    source["model_id"]="compatible/base"; source["revision"]=std::string(40,'1'); source["files"]=source_files;
    source["tokenizer_sha256"]="c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";
    source["audit"]=J{{"model_id",source["model_id"]},{"revision",source["revision"]},{"original_index_sha256",std::string(64,'a')},
      {"normalized_index_sha256",std::string(64,'a')},{"source_layout_sha256",std::string(64,'b')},{"declared_bytes",1},{"observed_bytes",1},
      {"inspection_inventory_sha256",std::string(64,'a')},{"shard_headers_sha256",J{{"fixture.safetensors",std::string(64,'a')}}}};
    J recipe{{"schema_version",1},{"kind","mirage.model-composition"},{"architecture_profile","deepseek-v41-flash-nvfp4-sm121a-v1"},
      {"served_model","custom/model"},{"base",J{{"model_id",source["model_id"]},{"revision",source["revision"]}}},{"overlay",nullptr}};
    J replacement=nullptr, manifest, identity{{"model_id",source["model_id"]},{"revision",source["revision"]},
      {"source_layout_sha256",std::string(64,'b')},{"tokenizer_sha256",source["tokenizer_sha256"]}};
    J receipt_replacement=nullptr;
    if (patched) {
      recipe["overlay"]=J{{"kind","tensor-replace"},{"model_id",overlay_model},{"revision",std::string(40,'2')},{"filename",overlay_filename},{"sha256",std::string(64,'d')}};
      const J scale{{"name","layers.10.attn.wo_b.scale"},{"dtype","F8_E8M0"},{"shape",{160,256}},{"offset",128},{"length",40960}};
      const J tensor{{"name","layers.10.attn.wo_b.weight"},{"dtype","F8_E4M3"},{"shape",{5120,8192}},{"offset",41088},{"length",41943040}};
      replacement=J{{"file",J{{"path",overlay_filename},{"bytes",41984128},{"sha256",std::string(64,'d')}}},{"header_sha256",std::string(64,'a')},
        {"tensors",J::array({scale,tensor})},{"transform","tp2-rowwise-column-halves-v1"}};
      auto observed=tensor; observed["sha256"]=std::string(64,'e'); observed["rank_sha256"]={std::string(64,'f'),std::string(64,'a')};
      auto observed_scale=scale; observed_scale["sha256"]=std::string(64,'e'); observed_scale["rank_sha256"]={std::string(64,'f'),std::string(64,'a')};
      J patch{{"repository",overlay_model},{"revision",std::string(40,'2')},{"filename",overlay_filename},{"bytes",41984128},
        {"sha256",std::string(64,'d')},{"header_sha256",std::string(64,'a')},{"tensors",J::array({observed_scale,observed})}};
      manifest=J{{"base_identity",identity},{"patch",patch},{"transform",J{{"id","tp2-rowwise-column-halves-v1"},{"world_size",2},{"affected_tensors",J::array({scale["name"],tensor["name"]})}}}};
      identity["model_id"]=overlay_model; identity["revision"]=std::string(40,'2')+"+native."+hash(manifest);
      identity["source_layout_sha256"]=hash(J{{"base_layout",std::string(64,'b')},{"patch",patch},{"transform",manifest["transform"]}});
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
    lock["composition_sha256"]=hash(lock); write(stage/"composition-lock.json",lock); write(stage/"source-lock.json",source);
    J target=schema2;
    target["build_id"]=hash(J{{"compiler_id","mirage.deepseek_v41.nvfp4.v1"},{"package_schema_version",1},
      {"target_sm",target["target_sm"]},{"kernel_id",target["kernel_id"]},{"quantization_id",target["quantization_id"]},
      {"kernel_layout_sha256",target["layout_sha256"]},{"scratch_bytes",kernel_layout["scratch_bytes"]},{"alignment",kernel_layout["alignment"]}});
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
    const J source_receipt{{"schema_version",1},{"kind","deepseek-v41-nvfp4-source-acquisition"},
      {"model_id",source["model_id"]},{"revision",source["revision"]},{"payload_verified",true},
      {"source_tree","composition-lock-adopted-local"},{"source_lock_sha256",hash(source)},{"files",source_files}};
    write(stage/"package-identity.json",J{{"tp_rank",0},{"model_id",source["model_id"]},{"revision",source["revision"]},
      {"source_layout_sha256",target["source_layout_sha256"]},{"source_lock_sha256",hash(source)},{"source_authority","adopted-local-bytes"},
      {"authority_sha256",hash(source)},{"kernel_layout_sha256",target["layout_sha256"]},{"kernel_id",target["kernel_id"]},
      {"quantization_id",target["quantization_id"]},{"build_identity_sha256",target["build_id"]},{"gate_sha256",nullptr},
      {"source_receipt_sha256",sha256_hex(source_receipt.dump(2,' ',true)+"\n")}});
    for (const auto* name : {"binding.json","memory-budget.json","mounts.json","nvfp4-profile.json"}) write(stage/name,J::object());
    write(stage/"kernel-layout.json",kernel_layout);
    J files=J::object();
    for (const auto* name : {"activation.json","binding.json","config.json","hf_quant_config.json","kernel-layout.json","memory-budget.json", "model.safetensors.index.json","model/model.index.json","mounts.json","nvfp4-profile.json","package-identity.json","source-lock.json"}) files[name]=bytes_hash(stage/name);
    if (patched) for (const auto* name : {"overlay-manifest.json","overlay-provenance.json","overlay-verification.json"}) files[name]=bytes_hash(stage/name);
    J receipt{{"schema_version",1},{"kind","mirage.nvfp4-composition-receipt"},{"composition_sha256",lock["composition_sha256"]},
      {"source_lock_sha256",hash(source)},{"tp_rank",0},{"model_index_sha256",target["package_sha256"][0]},{"files",files},{"replacement",receipt_replacement}};
    write(stage/"composition-receipt.json",receipt); write(stage/"target.json",target);
    auto admitted=read_target_manifest(stage/"target.json");
    // All lock, manifest, receipt and native identity pins above follow the selected
    // names, so malformed names must fail semantic admission rather than stale hashes.
    bool accepted = false;
    try { validate_composition_package(stage,admitted,0); accepted = true; }
    catch (const std::exception&) {}
    if (accepted != name_case.valid)
      throw std::runtime_error("composition name acceptance differs: model_id=" + overlay_model + " filename=" + overlay_filename);
    if (!name_case.valid) continue;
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
  std::cout << "composition package names " << name_cases.size() << " cases PASS\n";
}

int main() {
  const auto dir = fs::temp_directory_path() / ("mirage-target-manifest-" + std::to_string(getpid()));
  fs::create_directory(dir);
  const auto path = dir / "target.json";
  std::size_t cases = 0;
  try {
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
