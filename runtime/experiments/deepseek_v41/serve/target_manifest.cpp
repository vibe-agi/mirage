#include "target_manifest.hpp"
#include "strict_json.hpp"
#include "sha256.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"
#include <regex>
#include <set>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace mirage::experiments::deepseek_v41::serve {
namespace fs = std::filesystem;
namespace {
void require(bool value, const char* reason) {
  if (!value) throw std::runtime_error(reason);
}
bool safe_name(const std::string& s, bool file = false) {
  if (s.empty() || s.size() > 256 || !std::regex_match(s, std::regex("[A-Za-z0-9][A-Za-z0-9._/-]*")) ||
      (file && s.find('/') != std::string::npos)) return false;
  std::size_t start = 0;
  do { const auto end = s.find('/', start); const auto part = s.substr(start, end - start);
    if (part.empty() || part == "." || part == "..") return false;
    if (end == std::string::npos) return true;
    start = end + 1;
  } while (true);
}
}
TargetManifestV1 read_target_manifest(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  require(static_cast<bool>(stream) && fs::is_regular_file(path), "target manifest is not a regular file");
  const std::string payload((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
  const auto value = mirage::detail::parse_strict_json(payload);
  require(value.is_object() && value.contains("schema_version") &&
          value.at("schema_version").is_number_integer(), "target manifest schema differs");
  const auto schema = value.at("schema_version").get<std::int64_t>();
  require((schema == 1 && value.size() == 16 && !value.contains("release_build_id")) ||
          (schema == 2 && value.size() == 17 && value.contains("release_build_id")) ||
          (schema == 3 && value.size() == 20 && value.contains("release_build_id") &&
           value.contains("architecture_profile") && value.contains("composition_sha256") &&
           value.contains("source_layout_sha256")),
          "target manifest field set differs");
  for (const auto* name : {"schema_version", "kind", "source_revision", "overlay_sha256",
       "build_id", "layout_sha256", "package_sha256", "activation_sha256", "model_id",
       "kernel_id", "target_sm", "code_arch", "quantization_id", "served_model",
       "block_bytes", "workspace_bytes_per_token"})
    require(value.contains(name), "target manifest missing field");
  require(value.at("kind") == "mirage.v41.target", "target manifest kind differs");
  const auto hex = [](const std::string& s) { return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }); };
  for (const auto* name : {"block_bytes", "workspace_bytes_per_token"})
    require(value.at(name).is_number_unsigned() || (value.at(name).is_number_integer() && value.at(name).get<std::int64_t>() >= 0), "target geometry must be unsigned integers");
  require(value.at("overlay_sha256").is_string() || (schema == 3 && value.at("overlay_sha256").is_null()), "target overlay type differs");
  TargetManifestV1 result{value.at("source_revision"), value.at("overlay_sha256").is_null() ? "" : value.at("overlay_sha256").get<std::string>(), value.at("build_id"), value.at("layout_sha256"), {}, {}, value.at("model_id"), value.at("kernel_id"), value.at("target_sm"), value.at("code_arch"), value.at("quantization_id"), value.at("served_model"), value.at("block_bytes"), value.at("workspace_bytes_per_token"), 0, {}};
  result.schema_version = static_cast<std::uint32_t>(schema);
  if (schema >= 2) {
    require(value.at("release_build_id").is_string(), "target manifest release ID is not a string");
    result.release_build_id = value.at("release_build_id").get<std::string>();
    require(hex(*result.release_build_id), "target manifest release ID differs");
  }
  if (schema != 3) require(result.source_revision == "3431dde3247c13b5957f682b1e3c6fcae2566079" &&
              result.overlay_sha256 == "5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5" &&
              hex(result.overlay_sha256) &&
              hex(result.build_id) && hex(result.layout_sha256),
          "target manifest source/build/hash identity differs");
  for (const auto& [name, target] : {std::pair{"package_sha256", &result.package_sha256}, std::pair{"activation_sha256", &result.activation_sha256}}) { require(value.at(name).is_array() && value.at(name).size() == 2, "target manifest rank hash count differs"); for (std::size_t i=0;i<2;++i) { target->at(i)=value.at(name).at(i); require(hex(target->at(i)), "target manifest rank hash differs"); } }
  if (schema == 3) {
    result.architecture_profile = value.at("architecture_profile").get<std::string>();
    result.composition_sha256 = value.at("composition_sha256").get<std::string>();
    result.source_layout_sha256 = value.at("source_layout_sha256").get<std::string>();
    require(*result.architecture_profile == "deepseek-v41-flash-nvfp4-sm121a-v1" &&
            hex(*result.composition_sha256) && hex(*result.source_layout_sha256) &&
            hex(result.build_id) && (value.at("overlay_sha256").is_null() || hex(result.overlay_sha256)) &&
            safe_name(result.model_id) && safe_name(result.served_model) &&
            std::regex_match(result.source_revision, std::regex("[0-9a-f]{40}")), "target composition identity differs");
  }
  // The routed-Expert identities this build serves: EP2 full blocks under the
  // probed layout, or the TP2 column split (nvfp4_colsplit.hpp). A column-split
  // layout digest is bound to its package at activation (the model index's
  // layout_sha256 must equal this one) and the colsplit Plugin admits only its
  // exact operand views, so only the digest's format is checked here.
  namespace colsplit = mirage::backends::deepseek_v41_ffn::colsplit;
  const bool ep2 = result.kernel_id == "deepseek_v41.nvfp4_routed_expert.v1" && result.block_bytes == 19'910'656 &&
                   result.layout_sha256 == "297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510";
  const bool column_split = result.kernel_id == colsplit::kernel_id &&
                            result.block_bytes == colsplit::slot_bytes && hex(result.layout_sha256);
  require((schema == 3 || (result.model_id == "nvidia/DeepSeek-V4.1-Flash-NVFP4" && result.served_model == "deepseek-v4.1-flash")) && (ep2 || column_split) && result.target_sm == "sm_121" && result.code_arch == "sm_121a" && result.quantization_id == "nvfp4-e2m1-e4m3-group16-w4a4-v1" && result.workspace_bytes_per_token == 11'149'568, "target manifest identity differs");
  return result;
}
namespace {
using Json = nlohmann::json;
std::string document_bytes(const fs::path& path) {
  require(!fs::is_symlink(path) && fs::is_regular_file(path), "composition document must be regular");
  std::ifstream input(path, std::ios::binary);
  require(static_cast<bool>(input), "composition document unreadable");
  return {(std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>()};
}
Json document(const fs::path& path) { return mirage::detail::parse_strict_json(document_bytes(path)); }
std::string canonical_sha(const Json& value) { return mirage::detail::sha256_hex(value.dump(-1, ' ', true)); }
bool digest_string(const Json& value, std::size_t size = 64) {
  if (!value.is_string()) return false;
  const auto& s=value.get_ref<const std::string&>();
  return s.size()==size && std::all_of(s.begin(),s.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
bool integer(const Json& value) { return value.is_number_unsigned() || (value.is_number_integer() && value.get<std::int64_t>()>=0); }
void fields(const Json& value, std::initializer_list<const char*> names) {
  require(value.is_object() && value.size() == names.size(), "composition field set differs");
  for (const auto* name : names) require(value.contains(name), "composition missing field");
}
}

void validate_composition_package(const fs::path& stage, const TargetManifestV1& target, std::uint32_t rank) {
  // Manifest transform is still tp2 (world_size==2) until R2; rank bound matches.
  require(target.schema_version == 3 && rank < 2, "composition startup schema/rank differs (tp2)");
  auto lock = document(stage / "composition-lock.json");
  fields(lock, {"schema_version", "kind", "recipe", "source", "replacement", "composition_sha256"});
  require(integer(lock.at("schema_version")) && lock.at("schema_version") == 1 && lock.at("kind") == "mirage.model-composition-lock" &&
          lock.at("composition_sha256") == *target.composition_sha256, "composition lock identity differs");
  lock.erase("composition_sha256");
  require(canonical_sha(lock) == *target.composition_sha256, "composition lock self digest differs");
  const auto& recipe = lock.at("recipe");
  fields(recipe, {"schema_version", "kind", "architecture_profile", "served_model", "base", "overlay"});
  fields(recipe.at("base"), {"model_id", "revision"});
  require(integer(recipe.at("schema_version")) && recipe.at("schema_version") == 1 && recipe.at("kind") == "mirage.model-composition" &&
          recipe.at("architecture_profile") == *target.architecture_profile &&
          recipe.at("served_model") == target.served_model && recipe.at("base").at("model_id") == target.model_id &&
          recipe.at("base").at("revision") == target.source_revision, "composition recipe target differs");
  const auto& source = lock.at("source");
  fields(source, {"model_id", "revision", "audit", "files", "config_sha256", "quantization_metadata_sha256", "tokenizer_sha256"});
  const auto source_sha = canonical_sha(source);
  require(source == document(stage / "source-lock.json") && source.at("model_id") == target.model_id &&
          source.at("revision") == target.source_revision &&
          source.at("tokenizer_sha256") == "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
          "composition source authority differs");
  const auto& audit = source.at("audit");
  fields(audit, {"model_id", "revision", "original_index_sha256", "normalized_index_sha256", "source_layout_sha256",
      "declared_bytes", "observed_bytes", "shard_headers_sha256", "inspection_inventory_sha256"});
  require(audit.at("model_id")==target.model_id && audit.at("revision")==target.source_revision &&
          integer(audit.at("declared_bytes")) && integer(audit.at("observed_bytes")), "composition audit identity differs");
  for (const auto* key : {"original_index_sha256","normalized_index_sha256","source_layout_sha256","inspection_inventory_sha256"})
    require(digest_string(audit.at(key)), "composition audit digest differs");
  const auto& headers=audit.at("shard_headers_sha256");
  require(headers.is_object() && !headers.empty(), "composition source headers missing");
  std::set<std::string> source_names{"config.json","hf_quant_config.json","model.safetensors.index.json"};
  for (const auto& [name,sha] : headers.items()) {
    require(std::regex_match(name,std::regex("[A-Za-z0-9][A-Za-z0-9._-]*\\.safetensors")) && digest_string(sha), "composition source header differs");
    source_names.insert(name);
  }
  require(source.at("files").is_array() && source.at("files").size()==source_names.size(), "composition source file closure differs");
  std::string previous;
  for (const auto& file : source.at("files")) {
    fields(file,{"path","bytes","sha256"}); const auto name=file.at("path").get<std::string>();
    require(source_names.contains(name) && name>previous && integer(file.at("bytes")) && file.at("bytes")>0 && digest_string(file.at("sha256")), "composition source file identity differs");
    previous=name;
  }
  auto source_layout = audit.at("source_layout_sha256").get<std::string>();
  if (audit.at("declared_bytes") != audit.at("observed_bytes"))
    source_layout = mirage::detail::sha256_hex(std::string("mirage.nvfp4.corrected-index.v1") + '\0' + source_layout + '\0' + audit.at("normalized_index_sha256").get<std::string>());
  require(source_layout == *target.source_layout_sha256, "composition source layout differs");
  for (const auto* name : {"config.json", "hf_quant_config.json", "model.safetensors.index.json"}) {
    bool found = false;
    for (const auto& file : source.at("files")) if (file.at("path") == name) {
      require(!found && file.at("bytes") == fs::file_size(stage/name) &&
              file.at("sha256") == mirage::detail::sha256_hex(document_bytes(stage/name)), "composition source metadata bytes differ");
      found = true;
    }
    require(found, "composition source metadata missing");
  }
  require(canonical_sha(document(stage/"config.json")) == source.at("config_sha256").get<std::string>() &&
          canonical_sha(document(stage/"hf_quant_config.json")) == source.at("quantization_metadata_sha256").get<std::string>(),
          "composition source semantic hashes differ");
  // The registered semantics permit only explicitly named provenance metadata.
  auto config = document(stage/"config.json"); auto quant = document(stage/"hf_quant_config.json");
  for (const auto* name : {"_name_or_path", "_commit_hash", "transformers_version"}) config.erase(name);
  config.at("quantization_config").erase("producer"); quant.erase("producer");
  require(canonical_sha(config) == "f17c7eee068eae71e1328ddf07931bc2f6bc537b943aa3fac85622ded669a643" &&
          canonical_sha(quant) == "cbca0eef3873aa9fdeee19474ed50aaa446931602c6d316110a99b7e10c28b42",
          "unsupported composition semantic profile");
  const auto receipt = document(stage/"composition-receipt.json");
  fields(receipt, {"schema_version", "kind", "composition_sha256", "source_lock_sha256", "tp_rank", "model_index_sha256", "files", "replacement"});
  require(integer(receipt.at("schema_version")) && receipt.at("schema_version") == 1 && receipt.at("kind") == "mirage.nvfp4-composition-receipt" &&
          receipt.at("composition_sha256") == *target.composition_sha256 && receipt.at("source_lock_sha256") == source_sha &&
          receipt.at("tp_rank").is_number_unsigned() && receipt.at("tp_rank") == rank &&
          receipt.at("model_index_sha256") == target.package_sha256.at(rank), "composition receipt identity differs");
  std::set<std::string> names{"activation.json", "binding.json", "config.json", "hf_quant_config.json", "kernel-layout.json", "memory-budget.json",
      "model.safetensors.index.json", "model/model.index.json", "mounts.json", "nvfp4-profile.json", "package-identity.json", "source-lock.json"};
  const bool patched = !target.overlay_sha256.empty();
  require(recipe.at("overlay").is_null() == !patched && lock.at("replacement").is_null() == !patched,
          "composition optional replacement differs");
  for (const auto* name : {"overlay-manifest.json", "overlay-provenance.json", "overlay-verification.json"}) {
    if (patched) names.insert(name);
    else require(!fs::exists(stage/name), "base-only composition has overlay documents");
  }
  const auto& files = receipt.at("files");
  require(files.is_object() && files.size() == names.size(), "composition receipt file set differs");
  for (const auto& name : names)
    require(files.contains(name) && files.at(name) == mirage::detail::sha256_hex(document_bytes(stage/name)), "composition receipt file bytes differ");
  require(files.at("model/model.index.json") == target.package_sha256.at(rank) &&
          files.at("activation.json") == target.activation_sha256.at(rank), "composition target rank bytes differ");
  auto layout=document(stage/"kernel-layout.json");
  require(layout.at("layout_sha256")==target.layout_sha256, "composition kernel layout identity differs");
  layout.erase("layout_sha256");
  require(canonical_sha(layout)==target.layout_sha256 && integer(layout.at("scratch_bytes")) &&
          layout.at("scratch_bytes")==target.workspace_bytes_per_token && integer(layout.at("slot_bytes")) &&
          layout.at("slot_bytes")==target.block_bytes && integer(layout.at("alignment")) && layout.at("alignment")==4096,
          "composition kernel layout geometry differs");
  const Json build_identity{{"compiler_id","mirage.deepseek_v41.nvfp4.v1"},{"package_schema_version",1},
      {"target_sm",target.target_sm},{"kernel_id",target.kernel_id},{"quantization_id",target.quantization_id},
      {"kernel_layout_sha256",target.layout_sha256},{"scratch_bytes",layout.at("scratch_bytes")},{"alignment",layout.at("alignment")}};
  require(canonical_sha(build_identity)==target.build_id, "composition producer build identity differs");
  const auto producer = document(stage/"package-identity.json");
  require(integer(producer.at("tp_rank")) && producer.at("tp_rank") == rank && producer.at("model_id") == target.model_id &&
          producer.at("revision") == target.source_revision && producer.at("source_layout_sha256") == *target.source_layout_sha256 &&
          producer.at("source_lock_sha256") == source_sha && producer.at("source_authority") == "adopted-local-bytes" &&
          producer.at("authority_sha256") == source_sha && producer.at("kernel_layout_sha256") == target.layout_sha256 &&
          producer.at("kernel_id") == target.kernel_id && producer.at("quantization_id") == target.quantization_id &&
          producer.at("build_identity_sha256") == target.build_id, "composition producer differs");
  const Json source_receipt{{"schema_version",1},{"kind","deepseek-v41-nvfp4-source-acquisition"},
      {"model_id",target.model_id},{"revision",target.source_revision},{"payload_verified",true},
      {"source_tree","composition-lock-adopted-local"},{"source_lock_sha256",source_sha},{"files",source.at("files")}};
  require(producer.at("source_receipt_sha256")==mirage::detail::sha256_hex(source_receipt.dump(2,' ',true)+"\n") &&
          producer.at("gate_sha256").is_null(), "composition producer source receipt differs");
  const auto model = document(stage/"model/model.index.json");
  const auto& identity = model.at("identity");
  require(identity.at("tokenizer_sha256") == source.at("tokenizer_sha256") &&
          document(stage/"model/plan.json").at("identity") == identity &&
          document(stage/"activation.json").at("target") == identity &&
          document(stage/"activation.json").at("model_index_sha256") == target.package_sha256.at(rank),
          "composition native identity differs");
  if (!patched) {
    require(receipt.at("replacement").is_null() && identity.at("model_id") == target.model_id &&
            identity.at("revision") == target.source_revision && identity.at("source_layout_sha256") == *target.source_layout_sha256,
            "base-only native identity differs");
    return;
  }
  const auto& selected = recipe.at("overlay");
  fields(selected, {"kind", "model_id", "revision", "filename", "sha256"});
  require(safe_name(selected.at("model_id").get<std::string>()) &&
          safe_name(selected.at("filename").get<std::string>(), true), "composition replacement name differs");
  const auto& replacement = lock.at("replacement");
  fields(replacement, {"file", "header_sha256", "tensors", "transform"});
  const auto manifest = document(stage/"overlay-manifest.json");
  const auto manifest_sha = canonical_sha(manifest);
  const auto& patch = manifest.at("patch");
  require(selected.at("kind") == "tensor-replace" && selected.at("sha256") == target.overlay_sha256 &&
          replacement.at("file").at("sha256") == target.overlay_sha256 && patch.at("sha256") == target.overlay_sha256 &&
          patch.at("repository") == selected.at("model_id") && patch.at("revision") == selected.at("revision") &&
          patch.at("filename") == selected.at("filename") && patch.at("filename") == replacement.at("file").at("path") &&
          patch.at("bytes") == replacement.at("file").at("bytes") && patch.at("header_sha256") == replacement.at("header_sha256") &&
          replacement.at("transform") == "tp2-rowwise-column-halves-v1" &&
          manifest.at("transform").at("id") == replacement.at("transform") && manifest.at("transform").at("world_size") == 2,
          "composition replacement identity/transform differs");
  require(receipt.at("replacement") == Json{{"sha256", target.overlay_sha256}, {"transform", replacement.at("transform")}, {"manifest_sha256", manifest_sha}},
          "composition replacement receipt differs");
  const auto& base = manifest.at("base_identity");
  require(base.at("model_id") == target.model_id && base.at("revision") == target.source_revision &&
          base.at("source_layout_sha256") == *target.source_layout_sha256 && base.at("tokenizer_sha256") == source.at("tokenizer_sha256") &&
          identity.at("model_id") == selected.at("model_id") &&
          identity.at("revision") == selected.at("revision").get<std::string>() + "+native." + manifest_sha &&
          identity.at("source_layout_sha256") == canonical_sha(Json{{"base_layout", *target.source_layout_sha256}, {"patch", patch}, {"transform", manifest.at("transform")}}),
          "composition transformed identity differs");
  const auto resident = document(stage/"model/resident/index.json");
  require(patch.at("tensors").size() == replacement.at("tensors").size() && !replacement.at("tensors").empty(), "composition replacement inventory differs");
  fields(replacement.at("file"), {"path","bytes","sha256"});
  require(safe_name(replacement.at("file").at("path").get<std::string>(), true) &&
          integer(replacement.at("file").at("bytes")) && digest_string(replacement.at("header_sha256")) &&
          digest_string(selected.at("revision"),40), "composition replacement lock types differ");
  std::set<std::string> locked_names;
  std::vector<std::pair<std::uint64_t,std::uint64_t>> extents;
  std::string previous_tensor;
  Json affected = Json::array();
  for (std::size_t i = 0; i < replacement.at("tensors").size(); ++i) {
    const auto& tensor = patch.at("tensors").at(i); const auto& locked = replacement.at("tensors").at(i);
    fields(locked, {"name", "dtype", "shape", "offset", "length"});
    for (const auto* key : {"name", "dtype", "shape", "offset", "length"}) require(tensor.at(key) == locked.at(key), "composition replacement tensor differs");
    const auto tensor_name=locked.at("name").get<std::string>();
    std::smatch match;
    require(std::regex_match(tensor_name,match,std::regex("layers\\.(0|[1-9][0-9]*)\\.attn\\.wo_b\\.(weight|scale)")) &&
            std::stoul(match[1])<40 && tensor_name>previous_tensor, "composition replacement tensor name differs");
    const bool weight=match[2]=="weight";
    require(locked.at("dtype")== (weight ? "F8_E4M3" : "F8_E8M0") &&
            locked.at("shape")== (weight ? Json::array({5120,8192}) : Json::array({160,256})) &&
            std::all_of(locked.at("shape").begin(),locked.at("shape").end(),[](const auto& v){return integer(v);}) &&
            integer(locked.at("offset")) && locked.at("offset")>=8 && integer(locked.at("length")) &&
            locked.at("length")== (weight ? 41'943'040 : 40'960), "composition replacement geometry differs");
    extents.emplace_back(locked.at("offset"),locked.at("length"));
    previous_tensor=tensor_name; locked_names.insert(tensor_name);
    affected.push_back(tensor.at("name"));
    bool found = false;
    for (const auto& view : resident.at("views")) if (view.at("view_id") == "resident." + tensor.at("name").get<std::string>() + ".rank" + std::to_string(rank)) {
      require(!found && view.at("sha256") == tensor.at("rank_sha256").at(rank) &&
              view.at("sources") == Json::array({Json{{"name", tensor.at("name")}, {"shard", selected.at("filename")}, {"offset", tensor.at("offset")}, {"length", tensor.at("length")}, {"sha256", tensor.at("sha256")}}}),
              "composition replacement rank/source differs");
      found = true;
    }
    require(found, "composition replacement resident view missing");
  }
  for (const auto& name : locked_names) {
    const auto dot=name.rfind('.'); const auto paired=name.substr(0,dot)+(name.substr(dot)==".weight" ? ".scale" : ".weight");
    require(locked_names.contains(paired), "composition replacement tensor is unpaired");
  }
  std::sort(extents.begin(),extents.end());
  for (std::size_t i=1;i<extents.size();++i)
    require(extents[i-1].first+extents[i-1].second==extents[i].first, "composition replacement extents differ");
  require(extents.back().first+extents.back().second==replacement.at("file").at("bytes"), "composition replacement file extent differs");
  require(manifest.at("transform").at("affected_tensors") == affected, "composition affected inventory differs");
  const auto provenance = document(stage/"overlay-provenance.json");
  const auto verified = document(stage/"overlay-verification.json");
  require(provenance.at("tp_rank") == rank && provenance.at("manifest_sha256") == manifest_sha &&
          verified.at("tp_rank") == rank && verified.at("manifest_sha256") == manifest_sha &&
          verified.at("model_index_sha256") == target.package_sha256.at(rank) && verified.at("pack_sha256") == resident.at("pack_sha256"),
          "composition replacement provenance differs");
  // Actual payload and binding admission remains in native model activation.
}

}
