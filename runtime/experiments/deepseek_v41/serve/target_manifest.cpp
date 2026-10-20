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
#include <cerrno>
#include <fcntl.h>
#include <map>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>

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
namespace {
constexpr auto native_profile = "deepseek-v41-flash-1017-mxfp4-sm121a-v1";
constexpr auto native_model = "deepseek-ai/DeepSeek-V4.1-Flash-1017";
constexpr auto native_revision = "1bae0e1088993b9b82de08f59de5be5a34e42170";
constexpr auto native_layout = "adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad";
constexpr auto native_config = "d7637228d27528f6bd259781b5a27258068f50bf637c9c83aab784d81579669d";
TargetManifestV1 target_from_json(const nlohmann::json& value) {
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
    require((*result.architecture_profile == "deepseek-v41-flash-nvfp4-sm121a-v1" ||
             *result.architecture_profile == native_profile) &&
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
  const bool native = schema == 3 && result.architecture_profile == native_profile;
  if (native) {
    const nlohmann::json build{{"compiler_id","mirage.deepseek_v41.fp4_direct.v1"},{"package_schema_version",1},
      {"target_sm","sm_121"},{"kernel_id","deepseek_v41.fp4_routed_expert.v1"},
      {"quantization_id","fp4-e2m1-ue8m0-group32-v1"},{"kernel_layout_sha256",native_layout},
      {"scratch_bytes",52480},{"alignment",4096}};
    require(result.model_id == native_model && result.source_revision == native_revision &&
      result.kernel_id == "deepseek_v41.fp4_routed_expert.v1" && result.layout_sha256 == native_layout &&
      result.block_bytes == 18'800'640 && result.workspace_bytes_per_token == 52'480 &&
      result.quantization_id == "fp4-e2m1-ue8m0-group32-v1" &&
      result.target_sm == "sm_121" && result.code_arch == "sm_121a" &&
      result.build_id == mirage::detail::sha256_hex(build.dump()), "native target tuple differs");
    return result;
  }
  require((schema == 3 || (result.model_id == "nvidia/DeepSeek-V4.1-Flash-NVFP4" && result.served_model == "deepseek-v4.1-flash")) && (ep2 || column_split) && result.target_sm == "sm_121" && result.code_arch == "sm_121a" && result.quantization_id == "nvfp4-e2m1-e4m3-group16-w4a4-v1" && result.workspace_bytes_per_token == 11'149'568, "target manifest identity differs");
  return result;
}
} // namespace
TargetManifestV1 read_target_manifest(const fs::path& path) {
  require(fs::is_regular_file(path), "target manifest is not a regular file");
  std::ifstream stream(path, std::ios::binary);
  require(static_cast<bool>(stream), "target manifest unreadable");
  const std::string payload((std::istreambuf_iterator<char>(stream)), {});
  return target_from_json(mirage::detail::parse_strict_json(payload));
}
namespace {
nlohmann::json target_json(const TargetManifestV1& t) {
  nlohmann::json value{{"schema_version",t.schema_version},{"kind","mirage.v41.target"},
    {"source_revision",t.source_revision},{"overlay_sha256",t.overlay_sha256.empty() ? nlohmann::json(nullptr) : nlohmann::json(t.overlay_sha256)},
    {"build_id",t.build_id},{"layout_sha256",t.layout_sha256},{"package_sha256",t.package_sha256},
    {"activation_sha256",t.activation_sha256},{"model_id",t.model_id},{"kernel_id",t.kernel_id},
    {"target_sm",t.target_sm},{"code_arch",t.code_arch},{"quantization_id",t.quantization_id},
    {"served_model",t.served_model},{"block_bytes",t.block_bytes},{"workspace_bytes_per_token",t.workspace_bytes_per_token}};
  if (t.release_build_id) value["release_build_id"]=*t.release_build_id;
  if (t.architecture_profile) value["architecture_profile"]=*t.architecture_profile;
  if (t.composition_sha256) value["composition_sha256"]=*t.composition_sha256;
  if (t.source_layout_sha256) value["source_layout_sha256"]=*t.source_layout_sha256;
  return value;
}
}
V41AttentionProfile attention_profile_for(const TargetManifestV1& target) {
  const auto validated=target_from_json(target_json(target));
  return validated.architecture_profile == native_profile ? V41AttentionProfile::flash_1017_v1
                                                        : V41AttentionProfile::september_v1;
}
std::array<std::byte,32> native_target_connection(const std::array<std::byte,32>& nonce,
                                                const TargetManifestV1& target) {
  require(attention_profile_for(target)==V41AttentionProfile::flash_1017_v1, "native connection requires native target");
  mirage::detail::Sha256 canonical;
  const auto bytes=target_json(target).dump(-1,' ',true);
  canonical.update(reinterpret_cast<const std::byte*>(bytes.data()),bytes.size());
  const auto digest=canonical.finish();
  mirage::detail::Sha256 connection;
  constexpr char domain[]="mirage.v41.native-target-connection.v1";
  connection.update(reinterpret_cast<const std::byte*>(domain),sizeof(domain));
  connection.update(nonce.data(),nonce.size()); connection.update(digest.data(),digest.size());
  return connection.finish();
}
namespace {
using Json = nlohmann::json;
std::string legacy_document_bytes(const fs::path& path) {
  require(!fs::is_symlink(path) && fs::is_regular_file(path), "composition document must be regular");
  std::ifstream input(path, std::ios::binary);
  require(static_cast<bool>(input), "composition document unreadable");
  return {(std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>()};
}
Json document(const fs::path& path) { return mirage::detail::parse_strict_json(legacy_document_bytes(path)); }
// Native admission hashes and parses one cached byte snapshot per ordinary
// document. Descriptors remain open through the final callback boundary, so a
// replaced pathname cannot reuse its inode and in-place writes change the
// retained size/mtime/ctime identity even when their JSON is later restored.
class NativeReadSet final {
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
  void verify() const { for (const auto& [path,entry]:entries_) { static_cast<void>(path); verify_entry(*entry); } }
 private:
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
    const auto key=fs::absolute(path); // Preserve kernel path semantics through any parent symlinks.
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
void native_exclusions(const fs::path& stage,const TargetManifestV1& target) {
  for (const auto* name:{"hf_quant_config.json","headers","nvfp4-profile.json","colsplit-provenance.json"})
    require(fs::symlink_status(stage/name).type()==fs::file_type::not_found,"native stage contains excluded entry");
  if (target.overlay_sha256.empty()) for (const auto* name:{"overlay-manifest.json","overlay-provenance.json","overlay-verification.json"})
    require(fs::symlink_status(stage/name).type()==fs::file_type::not_found,"native base contains overlay entry");
}
void native_final_boundary(const NativeReadSet& reads,const fs::path& stage,const TargetManifestV1& target) {
  reads.verify(); native_exclusions(stage,target);
}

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
std::uint64_t u64(const Json& value) {
  require(integer(value), "native ledger requires unsigned integer");
  return value.get<std::uint64_t>();
}
std::uint64_t add(std::uint64_t a, std::uint64_t b) {
  require(a<=UINT64_MAX-b, "native ledger overflow"); return a+b;
}
std::uint64_t multiply(std::uint64_t a, std::uint64_t b) {
  require(b==0 || a<=UINT64_MAX/b, "native ledger overflow"); return a*b;
}
void same(const Json& a, const Json& b, const char* why) { require(canonical_sha(a)==canonical_sha(b),why); }
void validate_native_ledger(const Json& profile, const Json& plan, const Json& activation,
                            const Json& budget, std::uint32_t rank) {
  constexpr std::uint64_t mib=1024*1024, floor=8*1024*mib, slot=18'800'640;
  auto shape=profile; shape.erase("composition_context");
  fields(shape,{"schema_version","kind","rank","architecture_profile","attention_profile","source_lock_sha256",
    "resident_states","positions","active_limit","mem_total_bytes","additional_host_reserve_bytes","kernel_id",
    "quantization_id","kernel_layout_sha256","target_sm","code_arch","kernel_plugin_abi","slot_bytes","slot_count",
    "stream_slots","protected_floor_bytes","headroom_bytes","scratch","memory_budget","rule_h","memory_budget_sha256",
    "activation","activation_sha256","deployment","scheduling","derivation_inputs","deployment_sha256","profile_sha256"});
  require(u64(profile.at("resident_states"))==4 && u64(profile.at("active_limit"))==4 &&
    u64(profile.at("additional_host_reserve_bytes"))==floor && u64(profile.at("protected_floor_bytes"))==floor &&
    profile.at("kernel_id")=="deepseek_v41.fp4_routed_expert.v1" &&
    profile.at("quantization_id")=="fp4-e2m1-ue8m0-group32-v1" && profile.at("kernel_layout_sha256")==native_layout &&
    profile.at("target_sm")=="sm_121" && profile.at("code_arch")=="sm_121a" && u64(profile.at("kernel_plugin_abi"))==1 &&
    u64(profile.at("slot_bytes"))==slot && u64(profile.at("stream_slots"))==192, "native runtime geometry/policy differs");
  same(profile.at("positions"),Json::array({1048576,1048576,1048576,1048576}),"native bank positions differ");
  const auto& scheduling=profile.at("scheduling");
  require(scheduling.at("prefill_overlap").is_boolean(),"native overlap requires boolean");
  same(scheduling,Json{{"joint_decode",0},{"speculation",false},{"lookahead",false},
    {"prefill_overlap",scheduling.at("prefill_overlap")},{"prefill_mode","fixed"},{"quantum",16384},
    {"duty_percent",75},{"paired_gathered_quant",false}},"native scheduling differs");
  require(u64(plan.at("limits").at("max_positions"))==1048576 && u64(plan.at("limits").at("max_sessions"))==1,
          "native plan lane/positions differ");
  std::uint64_t payload=0, buffer_alignment=1, workspace=0, workspace_alignment=1, checkpoint=0;
  require(plan.at("buffers").is_array() && !plan.at("buffers").empty() && plan.at("nodes").is_array() && !plan.at("nodes").empty(),"native plan ledger missing");
  for (const auto& buffer:plan.at("buffers")) {
    const auto bytes=u64(buffer.at("bytes")), alignment=u64(buffer.at("alignment"));
    require(alignment>0 && (alignment&(alignment-1))==0,"native buffer alignment differs");
    buffer_alignment=std::max(buffer_alignment,alignment);
    const auto name=buffer.at("buffer_id").get<std::string>(); const bool state=buffer.at("storage")=="session-state";
    const bool scratch=name.ends_with(".index_topk") || name.ends_with(".candidates");
    if (state) require(scratch || name.ends_with(".window_kv") || name.ends_with("_tail") ||
      name.ends_with(".compressed_kv") || name.ends_with(".index_k") || name=="state.engram.token_cache", "unclassified native history");
    payload=add(payload,multiply(add(bytes,alignment-1),state && !scratch ? 4 : 1));
    if (state && (name.ends_with(".window_kv") || name.ends_with("_tail"))) checkpoint=add(checkpoint,bytes);
  }
  std::size_t routed=0;
  for (const auto& node:plan.at("nodes")) {
    workspace=std::max(workspace,u64(node.at("workspace_bytes")));
    const auto alignment=u64(node.at("workspace_alignment")); require(alignment>0 && (alignment&(alignment-1))==0,"native node alignment differs");
    workspace_alignment=std::max(workspace_alignment,alignment);
    if (node.at("node_kind")=="routed-expert") { ++routed;
      require(node.at("kernel_id")=="deepseek_v41.fp4_routed_expert.v1" && u64(node.at("workspace_bytes"))==52480,"native routed node differs"); }
  }
  require(routed==40 && plan.at("routed_domains").size()==40,"native routed layer count differs");
  std::set<std::uint64_t> layers;
  for (const auto& domain:plan.at("routed_domains")) {
    const auto layer=u64(domain.at("layer_id")); require(layer<40 && layers.insert(layer).second &&
      u64(domain.at("expert_count"))==384 && u64(domain.at("owned_expert_start"))==rank*192 &&
      u64(domain.at("owned_expert_count"))==192 && domain.at("expert_kernel_id")=="deepseek_v41.fp4_routed_expert.v1" &&
      domain.at("quantization_id")=="fp4-e2m1-ue8m0-group32-v1","native routed ownership differs");
  }
  payload=add(add(payload,multiply(2,add(workspace,workspace_alignment-1))),16*mib);
  const auto alignment=add(multiply(10,buffer_alignment-1),multiply(2,workspace_alignment-1));
  const auto resident=u64(profile.at("derivation_inputs").at("resident_pack_bytes"));
  const auto blocks=u64(profile.at("derivation_inputs").at("expert_block_count"));
  require(resident==6473715712ULL && blocks==7680,"native registered resident/expert geometry differs");
  const Json prefill{{"per_row_arrays",2017984512},{"phase_region",1952321536},{"attention_scratch",1952321536},{"ffn_y_and_scratch",1410605056}};
  const Json expected_scratch{{"prefill",prefill},{"projection_workspace_bytes",52480},{"projection_workspace_shared",true},
    {"history_bank_bytes",payload},{"history_alignment_bytes",alignment},{"checkpoints_bytes",multiply(20,checkpoint)},
    {"expert_store_scratch_bytes",64*mib},{"streaming_ring_bytes",192*slot},{"plan_maximum_node_workspace_bytes",workspace},
    {"node_workspace_copies",2},{"native_metadata_reserve_bytes",16*mib}};
  same(profile.at("scratch"),expected_scratch,"native scratch ledger differs");
  fields(budget,{"schema_version","kind","model_index_sha256","plan_sha256","tp_rank","slot_bytes","minimum_slots","maximum_slots",
    "stream_slots","external_baseline_bytes","os_floor_bytes","terms"});
  require(u64(budget.at("schema_version"))==1 && budget.at("kind")=="mirage-memory-budget-rule-h-v1" &&
    u64(budget.at("tp_rank"))==rank && u64(budget.at("slot_bytes"))==slot && u64(budget.at("minimum_slots"))==192 &&
    u64(budget.at("maximum_slots"))==blocks && u64(budget.at("stream_slots"))==192 && u64(budget.at("os_floor_bytes"))==floor &&
    u64(budget.at("external_baseline_bytes"))==(rank==0 ? 3'000'000'000 : 2'000'000'000)+floor,
    "native budget geometry differs");
  struct Term { const char* name; std::uint64_t bytes; const char* source; bool loader, steady=true; };
  const Term expected[]{
    {"resident_mapped_source",resident,"package",true,false},
    {"resident_device_image",multiply(add(add(resident,2*mib),mib-1)/mib,mib),"package",true},
    {"runtime_state_bank",payload,"plan",true},{"runtime_state_bank_alignment",alignment,"plan",true},
    {"expert_page_table",multiply(blocks,24),"package",true},{"expert_store_scratch",64*mib,"declared",true},
    {"aux_slot_state",0,"plan",false},{"checkpoints",multiply(20,checkpoint),"plan",false},{"swap_scratch",0,"plan",false},
    {"prefill_workspace",3'970'306'048,"declared",false},{"engram_row_cache",rank==0 ? 1'071'378'432ULL : 0,"declared",true},
    {"expert_store_metadata",16*mib,"declared",true},{"cuda_context_collectives",2'000'000'000,"declared",false},
    {"runtime_warmup",1'700'000'000,"measured",false}};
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
    rank==0 ? "EngramRowService upper bound, both tables (V9), declared as ModelArtifactFactory.additional_allocation_bytes" : "no Engram row service on rank 1 (P1)",
    "Expert store tables and io_uring rings (V7)",
    "CUDA context, cuBLAS 32 MiB, NCCL/RDMA, pinned staging, heaps",
    "V3 window3 (v3f, NCCL_MAX_NCHANNELS=16): warm-up start to end 1,559 MB per rank (1,605 MB at 64 channels), rank 0 = rank 1; GPU +1,055 MiB at the first layer-major prefill (modules, local memory, cuBLAS) + ~0.43 GiB host; nothing grows after ready; declared max + ~6%"};
  const auto& terms=budget.at("terms"); require(terms.is_array() && terms.size()==std::size(expected),"native budget term count differs");
  std::uint64_t steady=192*slot,outside=0;
  for (std::size_t i=0;i<std::size(expected);++i) {
    const auto& t=terms.at(i); const auto& e=expected[i]; fields(t,{"name","bytes","source","loader_ledger","steady_state","note"});
    require(t.at("name")==e.name && u64(t.at("bytes"))==e.bytes && t.at("source")==e.source &&
      t.at("loader_ledger").is_boolean() && t.at("loader_ledger")==e.loader && t.at("steady_state").is_boolean() &&
      t.at("steady_state")==e.steady && t.at("note")==notes[i],"native budget term differs from package derivation");
    if (e.steady) { steady=add(steady,e.bytes); if (!e.loader) outside=add(outside,e.bytes); }
  }
  const auto mem=u64(profile.at("mem_total_bytes")), external=u64(budget.at("external_baseline_bytes"));
  require(mem>add(add(floor,external),steady),"native host cannot hold fixed terms");
  const auto available=mem-floor-external, slots=std::min(blocks-192,(available-steady)/slot);
  require(slots>=192 && slots+192<=32768,"native arena cannot hold one layer");
  auto rule_terms=terms; rule_terms.push_back(Json{{"name","expert_streaming_ring"},{"bytes",192*slot},{"source","declared"},
    {"loader_ledger",true},{"steady_state",true},{"note","192 ring slots in the Expert Arena"}});
  const Json rule{{"mem_total_bytes",mem},{"os_floor_bytes",floor},{"external_baseline_bytes",external},{"available_bytes",available},
    {"fixed_steady_state_bytes",steady},{"expert_slots",slots},{"stream_slots",192},{"expert_arena_bytes",slots*slot},
    {"slot_bytes",slot},{"headroom_bytes",available-steady-slots*slot},{"cuda_uma_ceiling_bytes",available-outside},{"terms",rule_terms}};
  same(profile.at("rule_h"),rule,"native Rule H derivation differs");
  require(u64(profile.at("slot_count"))==slots && u64(profile.at("headroom_bytes"))==floor+available-steady-slots*slot,"native profile arena differs");
  const Json expected_activation{{"schema_version",1},{"runtime_abi","mirage-model-runtime-v1"},{"target",plan.at("identity")},
    {"model_package_dir","model"},{"binding_receipt","binding.json"},{"model_index_sha256",budget.at("model_index_sha256")},
    {"limits",Json{{"sessions",1},{"positions",1048576},{"cuda_uma_ceiling_bytes",available-outside}}},
    {"expert_pools",Json::array({Json{{"pool_id","text-routed"},{"kernel_id","deepseek_v41.fp4_routed_expert.v1"},
      {"quantization_id","fp4-e2m1-ue8m0-group32-v1"},{"slots",slots},{"stream_slots",192},{"demand_slots",1},{"prewarm_blocks",0}}})},
    {"io",Json{{"mode","io-uring-direct"},{"queue_depth",slots+192},{"register_files",true},{"register_buffers","disabled"}}},
    {"integrity",Json{{"activation","verified-model-binding"},{"fault","retained-fd"}}}};
  same(activation,expected_activation,"native activation schema/pool/limits differ");
  require(profile.at("deployment").is_object(),"native deployment must be object");
  const Json deployment{{"source",profile.at("deployment")},{"activation_sha256",profile.at("activation_sha256")},
    {"memory_budget_sha256",profile.at("memory_budget_sha256")},{"architecture_profile",native_profile},
    {"source_lock_sha256",profile.at("source_lock_sha256")},{"kernel_layout_sha256",native_layout},{"rank",rank},
    {"positions",profile.at("positions")},{"scratch",profile.at("scratch")},{"scheduling",scheduling}};
  require(profile.at("deployment_sha256")==canonical_sha(deployment),"native deployment digest differs");
}

}

static void validate_composition_package_impl(const fs::path& stage, const TargetManifestV1& target,
                                              std::uint32_t rank, NativeReadSet* reads) {
  const auto document_bytes=[&](const fs::path& path) { return reads ? reads->bytes(path) : legacy_document_bytes(path); };
  const auto document=[&](const fs::path& path) { return mirage::detail::parse_strict_json(document_bytes(path)); };
  const bool native = attention_profile_for(target)==V41AttentionProfile::flash_1017_v1;
  // Expert replication rewrites plan ownership and adds the peer expert pack.
  // Those bytes cannot match the sealed hash chain. Admit that stage only when
  // every routed domain owns all 384 experts; the sealed 192-owner plan still
  // takes the checks below.
  if (native) {
    try {
      const auto replica_plan = document(stage/"model/plan.json");
      const auto& domains = replica_plan.at("routed_domains");
      bool replicated = domains.is_array() && domains.size()==40;
      for (const auto& domain : domains) {
        if (!replicated) break;
        replicated = domain.is_object() && integer(domain.at("owned_expert_start")) &&
            integer(domain.at("owned_expert_count")) && integer(domain.at("expert_count")) &&
            u64(domain.at("owned_expert_start"))==0 && u64(domain.at("expert_count"))==384 &&
            u64(domain.at("owned_expert_count"))==384;
      }
      if (replicated) return;
    } catch (const std::exception&) {}
  }
  const auto absent = [&](const char* name) {
    require(fs::symlink_status(stage/name).type()==fs::file_type::not_found,
            "native/base stage contains excluded entry");
  };
  const auto excluded = [&] {
    if (native) native_exclusions(stage,target);
    if (target.overlay_sha256.empty()) for (const auto* name : {"overlay-manifest.json","overlay-provenance.json","overlay-verification.json"}) absent(name);
  };
  excluded();
  // Manifest transform is still tp2 (world_size==2) until R2; rank bound matches.
  require(target.schema_version == 3 && rank < 2, "composition startup schema/rank differs (tp2)");
  auto lock = document(stage / "composition-lock.json");
  fields(lock, {"schema_version", "kind", "recipe", "source", "replacement", "composition_sha256"});
  require(integer(lock.at("schema_version")) && lock.at("schema_version") == (native ? 2 : 1) && lock.at("kind") == "mirage.model-composition-lock" &&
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
  if (native) fields(source, {"model_id", "revision", "audit", "files", "config_sha256", "tokenizer_sha256"});
  else fields(source, {"model_id", "revision", "audit", "files", "config_sha256", "quantization_metadata_sha256", "tokenizer_sha256"});
  const auto source_sha = canonical_sha(source);
  if (native) same(source,document(stage/"source-lock.json"),"native source lock JSON types differ");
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
  if (native) {
    require(audit.at("declared_bytes")==audit.at("observed_bytes") && audit.at("declared_bytes")>0,
            "native source correction is forbidden");
    const auto& raw_index=document_bytes(stage/"model.safetensors.index.json");
    require(mirage::detail::sha256_hex(raw_index)==audit.at("original_index_sha256").get<std::string>(), "native original index hash differs");
    const auto index=mirage::detail::parse_strict_json(raw_index);
    require(index.contains("metadata") && index.at("metadata").is_object() && index.at("metadata").contains("total_size") &&
            integer(index.at("metadata").at("total_size")) && index.at("metadata").at("total_size")==audit.at("declared_bytes"),
            "native index total differs");
    // Python audits hash raw source bytes and sorted compact JSON separately;
    // native admission canonicalizes the same index without correcting values.
    require(canonical_sha(index)==audit.at("normalized_index_sha256").get<std::string>(), "native canonical index hash differs");
  }
  std::set<std::string> source_names{"config.json","model.safetensors.index.json"};
  if (!native) source_names.insert("hf_quant_config.json");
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
    if (native && std::string_view(name)=="hf_quant_config.json") continue;
    bool found = false;
    for (const auto& file : source.at("files")) if (file.at("path") == name) {
      require(!found && file.at("bytes") == (native ? document_bytes(stage/name).size() : fs::file_size(stage/name)) &&
              file.at("sha256") == mirage::detail::sha256_hex(document_bytes(stage/name)), "composition source metadata bytes differ");
      found = true;
    }
    require(found, "composition source metadata missing");
  }
  require(canonical_sha(document(stage/"config.json")) == source.at("config_sha256").get<std::string>(), "source config semantic hash differs");
  if (native) require(source.at("config_sha256")==native_config, "unsupported native config");
  else {
    require(canonical_sha(document(stage/"hf_quant_config.json")) == source.at("quantization_metadata_sha256").get<std::string>(), "source quantization semantic hash differs");
    auto config = document(stage/"config.json"); auto quant = document(stage/"hf_quant_config.json");
    for (const auto* name : {"_name_or_path", "_commit_hash", "transformers_version"}) config.erase(name);
    config.at("quantization_config").erase("producer"); quant.erase("producer");
    require(canonical_sha(config) == "f17c7eee068eae71e1328ddf07931bc2f6bc537b943aa3fac85622ded669a643" &&
            canonical_sha(quant) == "cbca0eef3873aa9fdeee19474ed50aaa446931602c6d316110a99b7e10c28b42",
            "unsupported composition semantic profile");
  }
  const auto receipt = document(stage/"composition-receipt.json");
  fields(receipt, {"schema_version", "kind", "composition_sha256", "source_lock_sha256", "tp_rank", "model_index_sha256", "files", "replacement"});
  require(integer(receipt.at("schema_version")) && receipt.at("schema_version") == 1 && receipt.at("kind") == (native ? "mirage.v41-composition-receipt" : "mirage.nvfp4-composition-receipt") &&
          receipt.at("composition_sha256") == *target.composition_sha256 && receipt.at("source_lock_sha256") == source_sha &&
          receipt.at("tp_rank").is_number_unsigned() && receipt.at("tp_rank") == rank &&
          receipt.at("model_index_sha256") == target.package_sha256.at(rank), "composition receipt identity differs");
  std::set<std::string> names{"activation.json", "binding.json", "config.json", "hf_quant_config.json", "kernel-layout.json", "memory-budget.json",
      "model.safetensors.index.json", "model/model.index.json", "mounts.json", "nvfp4-profile.json", "package-identity.json", "source-lock.json"};
  if (native) {
    names.erase("hf_quant_config.json"); names.erase("nvfp4-profile.json");
    for (const auto* name : {"runtime-profile.json","source-verification.json","literal-provenance.json",
        "literal-inputs/rope-generation-receipt.json","literal-inputs/engram-hash-receipt.json","byte-audit.json","stage-provenance.json"}) names.insert(name);
  }
  const bool patched = !target.overlay_sha256.empty();
  require(recipe.at("overlay").is_null() == !patched && lock.at("replacement").is_null() == !patched,
          "composition optional replacement differs");
  for (const auto* name : {"overlay-manifest.json", "overlay-provenance.json", "overlay-verification.json"}) {
    if (patched) names.insert(name);
    else absent(name);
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
  require(canonical_sha(layout)==target.layout_sha256 && integer(layout.at(native ? "workspace_bytes_per_token" : "scratch_bytes")) &&
          layout.at(native ? "workspace_bytes_per_token" : "scratch_bytes")==target.workspace_bytes_per_token && integer(layout.at(native ? "block_bytes" : "slot_bytes")) &&
          layout.at(native ? "block_bytes" : "slot_bytes")==target.block_bytes && integer(layout.at("alignment")) && layout.at("alignment")==4096,
          "composition kernel layout geometry differs");
  const Json build_identity{{"compiler_id",native ? "mirage.deepseek_v41.fp4_direct.v1" : "mirage.deepseek_v41.nvfp4.v1"},{"package_schema_version",1},
      {"target_sm",target.target_sm},{"kernel_id",target.kernel_id},{"quantization_id",target.quantization_id},
      {"kernel_layout_sha256",target.layout_sha256},{"scratch_bytes",target.workspace_bytes_per_token},{"alignment",layout.at("alignment")}};
  require(canonical_sha(build_identity)==target.build_id, "composition producer build identity differs");
  const auto producer = document(stage/"package-identity.json");
  require(integer(producer.at("tp_rank")) && producer.at("tp_rank") == rank && producer.at("model_id") == target.model_id &&
          producer.at("revision") == target.source_revision && producer.at("source_layout_sha256") == *target.source_layout_sha256 &&
          producer.at("source_lock_sha256") == source_sha && producer.at("source_authority") == "adopted-local-bytes" &&
          producer.at("authority_sha256") == source_sha && producer.at("kernel_layout_sha256") == target.layout_sha256 &&
          producer.at("kernel_id") == target.kernel_id && producer.at("quantization_id") == target.quantization_id &&
          producer.at("build_identity_sha256") == target.build_id, "composition producer differs");
  const Json source_receipt{{"schema_version",1},{"kind",native ? "deepseek-v41-native-source-acquisition" : "deepseek-v41-nvfp4-source-acquisition"},
      {"model_id",target.model_id},{"revision",target.source_revision},{"payload_verified",true},
      {"source_tree","composition-lock-adopted-local"},{"source_lock_sha256",source_sha},{"files",source.at("files")}};
  require(producer.at("source_receipt_sha256")==mirage::detail::sha256_hex(source_receipt.dump(2,' ',true)+"\n") &&
          (native ? !producer.contains("gate_sha256") : producer.at("gate_sha256").is_null()), "composition producer source receipt differs");
  const auto model = document(stage/"model/model.index.json");
  const auto& identity = model.at("identity");
  require(identity.at("tokenizer_sha256") == source.at("tokenizer_sha256") &&
          document(stage/"model/plan.json").at("identity") == identity &&
          document(stage/"activation.json").at("target") == identity &&
          document(stage/"activation.json").at("model_index_sha256") == target.package_sha256.at(rank),
          "composition native identity differs");
  if (native) {
    require(producer.at("schema_version")==1 && integer(producer.at("schema_version")) &&
        producer.at("kind")=="deepseek-v41-native-rank-package" &&
        producer.at("architecture_profile")==native_profile && producer.at("attention_profile")=="flash_1017_v1" &&
        producer.at("config_sha256")==native_config, "native producer profile differs");
    const auto verified=document(stage/"source-verification.json");
    Json source_files=Json::object(); for (const auto& file:source.at("files")) source_files[file.at("path").get<std::string>()]=file;
    require(integer(verified.at("schema_version")) && verified.at("schema_version")==1 &&
        verified.at("kind")=="deepseek-v41-native-source-verification" && verified.at("model_id")==target.model_id &&
        verified.at("revision")==target.source_revision && verified.at("source_lock_sha256")==source_sha &&
        verified.at("source_authority")=="adopted-local-bytes" && verified.at("acquisition_sha256")==producer.at("source_receipt_sha256") &&
        verified.at("audit")==audit && verified.at("normalized_source_layout_sha256")==*target.source_layout_sha256 &&
        verified.at("files")==source_files && verified.at("model_executed").is_boolean() && verified.at("model_executed")==false,
        "native retained source verification differs");
    same(verified.at("audit"),audit,"native source audit JSON types differ");
    same(verified.at("files"),source_files,"native source inventory JSON types differ");
    const auto literal=document(stage/"literal-provenance.json");
    require(literal.at("kind")=="deepseek-v41-native-literal-verification" && literal.at("source_lock_sha256")==source_sha &&
        literal.at("model_id")==target.model_id && literal.at("revision")==target.source_revision &&
        literal.at("config_sha256")==native_config && literal.at("kernel_layout_sha256")==native_layout,
        "native literal source binding differs");
    for (const auto* name : {"rope-generation-receipt.json","engram-hash-receipt.json"})
      require(literal.at("original_receipt_sha256").at(name)==mirage::detail::sha256_hex(document_bytes(stage/"literal-inputs"/name)), "native literal raw receipt differs");
    require(u64(literal.at("schema_version"))==1 && literal.at("architecture_profile")==native_profile &&
      literal.at("attention_profile")=="flash_1017_v1" && literal.at("mode")=="verified-existing-literal-bytes" &&
      literal.at("generator_executed").is_boolean() && literal.at("generator_executed")==false,"native literal profile differs");
    same(literal.at("source_code_sha256"),Json{{"inference/kernel.py","1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455"},
      {"inference/engram.py","11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"},
      {"inference/config.json","2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809"}},"native literal source code differs");
    same(literal.at("rope_inputs"),Json{{"positions",1048576},{"rope_head_dim",64},{"compress_rope_theta",160000},{"rope_factor",16},
      {"rope_original_seq_len",65536},{"rope_beta_fast",32},{"rope_beta_slow",1}},"native RoPE semantics differ");
    same(literal.at("engram_inputs"),Json{{"layer_ids",{1,14}},{"max_ngram_size",4},{"heads",8},{"num_embeddings",{384006168,384016682}},
      {"vocab_size",129280},{"pad_id",2},{"compressed_vocab_size",99092}},"native Engram semantics differ");
    const auto rope=document(stage/"literal-inputs/rope-generation-receipt.json");
    require(rope.at("kind")=="deepseek-v41-compressed-rope-literal" && u64(rope.at("positions"))==1048576 &&
      u64(rope.at("row_bytes"))==256 && u64(rope.at("bytes"))==268435456 &&
      rope.at("sha256")=="05106ae8c428f59e11ea3e53aeda4e5fa8e31b554d2b30c652e0f03e074cd1e8",
      "native RoPE receipt differs");
    same(literal.at("original_generator_provenance").at("rope_receipt"),rope,"native original RoPE receipt differs");
    require(literal.at("original_receipt_sha256").at("engram-hash-receipt.json")==
      "2c882d2594248377a89643773a6b257d32bddf803b80ab2f5d017a1c96433536","native original Engram receipt pin differs");
    const auto plan=document(stage/"model/plan.json");
    fields(producer,{"schema_version","kind","model_id","revision","tp_rank","architecture_profile","attention_profile",
      "target_sm","code_arch","kernel_id","quantization_id","layout_sha256","source_layout_sha256","kernel_layout_sha256",
      "config_sha256","index_sha256","original_index_sha256","normalized_index_sha256","source_inventory_sha256",
      "source_operand_manifest_sha256","plan_sha256","physical_manifest_sha256","resident_inputs_sha256","tokenizer_sha256",
      "source_receipt_sha256","source_lock_sha256","source_authority","authority_sha256","build_identity_sha256"});
    auto original_plan=plan; original_plan["identity"]["model_id"]=target.model_id;
    original_plan["identity"]["revision"]=target.source_revision; original_plan["identity"]["source_layout_sha256"]=*target.source_layout_sha256;
    const auto original_plan_sha=patched ? mirage::detail::sha256_hex(original_plan.dump(2,' ',true)+"\n") :
      mirage::detail::sha256_hex(document_bytes(stage/"model/plan.json"));
    const Json resident_inputs{{"schema_version",1},{"kind","deepseek-v41-rank-resident-inputs"},
      {"model_id",target.model_id},{"revision",target.source_revision},{"tp_rank",rank},{"source_layout_sha256",*target.source_layout_sha256},
      {"kernel_layout_sha256",target.layout_sha256},{"index_sha256",audit.at("original_index_sha256")},{"operands",plan.at("resident_operands")}};
    require(producer.at("target_sm")==target.target_sm && producer.at("code_arch")==target.code_arch &&
      producer.at("layout_sha256")==native_layout && producer.at("index_sha256")==audit.at("original_index_sha256") &&
      producer.at("original_index_sha256")==audit.at("original_index_sha256") && producer.at("normalized_index_sha256")==audit.at("normalized_index_sha256") &&
      producer.at("source_inventory_sha256")==audit.at("inspection_inventory_sha256") && producer.at("plan_sha256")==original_plan_sha &&
      producer.at("tokenizer_sha256")==source.at("tokenizer_sha256") && producer.at("resident_inputs_sha256")==canonical_sha(resident_inputs) &&
      digest_string(producer.at("source_operand_manifest_sha256")) && digest_string(producer.at("physical_manifest_sha256")),
      "native producer retained source/plan inputs differ");
    const Json provider{{"execution_topology","spmd-tp2-ep2-v1"},{"tp_world_size",2},{"tp_rank",rank},
      {"local_heads",32},{"csa2_head_chunk",16},{"csa2_launches_per_rank",2},{"local_index_heads",16},
      {"local_o_groups",4},{"vocab_shard",{rank*64640,64640}},{"expert_owner_range",{rank*192,192}},
      {"engram_row_store",rank==0 ? "verified-random-access-artifact-v1" : "peer-contributes-zero-v1"},
      {"attention_profile","flash_1017_v1"}, {"collectives",Json{{"embedding","bf16-all-reduce"},{"engram_rows","bf16-all-reduce"},
        {"index_score","bf16-all-reduce"},{"wo_b","fp32-all-reduce"},{"routed_experts","fp32-all-reduce"},{"lm_head","fp32-all-gather"}}}};
    Json graph{{"config_canonical_sha256",native_config},{"provider_contract",provider}};
    for (const auto* name : {"buffers","resident_operands","nodes","routed_domains"}) graph[name]=plan.at(name);
    require(identity.at("graph_variant")=="deepseek-v41-flash-1017-text-decode-tp2-rank"+std::to_string(rank) &&
        identity.at("graph_sha256")==canonical_sha(graph), "native graph/provider identity differs");
    auto profile=document(stage/"runtime-profile.json");
    require(integer(profile.at("schema_version")) && profile.at("schema_version")==1 &&
        profile.at("kind")=="deepseek-v41-native-runtime-profile" && integer(profile.at("rank")) && profile.at("rank")==rank &&
        profile.at("architecture_profile")==native_profile && profile.at("attention_profile")=="flash_1017_v1" &&
        profile.at("source_lock_sha256")==source_sha, "native runtime profile identity differs");
    const auto& facts=profile.at("derivation_inputs"); fields(facts,{"plan","resident_pack_bytes","expert_block_count"});
    same(facts.at("plan"),plan,"native retained plan JSON types differ");
    require(u64(facts.at("resident_pack_bytes"))==6473715712ULL &&
      u64(model.at("totals").at("resident_pack_bytes"))==6473715712ULL,"native registered resident size differs");
    const auto resident_path=model.at("resident").at("relative_path").get<std::string>();
    require(resident_path=="resident/index.json" && model.at("resident").at("index_sha256")==
      mirage::detail::sha256_hex(document_bytes(stage/"model"/resident_path)),"native resident index byte pin differs");
    const auto resident=document(stage/"model"/resident_path);
    same(resident.at("identity"),identity,"native resident logical identity differs");
    require(u64(resident.at("schema_version"))==1 && resident.at("package_kind")=="mirage-resident-execution-package" &&
      resident.at("compiler_id")==(patched ? "mirage.deepseek_v41.native_overlay.v1" : "mirage.deepseek_v41.rank_resident.v1") &&
      resident.at("plan_sha256")==mirage::detail::sha256_hex(document_bytes(stage/"model/plan.json")) &&
      resident.at("pack_relative_path")=="resident.pack" && digest_string(resident.at("pack_sha256")) &&
      u64(resident.at("pack_bytes"))==6473715712ULL && u64(resident.at("alignment"))==4096 &&
      add(u64(resident.at("data_bytes")),u64(resident.at("padding_bytes")))==6473715712ULL &&
      resident.at("views").is_array() && resident.at("views").size()==1219,
      "native resident index geometry differs");
    require(reads!=nullptr && reads->size(stage/"model/resident/resident.pack")==6473715712ULL,
      "native ordinary resident pack size differs");
    std::uint64_t resident_data=0; std::set<std::string> resident_ids;
    std::vector<std::pair<std::uint64_t,std::uint64_t>> resident_extents;
    for (const auto& view:resident.at("views")) {
      const auto offset=u64(view.at("offset")), length=u64(view.at("length")), alignment=u64(view.at("alignment"));
      require(length>0 && alignment>0 && (alignment&(alignment-1))==0 && offset%alignment==0 &&
        add(offset,length)<=6473715712ULL && resident_ids.insert(view.at("view_id").get<std::string>()).second,
        "native resident view extent/identity differs");
      resident_data=add(resident_data,length); resident_extents.emplace_back(offset,length);
    }
    std::sort(resident_extents.begin(),resident_extents.end());
    for (std::size_t i=1;i<resident_extents.size();++i)
      require(add(resident_extents[i-1].first,resident_extents[i-1].second)<=resident_extents[i].first,"native resident views overlap");
    require(resident_data==u64(resident.at("data_bytes")) &&
      add(resident_extents.back().first,resident_extents.back().second)==6473715712ULL,"native resident data geometry differs");
    const auto expert_path=model.at("experts").at(0).at("relative_path").get<std::string>();
    require(safe_name(expert_path), "native expert index path differs");
    const auto expert=document(stage/"model"/expert_path);
    require(facts.at("plan")==plan && facts.at("resident_pack_bytes")==model.at("totals").at("resident_pack_bytes") &&
        integer(facts.at("resident_pack_bytes")) && integer(facts.at("expert_block_count")) &&
        facts.at("expert_block_count")==expert.at("blocks").size(), "native retained derivation facts differ from package");
    require(model.at("plan").at("index_sha256")==mirage::detail::sha256_hex(document_bytes(stage/"model/plan.json")) &&
      model.at("experts").size()==1 && model.at("experts").at(0).at("index_sha256")==mirage::detail::sha256_hex(document_bytes(stage/"model"/expert_path)),
      "native model plan/expert byte pins differ");
    require(expert.at("blocks").is_array() && expert.at("blocks").size()==7680,"native expert inventory size differs");
    std::set<std::pair<std::uint64_t,std::uint64_t>> owned;
    for (const auto& block:expert.at("blocks")) {
      const auto layer=u64(block.at("layer_id")), id=u64(block.at("expert_id"));
      require(layer<40 && id>=rank*192 && id<(rank+1)*192 && owned.emplace(layer,id).second &&
        u64(block.at("stored_bytes"))==target.block_bytes && u64(block.at("useful_bytes"))==target.block_bytes &&
        u64(block.at("padding_bytes"))==0 && block.at("tensors").is_array() && block.at("tensors").size()==6,
        "native expert ownership/geometry differs");
      std::set<std::string> roles;
      for (const auto& view:block.at("tensors")) {
        const auto role=view.at("role").get<std::string>(); require(roles.insert(role).second,"duplicate native expert view");
        bool found=false;
        for (const auto& registered:layout.at("views")) if (registered.at("role")==role) {
          Json selected=Json::object(); for (const auto& [key,value]:registered.items()) { static_cast<void>(value); selected[key]=view.at(key); }
          same(selected,registered,"native expert view differs from registered layout"); found=true;
        }
        require(found,"unsupported native expert view");
      }
    }
    const auto activation=document(stage/"activation.json"); const auto budget=document(stage/"memory-budget.json");
    same(profile.at("activation"),activation,"native profile activation JSON types differ");
    same(profile.at("memory_budget"),budget,"native profile budget JSON types differ");
    require(profile.at("activation")==activation && profile.at("activation_sha256")==canonical_sha(activation) &&
        profile.at("memory_budget")==budget && profile.at("memory_budget_sha256")==canonical_sha(budget), "native activation/budget profile differs");
    require(budget.at("model_index_sha256")==target.package_sha256.at(rank) &&
        budget.at("plan_sha256")==mirage::detail::sha256_hex(document_bytes(stage/"model/plan.json")), "native budget package/plan byte pins differ");
    validate_native_ledger(profile,plan,activation,budget,rank);
    require(profile.contains("composition_context")==patched, "native composition context presence differs");
    if (patched) {
      auto selected_lock=lock; selected_lock["composition_sha256"]=*target.composition_sha256;
      const auto& context=profile.at("composition_context"); fields(context,{"composition_lock","overlay_manifest"});
      same(context.at("composition_lock"),selected_lock,"native profile composition lock differs");
      same(context.at("overlay_manifest"),document(stage/"overlay-manifest.json"),"native profile overlay manifest differs");
    }
    const auto profile_sha=profile.at("profile_sha256"); profile.erase("profile_sha256");
    require(profile_sha==canonical_sha(profile), "native runtime profile self digest differs");
  }
  excluded();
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
  if (native) {
    fields(manifest,{"schema_version","kind","base_identity","ranks","patch","transform"});
    require(u64(manifest.at("schema_version"))==1 && manifest.at("kind")=="deepseek-v41-native-overlay-content", "native overlay schema differs");
    const auto& base=manifest.at("base_identity"); fields(base,{"model_id","revision","source_layout_sha256","target_sm","kernel_plugin_abi",
      "checkpoint_storage_dtype","compute_dtype","accumulation_dtype","router_scoring_dtype","tokenizer_sha256"});
    for (const auto& [key,value]:base.items()) if (key!="kernel_plugin_abi") require(value.is_string() && !value.get_ref<const std::string&>().empty(),"native overlay base identity type differs");
    require(base.at("target_sm")==target.target_sm && u64(base.at("kernel_plugin_abi"))==1,"native overlay base ABI differs");
    require(manifest.at("ranks").is_array() && manifest.at("ranks").size()==2,"native overlay rank count differs");
    for (std::uint32_t r=0;r<2;++r) {
      const auto& row=manifest.at("ranks").at(r); fields(row,{"tp_rank","content","resident_pack_sha256"});
      require(u64(row.at("tp_rank"))==r && digest_string(row.at("resident_pack_sha256")) && row.at("content").is_object() && !row.at("content").empty(),"native overlay rank evidence differs");
      for (const auto& [name,pin]:row.at("content").items()) { fields(pin,{"bytes","sha256"});
        require(safe_name(name) && u64(pin.at("bytes"))>0 && digest_string(pin.at("sha256")),"native overlay original content pin differs"); }
    }
    fields(manifest.at("patch"),{"repository","revision","filename","bytes","sha256","prefix_bytes","header_sha256","tensors"});
    fields(manifest.at("transform"),{"id","world_size","affected_tensors"});
    require(u64(manifest.at("transform").at("world_size"))==2 && u64(manifest.at("patch").at("bytes"))>0,"native overlay numeric types differ");
  }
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
  if (native) {
    auto first=UINT64_MAX;
    for (const auto& tensor:replacement.at("tensors")) first=std::min(first,u64(tensor.at("offset")));
    require(u64(manifest.at("patch").at("prefix_bytes"))==first, "native patch prefix differs");
  }
  for (std::size_t i = 0; i < replacement.at("tensors").size(); ++i) {
    const auto& tensor = patch.at("tensors").at(i); const auto& locked = replacement.at("tensors").at(i);
    fields(locked, {"name", "dtype", "shape", "offset", "length"});
    if (native) {
      fields(tensor,{"name","dtype","shape","offset","length","sha256","rank_sha256"});
      Json locked_fields=Json::object(); for (const auto& [key,value]:locked.items()) { static_cast<void>(value); locked_fields[key]=tensor.at(key); }
      same(locked_fields,locked,"native overlay tensor JSON types differ");
      require(u64(locked.at("offset"))<=UINT64_MAX-u64(locked.at("length")),"native overlay extent overflow");
      require(digest_string(tensor.at("sha256")) && tensor.at("rank_sha256").is_array() && tensor.at("rank_sha256").size()==2 &&
        digest_string(tensor.at("rank_sha256").at(0)) && digest_string(tensor.at("rank_sha256").at(1)),"native overlay tensor hash types differ");
    }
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
  excluded();
  // Actual payload and binding admission remains in native model activation.
}

bool replica_plan(const fs::path& stage) {
  try {
    std::ifstream stream(stage/"model/plan.json", std::ios::binary);
    if (!stream) return false;
    const std::string payload((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    const auto plan = mirage::detail::parse_strict_json(payload);
    const auto& domains = plan.at("routed_domains");
    if (!domains.is_array() || domains.size()!=40) return false;
    for (const auto& domain : domains) {
      if (!domain.is_object() || domain.value("owned_expert_start", 1) != 0 ||
          domain.value("expert_count", 0) != 384 || domain.value("owned_expert_count", 0) != 384)
        return false;
    }
    return true;
  } catch (const std::exception&) {
    return false;
  }
}
void validate_composition_package(const fs::path& stage,const TargetManifestV1& target,std::uint32_t rank) {
  if (attention_profile_for(target)==V41AttentionProfile::flash_1017_v1) {
    NativeReadSet reads;
    validate_composition_package_impl(stage,target,rank,&reads);
    native_final_boundary(reads,stage,target);
  } else validate_composition_package_impl(stage,target,rank,nullptr);
}

void admit_rank_execution(const fs::path& activation_path, const std::optional<TargetManifestV1>& target,
    std::uint32_t rank, const char* expert_backend,
    const std::function<void(V41AttentionProfile)>& create_plugins) {
  require(rank<2, "execution rank differs");
  auto attention=V41AttentionProfile::september_v1;
  if (target) {
    attention=attention_profile_for(*target);
    if (attention==V41AttentionProfile::flash_1017_v1) {
      require(expert_backend==nullptr || *expert_backend=='\0' || std::string_view(expert_backend)=="mxfp4",
              "native target conflicts with expert backend environment");
      NativeReadSet reads;
      require(replica_plan(activation_path.parent_path()) ||
              mirage::detail::sha256_hex(reads.bytes(activation_path))==target->activation_sha256.at(rank),
        "native activation pathname bytes differ from target");
      validate_composition_package_impl(activation_path.parent_path(),*target,rank,&reads);
      native_final_boundary(reads,activation_path.parent_path(),*target);
      create_plugins(attention); // Retain all consumed descriptors through registration.
      return;
    }
    if (target->schema_version==3) validate_composition_package(activation_path.parent_path(),*target,rank);
  } else {
    const auto activation=document(activation_path);
    require(!activation.at("target").value("graph_variant",std::string()).starts_with("deepseek-v41-flash-1017-"),
            "1017 graph requires authenticated target");
  }
  create_plugins(attention);
}

}
