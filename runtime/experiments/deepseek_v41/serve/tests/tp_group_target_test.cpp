// TP4 group target and per-rank admission (tp_group_target.hpp): a synthetic
// four-rank group in the shape of module M2's TP4 rank packages
// (build_package.py tp4-* phases, deepseek_v41_tp_profile.py), admitted
// end to end, then one mutation per check with every digest recomputed so
// only the semantic check can reject.
#include "tp_group_target.hpp"
#include "tp4_expert_format.hpp"
#include "sha256.hpp"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
namespace serve = mirage::experiments::deepseek_v41::serve;
namespace tp4 = serve::tp4;
using J = nlohmann::json;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL " << what << '\n';
    ++failures;
  }
}
std::string canonical(const J& value) { return mirage::detail::sha256_hex(value.dump(-1, ' ', true)); }
void write(const fs::path& path, const J& value) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << value.dump(2) << '\n';
}
std::string bytes_sha(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return mirage::detail::sha256_hex(std::string((std::istreambuf_iterator<char>(in)), {}));
}
J read(const fs::path& path) {
  std::ifstream in(path);
  return J::parse(in);
}

constexpr std::uint64_t mem_total = 127'598'772ULL * 1024;  // spark-2a59 /proc/meminfo
const std::string build_plan_sha(64, 'b'), source_layout(64, 'c'), layout_sha(64, 'd'), release(64, 'e');

// Module A2: a stage of a pipeline ({stages, stage, layer_begin, layer_end});
// null is the whole model (P = 1, the original fixture byte for byte).
struct Stage final {
  J pipeline;  // null: P = 1
  std::uint32_t begin() const { return pipeline.is_null() ? 0 : pipeline["layer_begin"].get<std::uint32_t>(); }
  std::uint32_t end() const { return pipeline.is_null() ? 40 : pipeline["layer_end"].get<std::uint32_t>(); }
  bool first() const { return pipeline.is_null() || pipeline["stage"] == 0; }
  bool last() const { return pipeline.is_null() || pipeline["stage"].get<std::uint32_t>() + 1 == pipeline["stages"]; }
  std::uint64_t blocks() const { return std::uint64_t{end() - begin()} * 384; }
};
J stage_pipeline(std::uint32_t stage) {
  return {{"stages", 2}, {"stage", stage}, {"layer_begin", 20 * stage}, {"layer_end", 20 * stage + 20}};
}

J plan_for(std::uint32_t rank, const Stage& s = {}) {
  J identity{{"model_id", std::string(tp4::model_id)}, {"revision", std::string(tp4::source_revision)},
             {"source_layout_sha256", source_layout}, {"graph_sha256", std::string(64, '1')},
             {"graph_variant", s.pipeline.is_null() ? std::string(tp4::graph_variant_prefix) + std::to_string(rank)
                                                    : tp4::stage_graph_variant(2, s.pipeline["stage"], rank)},
             {"target_sm", "sm_121"}, {"kernel_plugin_abi", 1}};
  J nodes = J::array(), domains = J::array();
  if (s.first())
    nodes.push_back({{"node_id", "embed"}, {"kernel_id", std::string(tp4::embedding_kernel)}, {"node_kind", "resident"}});
  for (std::uint32_t layer = s.begin(); layer < s.end(); ++layer) {
    const auto attention = tp4::attention_kernels[layer % 4];
    nodes.push_back({{"node_id", "attn" + std::to_string(layer)}, {"kernel_id", std::string(attention)}, {"node_kind", "resident"}});
    if (layer == 1 || layer == 14)
      nodes.push_back({{"node_id", "engram" + std::to_string(layer)}, {"kernel_id", std::string(tp4::engram_kernel)},
                       {"node_kind", "resident"}});
    nodes.push_back({{"node_id", "experts" + std::to_string(layer)}, {"kernel_id", std::string(tp4::expert_format.kernel_id)},
                     {"node_kind", "routed-expert"}});
    domains.push_back({{"layer_id", layer}, {"expert_count", 384}, {"owned_expert_start", 0}, {"owned_expert_count", 384},
                       {"expert_kernel_id", std::string(tp4::expert_format.kernel_id)},
                       {"quantization_id", std::string(tp4::expert_format.quantization_id)}});
  }
  if (s.last())
    nodes.push_back({{"node_id", "lm_head"}, {"kernel_id", std::string(tp4::lm_head_kernel)}, {"node_kind", "resident"}});
  return {{"schema_version", 1}, {"identity", identity}, {"limits", {{"max_sessions", 1}, {"max_positions", tp4::positions}}},
          {"nodes", nodes}, {"routed_domains", domains}};
}

J term(const char* name, std::uint64_t bytes, const char* source, bool loader, bool steady = true) {
  return {{"name", name}, {"bytes", bytes}, {"source", source}, {"loader_ledger", loader}, {"steady_state", steady}, {"note", ""}};
}

// rule_h.derive_rule_h, written out once more for the fixture.
J rule_h(const J& budget, std::uint64_t memory) {
  J terms = budget["terms"];
  const auto slot = budget["slot_bytes"].get<std::uint64_t>(), stream = budget["stream_slots"].get<std::uint64_t>();
  terms.push_back({{"name", "expert_streaming_ring"}, {"bytes", stream * slot}, {"source", "declared"}, {"loader_ledger", true},
                   {"steady_state", true}, {"note", std::to_string(stream) + " ring slots in the Expert Arena"}});
  std::uint64_t steady = 0, outside = 0;
  for (const auto& t : terms)
    if (t["steady_state"].get<bool>()) {
      steady += t["bytes"].get<std::uint64_t>();
      if (!t["loader_ledger"].get<bool>()) outside += t["bytes"].get<std::uint64_t>();
    }
  const auto floor = budget["os_floor_bytes"].get<std::uint64_t>(), external = budget["external_baseline_bytes"].get<std::uint64_t>();
  const auto available = memory - floor - external;
  const auto slots = std::min(budget["maximum_slots"].get<std::uint64_t>() - stream, (available - steady) / slot);
  return {{"mem_total_bytes", memory}, {"os_floor_bytes", floor}, {"external_baseline_bytes", external},
          {"available_bytes", available}, {"fixed_steady_state_bytes", steady}, {"expert_slots", slots},
          {"stream_slots", stream}, {"expert_arena_bytes", slots * slot}, {"slot_bytes", slot},
          {"headroom_bytes", available - steady - slots * slot}, {"cuda_uma_ceiling_bytes", available - outside}, {"terms", terms}};
}

struct Group final {
  fs::path root;
  J target;
  Stage layers;
  fs::path target_path() const { return root / "target.json"; }
  fs::path stage(std::uint32_t rank) const { return root / ("rank" + std::to_string(rank)); }
  fs::path activation(std::uint32_t rank) const { return stage(rank) / "activation.json"; }
};

// Re-derives every dependent document and digest of `rank` after `edit`.
using Edit = std::function<void(std::uint32_t, J& plan, J& index, J& budget, J& activation, J& profile, J& control)>;

void build_rank(Group& group, std::uint32_t rank, const Edit& edit = {}) {
  const auto stage = group.stage(rank);
  const auto& format = tp4::expert_format;
  const auto& s = group.layers;
  const auto count = s.blocks();
  const bool engram_owner = rank == 0 && s.first();
  auto plan = plan_for(rank, s);
  J blocks = J::array();
  for (std::uint32_t layer = s.begin(); layer < s.end(); ++layer)
    for (std::uint32_t expert = 0; expert < tp4::experts; ++expert)
      blocks.push_back({{"layer_id", layer}, {"expert_id", expert}, {"stored_bytes", format.slot_bytes},
                        {"useful_bytes", format.useful_bytes[rank]}, {"padding_bytes", format.slot_bytes - format.useful_bytes[rank]}});
  J index{{"owner", "rank" + std::to_string(rank)}, {"kernel_id", std::string(format.kernel_id)},
          {"quantization_id", std::string(format.quantization_id)}, {"arena_slot_bytes", format.slot_bytes},
          {"pack_bytes", count * format.slot_bytes}, {"quantization", {{"layout_sha256", layout_sha}}},
          {"blocks", blocks}};
  J budget{{"schema_version", 1}, {"kind", "mirage-memory-budget-rule-h-v1"}, {"model_index_sha256", ""}, {"plan_sha256", ""},
           {"tp_rank", rank}, {"slot_bytes", format.slot_bytes}, {"minimum_slots", 384}, {"maximum_slots", count + 384},
           {"stream_slots", 384}, {"external_baseline_bytes", tp4::external_baseline_bytes[s.pipeline.is_null() ? rank : (engram_owner ? 0 : 1)] + tp4::additional_host_reserve_bytes},
           {"os_floor_bytes", tp4::os_floor_bytes},
           {"terms", J::array({term("resident_mapped_source", 3'600'000'000, "package", true, false),
                               term("resident_device_image", 3'602'000'000, "package", true),
                               term("runtime_state_bank", 2'400'000'000, "plan", true),
                               term("expert_page_table", count * 24, "package", true),
                               term("checkpoints", 300'000'000, "plan", false),
                               term("prefill_workspace", 3'970'306'048, "declared", false),
                               term("engram_row_cache", engram_owner ? tp4::engram_row_cache_bytes : 0, "declared", true),
                               term("cuda_context_collectives", 2'000'000'000, "declared", false),
                               term("runtime_warmup", 1'700'000'000, "measured", false),
                               term(std::string(tp4::dspark_reserve_term).c_str(), s.pipeline.is_null() ? tp4::dspark_reserve_bytes : 0, "declared", false)})}};
  J activation{{"schema_version", 1}, {"runtime_abi", "mirage-model-runtime-v1"}, {"target", plan["identity"]},
               {"model_package_dir", "model"}, {"binding_receipt", "binding.json"}, {"model_index_sha256", ""},
               {"limits", {{"sessions", 1}, {"positions", tp4::positions}, {"cuda_uma_ceiling_bytes", 0}}},
               {"expert_pools", J::array({{{"pool_id", "text-routed"}, {"kernel_id", std::string(format.kernel_id)},
                                            {"quantization_id", std::string(format.quantization_id)}, {"slots", count},
                                            {"stream_slots", 384}, {"demand_slots", s.pipeline.is_null() ? tp4::demand_slots : 1 + (s.end() - s.begin()) + tp4::verify_span_sets}, {"prewarm_blocks", count}}})},
               {"io", {{"mode", "io-uring-direct"}, {"queue_depth", count + 384}, {"register_files", true}, {"register_buffers", "disabled"}}},
               {"integrity", {{"activation", "verified-model-binding"}, {"fault", "retained-fd"}}}};
  J profile{{"schema_version", 1}, {"kind", s.pipeline.is_null() ? "deepseek-v41-tp4-rank-profile" : "deepseek-v41-tp4-stage-profile"}, {"tp_world", 4}, {"tp_rank", rank},
            {"host", std::string(tp4::hosts[rank])}, {"attention_profile", "flash_1017_v1"}, {"kernel_layout_sha256", layout_sha},
            {"positions", tp4::positions}, {"side_slots", 0}, {"side_positions", 131072}, {"expert_block_count", count},
            {"resident_states", tp4::resident_states},
            {"slot_bytes", format.slot_bytes}, {"slot_count", count}, {"stream_slots", 384}, {"full_expert_residency", true},
            {"derivation_inputs", {{"mem_total_bytes", mem_total}, {"tp_rank", rank},
                                   {"dspark_reserve_bytes", tp4::dspark_reserve_bytes}}}};
  J control{{"schema_version", 1}, {"kind", "deepseek-v41-tp4-rank-build-control"}, {"model_id", std::string(tp4::model_id)},
            {"revision", std::string(tp4::source_revision)}, {"source_layout_sha256", source_layout}, {"tp_world", 4},
            {"tp_rank", rank}, {"host", std::string(tp4::hosts[rank])}, {"build_plan_sha256", build_plan_sha},
            {"model_plan_sha256", ""}, {"max_positions", tp4::positions}, {"resident_views", 600}};
  if (!s.pipeline.is_null()) {
    control["pipeline"] = s.pipeline;
    profile["pipeline"] = s.pipeline;
  }
  if (edit) edit(rank, plan, index, budget, activation, profile, control);
  write(stage / "model/plan.json", plan);
  const auto plan_sha = bytes_sha(stage / "model/plan.json");
  const auto expert = "experts/rank" + std::to_string(rank) + "/index.json";
  write(stage / "model" / expert, index);
  write(stage / "model/resident/index.json", J{{"pack_sha256", std::string(64, char('0' + rank))}});
  J model{{"schema_version", 1}, {"package_kind", "mirage-model-execution-package"}, {"identity", plan["identity"]},
          {"plan", {{"relative_path", "plan.json"}, {"index_sha256", plan_sha}}},
          {"resident", {{"relative_path", "resident/index.json"}, {"index_sha256", bytes_sha(stage / "model/resident/index.json")}}},
          {"experts", J::array({{{"owner", "rank" + std::to_string(rank)}, {"relative_path", expert},
                                  {"index_sha256", bytes_sha(stage / "model" / expert)}}})},
          {"totals", {{"expert_blocks", count}}}};
  if (engram_owner) {
    model["artifacts"] = J::array();
    for (const auto* layer : {"1", "14"})
      for (const auto* role : {"descriptor", "shard"})
        model["artifacts"].push_back({{"artifact_id", std::string("engram.layer") + layer + ".rows." + role}});
  }
  write(stage / "model/model.index.json", model);
  const auto model_sha = bytes_sha(stage / "model/model.index.json");
  if (budget["model_index_sha256"] == "") budget["model_index_sha256"] = model_sha;
  if (budget["plan_sha256"] == "") budget["plan_sha256"] = plan_sha;
  if (control["model_plan_sha256"] == "") control["model_plan_sha256"] = plan_sha;
  if (activation["model_index_sha256"] == "") activation["model_index_sha256"] = model_sha;
  const auto rule = rule_h(budget, mem_total);
  if (activation["limits"]["cuda_uma_ceiling_bytes"] == 0)
    activation["limits"]["cuda_uma_ceiling_bytes"] = rule["cuda_uma_ceiling_bytes"];
  if (!profile.contains("rule_h")) profile["rule_h"] = rule;
  if (!profile.contains("totals")) {
    // The P = 1 fixture's values; a stage records its own ring and reserve.
    std::uint64_t reserve = tp4::dspark_reserve_bytes, ring = 384;
    if (!s.pipeline.is_null()) {
      reserve = 0;
      for (const auto& t : budget["terms"])
        if (t["name"] == tp4::dspark_reserve_term) reserve = t["bytes"].get<std::uint64_t>();
      ring = budget["stream_slots"].get<std::uint64_t>();
    } else {
      for (const auto& t : budget["terms"])  // A3: a co-located paged rank may reserve 0
        if (t["name"] == tp4::dspark_reserve_term) reserve = t["bytes"].get<std::uint64_t>();
      ring = budget["stream_slots"].get<std::uint64_t>();  // S1: a paged rank may hold two layers
    }
    profile["totals"] = {{"mem_available_floor_bytes", tp4::mem_available_floor_bytes},
                         {"headroom_bytes", rule["headroom_bytes"]},
                         {"expert_arena_bytes", (profile["slot_count"].get<std::uint64_t>() + ring) * format.slot_bytes},
                         {"dspark_reserve_bytes", reserve}};
  }
  profile["activation"] = activation;
  profile["activation_sha256"] = canonical(activation);
  profile["memory_budget"] = budget;
  profile["memory_budget_sha256"] = canonical(budget);
  if (!profile.contains("profile_sha256")) profile["profile_sha256"] = canonical(profile);
  write(stage / "memory-budget.json", budget);
  write(stage / "activation.json", activation);
  write(stage / "tp4-profile.json", profile);
  write(stage / "control.json", control);
  write(stage / "binding.json", J::object());
  write(stage / "mounts.json", J::object());
  group.target["package_sha256"][rank] = model_sha;
  group.target["activation_sha256"][rank] = bytes_sha(stage / "activation.json");
  group.target["profile_sha256"][rank] = profile["profile_sha256"];
  write(group.target_path(), group.target);
}

Group make_group(const fs::path& root, const J& pipeline = nullptr) {
  fs::remove_all(root);
  Group group{root, {{"schema_version", 1}, {"kind", serve::tp_group_target_kind}, {"tp_world", 4},
                     {"architecture_profile", std::string(tp4::architecture_profile)}, {"model_id", std::string(tp4::model_id)},
                     {"source_revision", std::string(tp4::source_revision)}, {"source_layout_sha256", source_layout},
                     {"served_model", "deepseek-v4.1-flash"}, {"build_plan_sha256", build_plan_sha},
                     {"kernel_id", std::string(tp4::expert_format.kernel_id)}, {"layout_id", std::string(tp4::expert_format.layout_id)},
                     {"layout_sha256", layout_sha}, {"quantization_id", std::string(tp4::expert_format.quantization_id)},
                     {"target_sm", "sm_121"}, {"code_arch", "sm_121a"}, {"block_bytes", tp4::expert_format.slot_bytes},
                     {"package_sha256", J::array({"", "", "", ""})}, {"activation_sha256", J::array({"", "", "", ""})},
                     {"profile_sha256", J::array({"", "", "", ""})}, {"release_build_id", release}},
                Stage{pipeline}};
  if (!pipeline.is_null()) group.target["pipeline"] = pipeline;
  for (std::uint32_t rank = 0; rank < 4; ++rank) build_rank(group, rank);
  return group;
}

bool admits(const Group& group, std::uint32_t rank, std::uint64_t host = mem_total) {
  try {
    const auto target = serve::read_tp_group_target(group.target_path());
    static_cast<void>(serve::admit_tp_group_rank(group.activation(rank), target, rank, host));
    return true;
  } catch (const std::exception& error) {
    std::cerr << "  rejected: " << error.what() << '\n';
    return false;
  }
}

void rejects_target(const fs::path& root, const std::function<void(J&)>& edit, const std::string& what) {
  auto group = make_group(root);
  edit(group.target);
  write(group.target_path(), group.target);
  bool refused = false;
  try { static_cast<void>(serve::read_tp_group_target(group.target_path())); } catch (const std::exception& error) {
    std::cerr << "  rejected: " << error.what() << '\n';
    refused = true;
  }
  check(refused, "target " + what);
}

// A4: the paged profile of deepseek_v41_tp_profile.py (expert_residency="paged",
// expert_slots = slots): Rule H capped through maximum_slots, the pool, its
// prewarm and queue depth, the flag and slot count; `then` edits further.
Edit paged(std::uint64_t slots, std::uint64_t prewarm, const Edit& then = {}) {
  return [=](std::uint32_t rank, J& plan, J& index, J& budget, J& activation, J& profile, J& control) {
    budget["maximum_slots"] = slots + 384;
    activation["expert_pools"][0]["slots"] = slots;
    activation["expert_pools"][0]["prewarm_blocks"] = prewarm;
    activation["io"]["queue_depth"] = slots + 384;
    profile["slot_count"] = slots;
    profile["full_expert_residency"] = false;
    if (then) then(rank, plan, index, budget, activation, profile, control);
  };
}

// S1: a stream ring of `ring` slots (deepseek_v41_tp_profile.py stream_layers;
// 768 = two layers) recorded everywhere the ring appears: the budget (and its
// maximum_slots), the pool, the I/O queue and the profile; `then` edits further.
Edit stream_ring(std::uint64_t ring, const Edit& then = {}) {
  return [=](std::uint32_t rank, J& plan, J& index, J& budget, J& activation, J& profile, J& control) {
    const auto slots = profile["slot_count"].get<std::uint64_t>();
    budget["stream_slots"] = ring;
    budget["maximum_slots"] = slots + ring;
    activation["expert_pools"][0]["stream_slots"] = ring;
    activation["io"]["queue_depth"] = slots + ring;
    profile["stream_slots"] = ring;
    if (then) then(rank, plan, index, budget, activation, profile, control);
  };
}

// A3: a rank process co-located with others on one host (virtual ranks):
// the co-tenants' footprint on the external baseline, `banks` resident banks
// and the DSpark reserve `reserve` (the pin or 0 on a paged rank).
Edit co_located(std::uint64_t co_tenant, std::uint64_t banks, std::uint64_t reserve, const Edit& then = {}) {
  return [=](std::uint32_t rank, J& plan, J& index, J& budget, J& activation, J& profile, J& control) {
    budget["external_baseline_bytes"] = budget["external_baseline_bytes"].get<std::uint64_t>() + co_tenant;
    for (auto& t : budget["terms"])
      if (t["name"] == tp4::dspark_reserve_term) t["bytes"] = reserve;
    profile["resident_states"] = banks;
    profile["derivation_inputs"]["dspark_reserve_bytes"] = reserve;
    if (then) then(rank, plan, index, budget, activation, profile, control);
  };
}

void rejects_rank(const fs::path& root, std::uint32_t rank, const Edit& edit, const std::string& what) {
  auto group = make_group(root);
  build_rank(group, rank, edit);
  check(!admits(group, rank), "rank " + std::to_string(rank) + " " + what);
}
// Module A2: rank `rank` of stage `stage` of the (4,2) pipeline after `edit`.
bool stage_admits(const fs::path& root, std::uint32_t stage, std::uint32_t rank, const Edit& edit) {
  auto group = make_group(root, stage_pipeline(stage));
  build_rank(group, rank, edit);
  return admits(group, rank);
}
void rejects_stage_target(const fs::path& root, const std::function<void(J&)>& edit, const std::string& what) {
  rejects_target(root, [&](J& t) { t["pipeline"] = stage_pipeline(0); edit(t["pipeline"]); }, "pipeline " + what);
}
}  // namespace

int main() {
  const auto root = fs::temp_directory_path() / ("mirage-tp-group-target-" + std::to_string(::getpid()));
  {
    // The full group admits, with every block resident and a 16 GiB floor.
    auto group = make_group(root);
    check(serve::is_tp_group_target(group.target_path()), "kind detection");
    const auto target = serve::read_tp_group_target(group.target_path());
    check(target.tp_world == 4 && target.package_sha256.size() == 4 && target.sha256.size() == 64, "target fields");
    for (std::uint32_t rank = 0; rank < 4; ++rank) {
      bool plugins = false;
      const auto budget = serve::admit_tp_group_rank(group.activation(rank), target, rank, mem_total,
                                                     [&](auto profile) {
                                                       plugins = profile == decltype(profile)::flash_1017_v1;
                                                     });
      check(plugins && budget.rank == rank && budget.expert_slots == 15360 && budget.stream_slots == 384 &&
                budget.mem_available_floor_bytes == 16 * tp4::gib && budget.collectives_bytes == 2'000'000'000 &&
                budget.headroom_bytes > 0,
            "rank " + std::to_string(rank) + " admission and budget");
      std::cout << "rank " << rank << " available=" << budget.available_bytes << " steady=" << budget.fixed_steady_state_bytes
                << " arena=" << budget.expert_arena_bytes << " headroom=" << budget.headroom_bytes
                << " ceiling=" << budget.cuda_uma_ceiling_bytes << '\n';
    }
    // A rank's stage admitted as another rank, and a larger host, and a smaller one.
    bool wrong_rank = false;
    try { static_cast<void>(serve::admit_tp_group_rank(group.activation(1), target, 2, mem_total)); }
    catch (const std::exception&) { wrong_rank = true; }
    check(wrong_rank, "rank 1 stage admitted as rank 2");
    check(admits(group, 3, mem_total + tp4::gib), "host with more memory than the profile");
    check(!admits(group, 3, mem_total - 1), "host MemTotal below the profile");
    // A rewrite during plugin registration is caught by the retained identities.
    bool rewritten = false;
    try {
      static_cast<void>(serve::admit_tp_group_rank(group.activation(1), target, 1, mem_total, [&](auto) {
        const auto bytes = read(group.stage(1) / "control.json");
        fs::remove(group.stage(1) / "control.json");
        write(group.stage(1) / "control.json", bytes);
      }));
    } catch (const std::exception&) { rewritten = true; }
    check(rewritten, "control.json replaced during registration");
  }
  // Target schema.
  {
    auto group = make_group(root);
    group.target["overlay"] = {{"model_id", "drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated"},
      {"revision", "1aa2ab915d75d7686ce28274877e764769552662"}, {"filename", "wo_b_l10_35_1017.safetensors"},
      {"sha256", "88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864"},
      {"resident_pack_sha256", J::array({std::string(64,'0'),std::string(64,'1'),std::string(64,'2'),std::string(64,'3')})}};
    write(group.target_path(), group.target);
    for (unsigned r=0; r<4; ++r) check(admits(group,r), "patched rank admitted");
    group.target["overlay"]["resident_pack_sha256"][0] = std::string(64,'f');
    write(group.target_path(), group.target);
    check(!admits(group,0), "wrong overlay resident pack rejected");
    group.target["overlay"]["sha256"] = std::string(64,'0');
    write(group.target_path(), group.target);
    check(!admits(group,1), "wrong patch release rejected");
  }
  // MIRAGE_TP4_FIXTURE_DIR keeps one admitted group (tp4/tp4_target.py
  // must rebuild the same target.json from its stages).
  if (const char* keep = std::getenv("MIRAGE_TP4_FIXTURE_DIR"); keep != nullptr && *keep != '\0')
    static_cast<void>(make_group(keep));
  rejects_target(root, [](J& t) { t["tp_world"] = 2; }, "world 2");
  rejects_target(root, [](J& t) { t["package_sha256"].erase(3); }, "three package digests");
  rejects_target(root, [](J& t) { t["kernel_id"] = "deepseek_v41.nvfp4_routed_expert.colsplit4.v1"; }, "NVFP4 kernel id");
  rejects_target(root, [](J& t) { t["block_bytes"] = 5'349'376; }, "NVFP4 slot");
  rejects_target(root, [](J& t) { t["source_revision"] = std::string(40, '0'); }, "other revision");
  rejects_target(root, [](J& t) { t["extra"] = 1; }, "extra field");
  rejects_target(root, [](J& t) { t["kind"] = "mirage.v41.target"; }, "pair kind");
  // Rank packages (every digest recomputed by build_rank).
  rejects_rank(root, 1, [](auto, J&, J&, J&, J& a, J&, J&) { a["expert_pools"][0]["slots"] = 15000; }, "partial Expert cache");
  rejects_rank(root, 2, [](auto, J&, J&, J&, J& a, J&, J&) { a["expert_pools"][0]["prewarm_blocks"] = 0; }, "no prewarm");
  rejects_rank(root, 3, [](auto, J&, J&, J& b, J&, J&, J&) { b["terms"][9]["bytes"] = 40'000'000'000ULL; },
               "Experts that no longer all fit");
  rejects_rank(root, 0, [](auto, J&, J&, J& b, J&, J&, J&) { b["terms"][7]["bytes"] = tp4::r4_staging_bytes - 1; },
               "collectives term below the R4 staging");
  rejects_rank(root, 1, [](auto, J&, J&, J& b, J&, J&, J&) { b["terms"][6]["bytes"] = 1; }, "Engram cache on a follower");
  rejects_rank(root, 3, [](auto, J&, J&, J&, J&, J& f, J&) { f["side_slots"] = 3; f["side_positions"] = 131072; },
               "parked side slots instead of three resident banks");
  rejects_rank(root, 2, [](auto, J&, J&, J& b, J&, J&, J&) { b["terms"][2]["name"] = "plan_buffers_main_slot"; },
               "no resident state bank");
  // M5: the pre-M5 documents (four banks, 41 demand slots, no drafter reserve).
  rejects_rank(root, 1, [](auto, J&, J&, J&, J&, J& f, J&) { f["resident_states"] = 4; }, "four resident banks");
  rejects_rank(root, 0, [](auto, J&, J&, J&, J& a, J&, J&) { a["expert_pools"][0]["demand_slots"] = 41; },
               "41 demand slots (one verify-span set)");
  rejects_rank(root, 2, [](auto, J&, J&, J& b, J&, J& f, J&) {
                 b["terms"][9]["bytes"] = 0;
                 f["derivation_inputs"]["dspark_reserve_bytes"] = 0;
               }, "no drafter reserve");
  rejects_rank(root, 3, [](auto, J&, J&, J& b, J&, J&, J&) { b["terms"][9]["bytes"] = tp4::dspark_reserve_bytes - 1; },
               "drafter reserve below the pin");
  rejects_rank(root, 3, [](auto, J&, J&, J&, J&, J& f, J&) { f["derivation_inputs"]["dspark_reserve_bytes"] = 0; },
               "derivation inputs without the drafter reserve");
  rejects_rank(root, 0, [](auto, J&, J&, J& b, J&, J&, J&) { b["external_baseline_bytes"] = 3'000'000'000ULL; },
               "missing 8 GiB host reserve");
  rejects_rank(root, 2, [](auto, J& p, J&, J&, J&, J&, J&) { p["nodes"][1]["kernel_id"] = "deepseek_v41.attention.window.tp2_local_h16x2.v2"; },
               "TP2 attention kernel");
  rejects_rank(root, 2, [](auto, J& p, J&, J&, J&, J&, J&) { p["routed_domains"][5]["owned_expert_count"] = 96; },
               "EP4 ownership");
  rejects_rank(root, 3, [](auto, J& p, J&, J&, J&, J&, J&) { p["identity"]["graph_variant"] = "deepseek-v41-flash-1017-text-decode-tp4-rank2"; },
               "another rank's graph");
  rejects_rank(root, 2, [](auto, J&, J& i, J&, J&, J&, J&) { i["blocks"][77]["useful_bytes"] = 5'048'320; },
               "rank 0/1 useful bytes on rank 2");
  rejects_rank(root, 0, [](auto, J&, J& i, J&, J&, J&, J&) { i["quantization"]["layout_sha256"] = std::string(64, '9'); },
               "other kernel layout");
  rejects_rank(root, 1, [](auto, J&, J&, J&, J&, J& f, J&) { f["profile_sha256"] = std::string(64, '0'); }, "profile self digest");
  rejects_rank(root, 1, [](auto, J&, J&, J&, J&, J& f, J&) { f["rule_h"] = J::object(); }, "profile Rule H");
  rejects_rank(root, 1, [](auto, J&, J&, J&, J&, J&, J& c) { c["build_plan_sha256"] = std::string(64, '7'); }, "other build plan");
  rejects_rank(root, 2, [](auto, J&, J&, J&, J&, J&, J& c) { c["host"] = "spark-c4e4"; }, "rank on another host");

  // ---- Module A2: the whole model stays P = 1; (4,2) stage groups admit.
  {
    auto group = make_group(root);
    const auto target = serve::read_tp_group_target(group.target_path());
    const auto geometry = serve::tp_group_stage_geometry(target);
    check(!target.pipelined() && target.pipeline == serve::TpGroupTarget::Pipeline{} &&
              target.sha256 == canonical(group.target),
          "P = 1: no pipeline field, the whole model, the document's own digest");
    check(geometry.layer_begin == 0 && geometry.layer_end == 40 && geometry.expert_blocks == tp4::expert_blocks &&
              geometry.embedding && geometry.lm_head && geometry.engram_nodes == 2,
          "P = 1 geometry");
    const auto budget = serve::admit_tp_group_rank(group.activation(0), target, 0, mem_total);
    check(budget.expert_blocks == tp4::expert_blocks, "P = 1 budget blocks");
  }
  for (std::uint32_t stage = 0; stage < 2; ++stage) {
    auto group = make_group(root, stage_pipeline(stage));
    const auto target = serve::read_tp_group_target(group.target_path());
    const auto geometry = serve::tp_group_stage_geometry(target);
    check(target.pipelined() && target.pipeline.stages == 2 && target.pipeline.stage == stage &&
              geometry.layer_begin == 20 * stage && geometry.expert_blocks == 7680 &&
              geometry.embedding == (stage == 0) && geometry.lm_head == (stage == 1) &&
              geometry.engram_nodes == (stage == 0 ? 2U : 0U),
          "stage " + std::to_string(stage) + " target and geometry");
    for (std::uint32_t rank = 0; rank < 4; ++rank) {
      const auto budget = serve::admit_tp_group_rank(group.activation(rank), target, rank, mem_total);
      const auto placement = serve::tp_group_placement(target, rank);
      check(budget.expert_blocks == 7680 && budget.expert_slots == 7680 && placement.global_rank() == 4 * stage + rank &&
                placement.tp_world == 4 && placement.first() == (stage == 0) && placement.last() == (stage == 1),
            "stage " + std::to_string(stage) + " rank " + std::to_string(rank) + " admission");
    }
    // A stage target admits only its own stage directories.
    auto other = make_group(root.string() + "-other", stage_pipeline(1 - stage));
    bool crossed = false;
    try { static_cast<void>(serve::admit_tp_group_rank(other.activation(1), target, 1, mem_total)); }
    catch (const std::exception&) { crossed = true; }
    check(crossed, "stage " + std::to_string(stage) + " target admitted the other stage's package");
    fs::remove_all(root.string() + "-other");
  }
  rejects_stage_target(root, [](J& p) { p["stages"] = 1; p["layer_end"] = 40; }, "one stage spelled out");
  rejects_stage_target(root, [](J& p) { p["layer_end"] = 21; }, "a stage ending off a KV source layer");
  rejects_stage_target(root, [](J& p) { p["layer_end"] = 14; }, "Engram layer 14 off stage 0");
  rejects_stage_target(root, [](J& p) { p["stages"] = 3; }, "three stages");
  rejects_stage_target(root, [](J& p) { p["stage"] = 2; }, "stage outside the pipeline");
  rejects_stage_target(root, [](J& p) { p["layer_begin"] = 8; }, "stage 0 not at layer 0");
  rejects_stage_target(root, [](J& p) { p["extra"] = 1; }, "extra field");
  rejects_stage_target(root, [](J& p) { p.erase("layer_end"); }, "missing field");
  check(!stage_admits(root, 0, 1, [](auto, J&, J&, J&, J&, J&, J& c) { c["pipeline"]["stage"] = 1; }),
        "stage 0 control of another stage");
  check(!stage_admits(root, 1, 2, [](auto, J&, J&, J&, J&, J& f, J&) { f.erase("pipeline"); }),
        "stage profile without the pipeline");
  check(!stage_admits(root, 1, 3, [](auto r, J& p, J&, J&, J&, J&, J&) {
          p["identity"]["graph_variant"] = std::string(tp4::graph_variant_prefix) + std::to_string(r);
        }), "a stage Plan with the whole-model graph variant");
  check(!stage_admits(root, 1, 0, [](auto, J& p, J&, J&, J&, J&, J&) {
          p["nodes"].insert(p["nodes"].begin(), J{{"node_id", "embed"}, {"kernel_id", std::string(tp4::embedding_kernel)},
                                                  {"node_kind", "resident"}});
        }), "an embedding on the last stage");
  check(!stage_admits(root, 0, 0, [](auto, J& p, J&, J&, J&, J&, J&) {
          p["nodes"].push_back({{"node_id", "lm_head"}, {"kernel_id", std::string(tp4::lm_head_kernel)}, {"node_kind", "resident"}});
        }), "an LM head on stage 0");
  check(!stage_admits(root, 1, 1, [](auto, J&, J& i, J&, J&, J&, J&) { i["blocks"][0]["layer_id"] = 0; }),
        "stage 1 Expert blocks of layer 0");
  check(!stage_admits(root, 1, 0, [](auto, J&, J&, J& b, J&, J&, J&) { b["terms"][6]["bytes"] = tp4::engram_row_cache_bytes; }),
        "an Engram row cache on stage 1");
  check(!stage_admits(root, 1, 2, [](auto, J&, J&, J&, J& a, J&, J&) { a["expert_pools"][0]["slots"] = 15360; }),
        "a stage pool sized for the whole model");
  check(stage_admits(root, 1, 1, [](auto, J&, J&, J& b, J&, J& f, J&) {
          b["terms"].erase(9);
          f["derivation_inputs"].erase("dspark_reserve_bytes");
          f.erase("totals");
        }), "a stage without the DSpark reserve");
  check(stage_admits(root, 1, 1, [](auto, J&, J&, J& b, J&, J&, J&) {
          b["external_baseline_bytes"] = b["external_baseline_bytes"].get<std::uint64_t>() + 40'000'000'000ULL;
          b["terms"][9]["bytes"] = tp4::dspark_reserve_bytes;
        }), "a last stage declaring its co-located sibling as external, with the DSpark pin");
  // A1's sharing levers: no stream ring and one resident bank (two stage
  // processes on one Spark); the counts must agree everywhere.
  const Edit shrink = [](auto, J&, J&, J& b, J& a, J& f, J&) {
    b["stream_slots"] = 0;
    b["maximum_slots"] = 7680;
    a["expert_pools"][0]["stream_slots"] = 0;
    a["io"]["queue_depth"] = 7680;
    f["stream_slots"] = 0;
    f["resident_states"] = 1;
  };
  for (std::uint32_t stage = 0; stage < 2; ++stage) {
    auto group = make_group(root, stage_pipeline(stage));
    build_rank(group, 2, shrink);
    const auto target = serve::read_tp_group_target(group.target_path());
    const auto budget = serve::admit_tp_group_rank(group.activation(2), target, 2, mem_total);
    check(budget.stream_slots == 0 && budget.resident_states == 1 && budget.expert_slots == 7680,
          "stage " + std::to_string(stage) + " without a ring, one bank");
  }
  check(!stage_admits(root, 1, 2, [&](auto r, J& p, J& i, J& b, J& a, J& f, J& c) {
          shrink(r, p, i, b, a, f, c);
          a["io"]["queue_depth"] = 7680 + 384;
        }), "a ring-less stage with the ring's I/O queue");
  check(!stage_admits(root, 1, 2, [](auto, J&, J&, J&, J&, J& f, J&) { f["resident_states"] = 4; }), "four stage banks");
  check(!stage_admits(root, 0, 3, [](auto, J&, J&, J& b, J& a, J& f, J&) {
          b["stream_slots"] = 100; b["maximum_slots"] = 7780;
          a["expert_pools"][0]["stream_slots"] = 100; a["io"]["queue_depth"] = 7780; f["stream_slots"] = 100;
        }), "a partial stream ring");
  check(!stage_admits(root, 0, 1, [](auto, J&, J&, J& b, J&, J&, J&) { b["terms"][9]["bytes"] = tp4::dspark_reserve_bytes; }),
        "the DSpark reserve on stage 0");
  check(!stage_admits(root, 1, 1, [](auto, J&, J&, J&, J&, J& f, J&) { f["kind"] = "deepseek-v41-tp4-rank-profile"; }),
        "a whole-model profile kind on a stage");
  check(!stage_admits(root, 1, 1, [](auto, J&, J&, J&, J& a, J&, J&) { a["expert_pools"][0]["demand_slots"] = tp4::demand_slots; }),
        "the whole model's 44 demand slots on a 20-layer stage");
  check(!stage_admits(root, 1, 0, [](auto, J&, J&, J& b, J&, J&, J&) {
          b["external_baseline_bytes"] = tp4::external_baseline_bytes[1] + tp4::additional_host_reserve_bytes - 1;
        }), "a stage baseline below 2 GB + the host reserve");
  // A4: a paged rank (bounded pool, partial prewarm) admits beside full ranks.
  {
    auto group = make_group(root);
    build_rank(group, 2, paged(7680, 1000));
    const auto target = serve::read_tp_group_target(group.target_path());
    for (std::uint32_t rank = 0; rank < 4; ++rank) {
      bool ok = false;
      try {
        const auto budget = serve::admit_tp_group_rank(group.activation(rank), target, rank, mem_total);
        ok = rank == 2 ? !budget.full_expert_residency && budget.expert_slots == 7680 && budget.prewarm_blocks == 1000 &&
                             budget.expert_arena_bytes == 7680ULL * tp4::expert_format.slot_bytes
                       : budget.full_expert_residency && budget.expert_slots == 15360 && budget.prewarm_blocks == 15360;
      } catch (const std::exception& error) {
        std::cerr << "  rejected: " << error.what() << '\n';
      }
      check(ok, "A4 rank " + std::to_string(rank) + " admission beside a paged rank 2");
    }
    build_rank(group, 1, paged(384, 0));
    check(admits(group, 1), "A4 one-layer paged pool without prewarm");
  }
  rejects_rank(root, 2, paged(7680, 7681), "A4 paged prewarm beyond its slots");
  rejects_rank(root, 2, paged(7680, 0, [](auto, J&, J&, J&, J& a, J&, J&) { a["expert_pools"][0]["slots"] = 7000; }),
               "A4 paged pool slots differ from the profile's");
  rejects_rank(root, 2, paged(7680, 0, [](auto, J&, J&, J&, J&, J& f, J&) { f["slot_count"] = 7000; }),
               "A4 paged profile slots differ from Rule H's");
  rejects_rank(root, 2, paged(7680, 0, [](auto, J&, J&, J&, J& a, J&, J&) { a["io"]["queue_depth"] = 15360 + 384; }),
               "A4 paged queue depth of the full pool");
  rejects_rank(root, 2, paged(7680, 0, [](auto, J&, J&, J&, J&, J& f, J&) { f["full_expert_residency"] = true; }),
               "A4 bounded pool flagged full");
  rejects_rank(root, 2, paged(15360, 15360), "A4 paged flag over every block");
  rejects_rank(root, 2, paged(383, 0), "A4 paged pool below one layer");
  rejects_rank(root, 2, paged(7680, 0, [](auto, J&, J&, J& b, J&, J&, J&) { b["maximum_slots"] = 15360 + 385; }),
               "A4 paged maximum_slots beyond the whole pool");
  // S1: a paged rank may stream through a two-layer ring (768); a full rank keeps 384.
  {
    auto group = make_group(root);
    build_rank(group, 2, paged(7296, 1000, stream_ring(768)));
    const auto target = serve::read_tp_group_target(group.target_path());
    const auto budget = serve::admit_tp_group_rank(group.activation(2), target, 2, mem_total);
    check(!budget.full_expert_residency && budget.stream_slots == 768 && budget.expert_slots == 7296 &&
              budget.expert_arena_bytes == 7296ULL * tp4::expert_format.slot_bytes,
          "S1 paged rank with a two-layer ring admits");
    for (const std::uint32_t rank : {0U, 1U, 3U})
      check(serve::admit_tp_group_rank(group.activation(rank), target, rank, mem_total).stream_slots == 384,
            "S1 full ranks beside it keep the one-layer ring");
  }
  rejects_rank(root, 2, stream_ring(768), "S1 full pool with a two-layer ring");
  rejects_rank(root, 2, paged(7296, 0, stream_ring(1152)), "S1 paged ring of three layers");
  rejects_rank(root, 2, paged(7296, 0, stream_ring(0)), "S1 paged pool without a ring");
  rejects_rank(root, 2, paged(7296, 0, stream_ring(768, [](auto, J&, J&, J&, J& a, J&, J&) {
                 a["expert_pools"][0]["stream_slots"] = 384;
               })),
               "S1 paged pool ring differs from its profile's");
  rejects_rank(root, 2, paged(7296, 0, stream_ring(768, [](auto, J&, J&, J&, J& a, J&, J&) {
                 a["io"]["queue_depth"] = 7296 + 384;
               })),
               "S1 paged I/O queue of the one-layer ring");
  rejects_rank(root, 2, paged(7296, 0, stream_ring(768, [](auto, J&, J&, J&, J&, J& f, J&) {
                 f["stream_slots"] = 384;
               })),
               "S1 paged profile ring differs from the budget's");
  // A3: four co-located paged rank processes (one bank, no drafter reserve,
  // each charged its co-tenants) admit; the levers stay refused on full ranks.
  {
    auto group = make_group(root);
    for (std::uint32_t rank = 0; rank < 4; ++rank) build_rank(group, rank, paged(1162, 1162, co_located(40'000'000'000, 1, 0)));
    const auto target = serve::read_tp_group_target(group.target_path());
    for (std::uint32_t rank = 0; rank < 4; ++rank) {
      bool ok = false;
      try {
        const auto budget = serve::admit_tp_group_rank(group.activation(rank), target, rank, mem_total);
        ok = !budget.full_expert_residency && budget.expert_slots == 1162 && budget.resident_states == 1 &&
             budget.external_baseline_bytes ==
                 tp4::external_baseline_bytes[rank] + tp4::additional_host_reserve_bytes + 40'000'000'000;
      } catch (const std::exception& error) {
        std::cerr << "  rejected: " << error.what() << '\n';
      }
      check(ok, "A3 co-located paged rank " + std::to_string(rank) + " admits (1 bank, co-tenant charge, reserve 0)");
    }
    build_rank(group, 2, paged(1162, 0, co_located(40'000'000'000, 2, tp4::dspark_reserve_bytes)));
    check(admits(group, 2), "A3 co-located paged rank with 2 banks and the drafter pin");
  }
  rejects_rank(root, 1, co_located(1, 3, tp4::dspark_reserve_bytes), "A3 co-tenant charge on a full rank");
  rejects_rank(root, 1, co_located(0, 1, tp4::dspark_reserve_bytes), "A3 one bank on a full rank");
  rejects_rank(root, 1, co_located(0, 3, 0), "A3 no drafter reserve on a full rank");
  rejects_rank(root, 2, paged(1162, 0, co_located(0, 0, 0)), "A3 paged rank with no bank");
  rejects_rank(root, 2, paged(1162, 0, co_located(0, 4, 0)), "A3 paged rank with four banks");
  rejects_rank(root, 2, paged(1162, 0, co_located(0, 1, 12345)), "A3 paged rank with another reserve");
  rejects_rank(root, 2, paged(1162, 0, co_located(0, 1, 0, [](auto, J&, J&, J&, J&, J& f, J&) {
                 f["derivation_inputs"]["dspark_reserve_bytes"] = tp4::dspark_reserve_bytes; })),
               "A3 paged reserve recorded inconsistently");
  fs::remove_all(root);
  if (failures) {
    std::cerr << failures << " TP group target check(s) failed\n";
    return 1;
  }
  std::cout << "tp_group_target PASS\n";
  return 0;
}
