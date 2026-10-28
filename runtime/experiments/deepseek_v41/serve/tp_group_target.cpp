#include "tp_group_target.hpp"

#include "native_read_set.hpp"
#include "sha256.hpp"
#include "strict_json.hpp"
#include "tp4_expert_format.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve {
namespace fs = std::filesystem;
namespace {
using Json = nlohmann::json;
using V41AttentionProfile = mirage::backends::deepseek_v41_ffn::V41AttentionProfile;

void require(bool value, const std::string& reason) {
  if (!value) throw std::runtime_error("TP group target: " + reason);
}
std::string canonical_sha(const Json& value) { return mirage::detail::sha256_hex(value.dump(-1, ' ', true)); }
bool hex64(const Json& value) {
  if (!value.is_string()) return false;
  const auto& s = value.get_ref<const std::string&>();
  return s.size() == 64 &&
         std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}
bool unsigned_integer(const Json& value) {
  return value.is_number_unsigned() || (value.is_number_integer() && value.get<std::int64_t>() >= 0);
}
std::uint64_t u64(const Json& value, const char* what) {
  require(unsigned_integer(value), std::string(what) + " must be an unsigned integer");
  return value.get<std::uint64_t>();
}
std::uint64_t add(std::uint64_t a, std::uint64_t b) {
  require(a <= UINT64_MAX - b, "ledger overflow");
  return a + b;
}
std::uint64_t multiply(std::uint64_t a, std::uint64_t b) {
  require(b == 0 || a <= UINT64_MAX / b, "ledger overflow");
  return a * b;
}
void fields(const Json& value, std::initializer_list<const char*> names, const std::string& what) {
  require(value.is_object() && value.size() == names.size(), what + " field set differs");
  for (const auto* name : names) require(value.contains(name), what + " is missing " + name);
}
const std::string& text(const Json& value, const char* what) {
  require(value.is_string() && !value.get_ref<const std::string&>().empty(), std::string(what) + " must be a string");
  return value.get_ref<const std::string&>();
}
void same(const Json& a, const Json& b, const std::string& why) { require(canonical_sha(a) == canonical_sha(b), why); }
bool contains(std::span<const std::string_view> values, std::string_view value) {
  return std::find(values.begin(), values.end(), value) != values.end();
}
std::string file_bytes(const fs::path& path) {
  require(fs::is_regular_file(path), "not a regular file: " + path.string());
  std::ifstream stream(path, std::ios::binary);
  require(static_cast<bool>(stream), "cannot read " + path.string());
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

TpGroupTarget target_from_json(const Json& value) {
  auto base = value;
  base.erase("overlay");
  base.erase("pipeline");
  fields(base, {"schema_version", "kind", "tp_world", "architecture_profile", "model_id", "source_revision",
                 "source_layout_sha256", "served_model", "build_plan_sha256", "kernel_id", "layout_id",
                 "layout_sha256", "quantization_id", "target_sm", "code_arch", "block_bytes", "package_sha256",
                 "activation_sha256", "profile_sha256", "release_build_id"},
         "document");
  require(unsigned_integer(value.at("schema_version")) && value.at("schema_version") == 1 &&
              value.at("kind") == tp_group_target_kind,
          "schema/kind differs");
  TpGroupTarget t;
  t.tp_world = static_cast<std::uint32_t>(u64(value.at("tp_world"), "tp_world"));
  // World 2 is the pair target (target_manifest.hpp); this schema is the TP4 group.
  require(t.tp_world == tp4::world, "tp_world must be 4");
  t.architecture_profile = text(value.at("architecture_profile"), "architecture_profile");
  t.model_id = text(value.at("model_id"), "model_id");
  t.source_revision = text(value.at("source_revision"), "source_revision");
  t.served_model = text(value.at("served_model"), "served_model");
  t.kernel_id = text(value.at("kernel_id"), "kernel_id");
  t.layout_id = text(value.at("layout_id"), "layout_id");
  t.quantization_id = text(value.at("quantization_id"), "quantization_id");
  t.target_sm = text(value.at("target_sm"), "target_sm");
  t.code_arch = text(value.at("code_arch"), "code_arch");
  for (const auto& [name, target] : {std::pair{"source_layout_sha256", &t.source_layout_sha256},
                                     std::pair{"build_plan_sha256", &t.build_plan_sha256},
                                     std::pair{"layout_sha256", &t.layout_sha256},
                                     std::pair{"release_build_id", &t.release_build_id}}) {
    require(hex64(value.at(name)), std::string(name) + " must be a SHA-256");
    *target = value.at(name).get<std::string>();
  }
  t.block_bytes = u64(value.at("block_bytes"), "block_bytes");
  for (const auto& [name, target] : {std::pair{"package_sha256", &t.package_sha256},
                                     std::pair{"activation_sha256", &t.activation_sha256},
                                     std::pair{"profile_sha256", &t.profile_sha256}}) {
    const auto& rows = value.at(name);
    require(rows.is_array() && rows.size() == t.tp_world, std::string(name) + " needs one digest per rank");
    for (const auto& row : rows) {
      require(hex64(row), std::string(name) + " rank digest differs");
      target->push_back(row.get<std::string>());
    }
  }
  const auto& format = tp4::expert_format;
  require(t.architecture_profile == tp4::architecture_profile && t.model_id == tp4::model_id &&
              t.source_revision == tp4::source_revision,
          "TP4 serves the official 1017 checkpoint only");
  require(t.kernel_id == format.kernel_id && t.layout_id == format.layout_id &&
              t.quantization_id == format.quantization_id && t.block_bytes == format.slot_bytes,
          "routed Expert format is not the admitted colsplit4 format (" + std::string(format.kernel_id) + ")");
  require(t.target_sm == "sm_121" && t.code_arch == "sm_121a", "target architecture differs");
  if (value.contains("overlay")) {
    const auto& overlay = value.at("overlay");
    fields(overlay, {"model_id", "revision", "filename", "sha256", "resident_pack_sha256"}, "overlay");
    require(overlay.at("model_id") == "drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated" &&
                overlay.at("revision") == "1aa2ab915d75d7686ce28274877e764769552662" &&
                overlay.at("filename") == "wo_b_l10_35_1017.safetensors" &&
                overlay.at("sha256") == "88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864",
            "overlay is not the pinned 1017 patch");
    const auto& packs = overlay.at("resident_pack_sha256");
    require(packs.is_array() && packs.size() == 4, "overlay needs four resident packs");
    for (const auto& pin : packs) {
      require(hex64(pin), "overlay resident digest differs");
      t.overlay_resident_sha256.push_back(pin.get<std::string>());
    }
    t.overlay_sha256 = overlay.at("sha256").get<std::string>();
  }
  if (value.contains("pipeline")) {
    const auto& pipeline = value.at("pipeline");
    fields(pipeline, {"stages", "stage", "layer_begin", "layer_end"}, "pipeline");
    const auto number = [&](const char* name) {
      const auto n = u64(pipeline.at(name), name);
      require(n <= tp4::layers, std::string("pipeline ") + name + " out of range");
      return static_cast<std::uint32_t>(n);
    };
    t.pipeline = {number("stages"), number("stage"), number("layer_begin"), number("layer_end")};
    // Absent is the one spelling of the whole model.
    require(t.pipeline.stages >= 2, "pipeline needs at least two stages (omit it for the whole model)");
    for (std::uint32_t rank = 0; rank < t.tp_world; ++rank) {
      try {
        validate_pipeline_placement(tp_group_placement(t, rank));
      } catch (const std::exception& error) {
        require(false, error.what());
      }
    }
  }
  t.sha256 = canonical_sha(value);
  return t;
}

// rule_h.derive_rule_h over a validated memory budget (rule_h.py).
struct RuleH final {
  Json document;
  TpGroupRankBudget numbers;
};
RuleH derive_rule_h(const Json& budget, std::uint64_t mem_total) {
  fields(budget, {"schema_version", "kind", "model_index_sha256", "plan_sha256", "tp_rank", "slot_bytes",
                  "minimum_slots", "maximum_slots", "stream_slots", "external_baseline_bytes", "os_floor_bytes", "terms"},
         "memory budget");
  require(u64(budget.at("schema_version"), "budget schema") == 1 && budget.at("kind") == "mirage-memory-budget-rule-h-v1",
          "memory budget kind differs");
  const auto slot = u64(budget.at("slot_bytes"), "slot_bytes"), minimum = u64(budget.at("minimum_slots"), "minimum_slots");
  const auto maximum = u64(budget.at("maximum_slots"), "maximum_slots"), stream = u64(budget.at("stream_slots"), "stream_slots");
  const auto floor = u64(budget.at("os_floor_bytes"), "os_floor_bytes");
  const auto external = u64(budget.at("external_baseline_bytes"), "external_baseline_bytes");
  require(slot > 0 && minimum > 0 && floor > 0 && add(minimum, stream) <= maximum, "Rule H slot bounds differ");
  const auto& terms = budget.at("terms");
  require(terms.is_array() && !terms.empty(), "memory budget has no terms");
  Json all = Json::array();
  std::set<std::string> names;
  for (const auto& term : terms) {
    fields(term, {"name", "bytes", "source", "loader_ledger", "steady_state", "note"}, "Rule H term");
    const auto name = text(term.at("name"), "term name");
    require(names.insert(name).second && name != "expert_streaming_ring", "Rule H term repeated or reserved: " + name);
    static_cast<void>(u64(term.at("bytes"), "term bytes"));
    const auto& source = term.at("source");
    require((source == "package" || source == "plan" || source == "declared" || source == "measured") &&
                term.at("loader_ledger").is_boolean() && term.at("steady_state").is_boolean() && term.at("note").is_string(),
            "Rule H term malformed: " + name);
    all.push_back(term);
  }
  all.push_back(Json{{"name", "expert_streaming_ring"}, {"bytes", multiply(stream, slot)}, {"source", "declared"},
                     {"loader_ledger", true}, {"steady_state", true},
                     {"note", std::to_string(stream) + " ring slots in the Expert Arena"}});
  std::uint64_t steady = 0, outside = 0;
  for (const auto& term : all) {
    if (!term.at("steady_state").get<bool>()) continue;
    steady = add(steady, term.at("bytes").get<std::uint64_t>());
    if (!term.at("loader_ledger").get<bool>()) outside = add(outside, term.at("bytes").get<std::uint64_t>());
  }
  require(mem_total > add(floor, external) && mem_total - floor - external > steady,
          "Rule H: MemTotal - floor - X_ext cannot hold the fixed terms");
  const auto available = mem_total - floor - external;
  const auto slots = std::min(maximum - stream, (available - steady) / slot);
  require(slots >= minimum, "Rule H: only " + std::to_string(slots) + " Expert slots fit");
  RuleH result;
  auto& n = result.numbers;
  n.mem_total_bytes = mem_total;
  n.os_floor_bytes = floor;
  n.external_baseline_bytes = external;
  n.available_bytes = available;
  n.fixed_steady_state_bytes = steady;
  n.outside_loader_bytes = outside;
  n.expert_slots = slots;
  n.stream_slots = stream;
  n.slot_bytes = slot;
  n.expert_arena_bytes = slots * slot;
  n.headroom_bytes = available - steady - n.expert_arena_bytes;
  n.cuda_uma_ceiling_bytes = available - outside;
  result.document = Json{{"mem_total_bytes", mem_total}, {"os_floor_bytes", floor}, {"external_baseline_bytes", external},
                         {"available_bytes", available}, {"fixed_steady_state_bytes", steady}, {"expert_slots", slots},
                         {"stream_slots", stream}, {"expert_arena_bytes", n.expert_arena_bytes}, {"slot_bytes", slot},
                         {"headroom_bytes", n.headroom_bytes}, {"cuda_uma_ceiling_bytes", n.cuda_uma_ceiling_bytes},
                         {"terms", all}};
  return result;
}

const Json* term(const Json& budget, std::string_view name) {
  for (const auto& row : budget.at("terms"))
    if (row.at("name") == name) return &row;
  return nullptr;
}

// The rank Plan: TP4 graph, rank-local kernels, colsplit4 routed domains.
void validate_plan(const Json& plan, const TpGroupTarget& target, std::uint32_t rank) {
  const auto geometry = tp_group_stage_geometry(target);
  const auto& identity = plan.at("identity");
  const auto variant = target.pipelined()
      ? tp4::stage_graph_variant(target.pipeline.stages, target.pipeline.stage, rank)
      : std::string(tp4::graph_variant_prefix) + std::to_string(rank);
  require(identity.at("model_id") == target.model_id && identity.at("revision") == target.source_revision &&
              identity.at("source_layout_sha256") == target.source_layout_sha256 &&
              identity.at("graph_variant") == variant &&
              identity.at("target_sm") == target.target_sm,
          "rank Plan identity is not the TP4 graph of rank " + std::to_string(rank));
  require(u64(plan.at("limits").at("max_positions"), "max_positions") == tp4::positions &&
              u64(plan.at("limits").at("max_sessions"), "max_sessions") == 1,
          "rank Plan lane/positions differ");
  const auto& domains = plan.at("routed_domains");
  require(domains.is_array() && domains.size() == geometry.layers(),
          "rank Plan needs " + std::to_string(geometry.layers()) + " routed domains");
  std::set<std::uint64_t> layers;
  for (const auto& domain : domains)
    require(layers.insert(u64(domain.at("layer_id"), "layer_id")).second && domain.at("layer_id") < geometry.layer_end &&
                domain.at("layer_id") >= geometry.layer_begin &&
                u64(domain.at("expert_count"), "expert_count") == tp4::experts &&
                u64(domain.at("owned_expert_start"), "owned_expert_start") == 0 &&
                u64(domain.at("owned_expert_count"), "owned_expert_count") == tp4::experts &&
                domain.at("expert_kernel_id") == target.kernel_id && domain.at("quantization_id") == target.quantization_id,
            "routed domain is not colsplit4 (every rank holds its rows of all 384 Experts)");
  std::size_t attention = 0, embedding = 0, lm_head = 0, engram = 0, routed = 0;
  const std::array<std::string_view, 4> attention_ids = tp4::attention_kernels;
  for (const auto& node : plan.at("nodes")) {
    const auto& kernel = text(node.at("kernel_id"), "node kernel_id");
    require(kernel.find("tp2_local") == std::string::npos && kernel != "deepseek_v41.fp8_shared_expert.v1",
            "rank Plan contains a TP2 node kernel: " + kernel);
    if (kernel.starts_with("deepseek_v41.attention.")) {
      require(contains(attention_ids, kernel), "attention kernel is not a TP4 rank-local kernel: " + kernel);
      ++attention;
    }
    if (kernel.starts_with("deepseek_v41.embedding.")) {
      require(kernel == tp4::embedding_kernel, "embedding kernel differs: " + kernel);
      ++embedding;
    }
    if (kernel.starts_with("deepseek_v41.lm_head.")) {
      require(kernel == tp4::lm_head_kernel, "LM head kernel differs: " + kernel);
      ++lm_head;
    }
    if (kernel.starts_with("deepseek_v41.engram_streamed.")) {
      require(kernel == tp4::engram_kernel, "Engram kernel differs: " + kernel);
      ++engram;
    }
    if (node.contains("node_kind") && node.at("node_kind") == "routed-expert") {
      require(kernel == target.kernel_id, "routed node kernel differs: " + kernel);
      ++routed;
    }
  }
  require(attention == geometry.layers() && embedding == (geometry.embedding ? 1U : 0U) &&
              lm_head == (geometry.lm_head ? 1U : 0U) && engram == geometry.engram_nodes && routed == geometry.layers(),
          target.pipelined()
              ? "stage Plan node inventory differs from layers [" + std::to_string(geometry.layer_begin) + "," +
                    std::to_string(geometry.layer_end) + ")"
              : std::string("rank Plan node inventory differs (40 attention, 1 embedding, 1 LM head, 2 Engram, 40 routed)"));
}

void validate_expert_index(const Json& index, const TpGroupTarget& target, std::uint32_t rank) {
  const auto& format = tp4::expert_format;
  const auto slot = target.block_bytes, useful = format.useful_bytes.at(rank);
  const auto geometry = tp_group_stage_geometry(target);
  require(index.at("owner") == "rank" + std::to_string(rank) && index.at("kernel_id") == target.kernel_id &&
              index.at("quantization_id") == target.quantization_id &&
              u64(index.at("arena_slot_bytes"), "arena_slot_bytes") == slot &&
              u64(index.at("pack_bytes"), "pack_bytes") == multiply(geometry.expert_blocks, slot) &&
              index.at("quantization").at("layout_sha256") == target.layout_sha256,
          "colsplit4 Expert index identity/geometry differs");
  const auto& blocks = index.at("blocks");
  require(blocks.is_array() && blocks.size() == geometry.expert_blocks,
          target.pipelined() ? "colsplit4 Expert index needs " + std::to_string(geometry.expert_blocks) + " blocks"
                             : std::string("colsplit4 Expert index needs 15,360 blocks"));
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const auto& block = blocks[i];
    require(u64(block.at("layer_id"), "layer_id") == geometry.layer_begin + i / tp4::experts &&
                u64(block.at("expert_id"), "expert_id") == i % tp4::experts &&
                u64(block.at("stored_bytes"), "stored_bytes") == slot &&
                u64(block.at("useful_bytes"), "useful_bytes") == useful &&
                u64(block.at("padding_bytes"), "padding_bytes") == slot - useful,
            "colsplit4 block " + std::to_string(i) + " differs from rank " + std::to_string(rank) + "'s cut");
  }
}

// A4 (docs/plans/2026-10-27-a4-paged-experts.md): the profile's Expert
// residency. Full: every one of the 15,360 blocks resident (the only mode
// before A4). Paged: slot_count S with one layer <= S < 15,360; the geometry
// checks below then use S (pool slots, queue depth, Arena, Rule H's slots).
struct ExpertResidency final {
  bool full{true};
  std::uint64_t slots{tp4::expert_blocks};
};
// `blocks`: the stage's colsplit4 block count (15,360 for the whole model).
ExpertResidency expert_residency(const Json& profile, std::uint64_t blocks) {
  const auto& full = profile.at("full_expert_residency");
  require(full.is_boolean(), "TP4 profile full_expert_residency differs");
  const ExpertResidency residency{full.get<bool>(), u64(profile.at("slot_count"), "slot_count")};
  require(residency.full ? residency.slots == blocks
                         : residency.slots >= tp4::stream_slots && residency.slots < blocks,
          "TP4 profile residency differs (full: every block of the stage; paged: one layer .. blocks - 1)");
  return residency;
}

// Returns the admitted prewarm block count.
std::uint64_t validate_activation(const Json& activation, const Json& plan, const TpGroupTarget& target,
                                  std::uint32_t rank, const TpGroupRankBudget& rule,
                                  const ExpertResidency& residency) {
  fields(activation, {"schema_version", "runtime_abi", "target", "model_package_dir", "binding_receipt",
                      "model_index_sha256", "limits", "expert_pools", "io", "integrity"},
         "activation");
  same(activation.at("target"), plan.at("identity"), "activation target is not the rank Plan");
  require(activation.at("model_index_sha256") == target.package_sha256.at(rank) &&
              activation.at("model_package_dir") == "model" && activation.at("binding_receipt") == "binding.json",
          "activation package binding differs");
  same(activation.at("limits"), Json{{"sessions", 1}, {"positions", tp4::positions},
                                     {"cuda_uma_ceiling_bytes", rule.cuda_uma_ceiling_bytes}},
       "activation limits differ from the rank's Rule H");
  const auto geometry = tp_group_stage_geometry(target);
  const auto blocks = geometry.expert_blocks;
  // A stage's pool: its own layers' Windows (one demand slot per layer) and
  // the stage profile's ring (0 or one layer); the whole model: today's.
  const auto demand = target.pipelined() ? 1 + geometry.layers() + tp4::verify_span_sets : tp4::demand_slots;
  const auto stream = rule.stream_slots;
  const std::string full_pool =
      target.pipelined() ? "activation Expert pool must hold and prewarm the stage's " + std::to_string(blocks) +
                               " colsplit4 blocks"
                         : std::string("activation Expert pool must hold and prewarm all 15,360 colsplit4 blocks");
  const auto& pools = activation.at("expert_pools");
  require(pools.is_array() && pools.size() == 1 && pools[0].is_object() && pools[0].contains("prewarm_blocks"),
          "activation Expert pool differs");
  const auto prewarm = u64(pools[0].at("prewarm_blocks"), "prewarm_blocks");
  require(residency.full ? prewarm == blocks : prewarm <= residency.slots,
          residency.full ? full_pool : "activation paged Expert pool prewarms more blocks than it holds");
  same(pools,
       Json::array({Json{{"pool_id", "text-routed"}, {"kernel_id", target.kernel_id},
                         {"quantization_id", target.quantization_id}, {"slots", residency.slots},
                         {"stream_slots", stream}, {"demand_slots", demand},
                         {"prewarm_blocks", prewarm}}}),
       residency.full ? full_pool : "activation paged Expert pool differs from its profile");
  same(activation.at("io"), Json{{"mode", "io-uring-direct"}, {"queue_depth", residency.slots + stream},
                                 {"register_files", true}, {"register_buffers", "disabled"}},
       "activation I/O differs");
  same(activation.at("integrity"), Json{{"activation", "verified-model-binding"}, {"fault", "retained-fd"}},
       "activation integrity differs");
  return prewarm;
}

TpGroupRankBudget admit(NativeReadSet& reads, const fs::path& activation_path, const TpGroupTarget& target,
                        std::uint32_t rank, std::uint64_t host_mem_total) {
  require(rank < target.tp_world, "rank " + std::to_string(rank) + " is outside the group");
  const auto geometry = tp_group_stage_geometry(target);
  // Engram rows and the frontend: rank 0 of stage 0 only.
  const bool engram_owner = rank == 0 && geometry.embedding;
  const auto stage = activation_path.parent_path();
  const auto doc = [&](const fs::path& path) { return mirage::detail::parse_strict_json(reads.bytes(path)); };
  const auto bytes_sha = [&](const fs::path& path) { return mirage::detail::sha256_hex(reads.bytes(path)); };
  require(bytes_sha(activation_path) == target.activation_sha256.at(rank), "activation bytes differ from the target");
  const auto model_index_path = stage / "model" / "model.index.json";
  require(bytes_sha(model_index_path) == target.package_sha256.at(rank), "model index bytes differ from the target");
  const auto activation = doc(activation_path), model = doc(model_index_path);
  if (!target.overlay_sha256.empty()) {
    const auto path = stage / "model/resident/index.json";
    require(model.at("resident").at("relative_path") == "resident/index.json" &&
                model.at("resident").at("index_sha256") == bytes_sha(path) &&
                doc(path).at("pack_sha256") == target.overlay_resident_sha256.at(rank),
            "overlay resident pack differs from target");
  }
  const auto plan_sha = bytes_sha(stage / "model" / "plan.json");
  const auto plan = doc(stage / "model" / "plan.json");
  validate_plan(plan, target, rank);

  // Build control: the frozen TP4 Build plan of the official checkpoint.
  const auto control = doc(stage / "control.json");
  require(control.at("kind") == "deepseek-v41-tp4-rank-build-control" && u64(control.at("tp_world"), "tp_world") == 4 &&
              u64(control.at("tp_rank"), "tp_rank") == rank && control.at("build_plan_sha256") == target.build_plan_sha256 &&
              control.at("model_plan_sha256") == plan_sha && control.at("model_id") == target.model_id &&
              control.at("revision") == target.source_revision &&
              control.at("source_layout_sha256") == target.source_layout_sha256 &&
              control.at("host") == tp4::hosts.at(rank) &&
              u64(control.at("max_positions"), "max_positions") == tp4::positions,
          "build control differs from the target");
  const auto pipeline_json = [&] {
    return Json{{"stages", target.pipeline.stages}, {"stage", target.pipeline.stage},
                {"layer_begin", target.pipeline.layer_begin}, {"layer_end", target.pipeline.layer_end}};
  };
  if (target.pipelined())
    require(control.contains("pipeline") && canonical_sha(control.at("pipeline")) == canonical_sha(pipeline_json()),
            "build control is not this pipeline stage");

  // Model index: Plan and Expert pins; Engram artifacts on rank 0 only.
  const auto owner = "rank" + std::to_string(rank);
  const auto expert_path = "experts/" + owner + "/index.json";
  require(model.at("identity") == plan.at("identity") && model.at("plan").at("relative_path") == "plan.json" &&
              model.at("plan").at("index_sha256") == plan_sha && model.at("experts").is_array() &&
              model.at("experts").size() == 1 && model.at("experts")[0].at("owner") == owner &&
              model.at("experts")[0].at("relative_path") == expert_path &&
              model.at("experts")[0].at("index_sha256") == bytes_sha(stage / "model" / expert_path) &&
              u64(model.at("totals").at("expert_blocks"), "expert_blocks") == geometry.expert_blocks,
          "model index Plan/Expert pins differ");
  std::set<std::string> artifacts;
  if (model.contains("artifacts"))
    for (const auto& artifact : model.at("artifacts")) artifacts.insert(text(artifact.at("artifact_id"), "artifact_id"));
  const std::set<std::string> engram{"engram.layer1.rows.descriptor", "engram.layer1.rows.shard",
                                     "engram.layer14.rows.descriptor", "engram.layer14.rows.shard"};
  require(engram_owner ? artifacts == engram : artifacts.empty(),
          target.pipelined() ? std::string("Engram row stores belong to rank 0 of stage 0 only")
                             : std::string("Engram row stores belong to rank 0 only (the other ranks contribute +0)"));
  validate_expert_index(doc(stage / "model" / expert_path), target, rank);

  // Profile (deepseek_v41_tp_profile.py): self digest, pinned by the target.
  auto profile = doc(stage / "tp4-profile.json");
  const auto profile_sha = profile.at("profile_sha256");
  profile.erase("profile_sha256");
  require(profile_sha == canonical_sha(profile) && profile_sha == target.profile_sha256.at(rank),
          "TP4 profile digest differs from the target");
  // A stage profile (A1's deepseek_v41_tp4_pipeline.derive_tp4_stage_profile)
  // may shrink the ring to 0 and the banks to 1..3 so two stage processes
  // share one Spark; the whole model keeps today's 384 and 3.
  // A3: a paged rank (several rank processes on one host) may hold 1..3 banks too.
  const bool paged_profile = profile.contains("full_expert_residency") && profile.at("full_expert_residency") == false;
  // S1: a paged P = 1 pool may stream through a two-layer ring (768), so layer
  // L+1's prefill reads overlap layer L's compute; a full pool keeps today's 384.
  const bool paged_ring = paged_profile && !target.pipelined();
  const auto stream =
      target.pipelined() || paged_ring ? u64(profile.at("stream_slots"), "stream_slots") : tp4::stream_slots;
  const auto banks = target.pipelined() || paged_profile ? u64(profile.at("resident_states"), "resident_states")
                                                         : tp4::resident_states;
  if (paged_ring)
    require(stream == tp4::stream_slots || stream == 2 * tp4::stream_slots,
            "paged stream slots must be one or two layers (384 or 768)");
  else
    require(stream == 0 || stream == tp4::stream_slots, "stage stream slots must be 0 or 384");
  require(banks >= 1 && banks <= tp4::resident_states, "stage resident banks must be 1..3");
  require(u64(profile.at("schema_version"), "profile schema") == 1 &&
              profile.at("kind") == (target.pipelined() ? "deepseek-v41-tp4-stage-profile" : "deepseek-v41-tp4-rank-profile") &&
              u64(profile.at("tp_world"), "tp_world") == 4 && u64(profile.at("tp_rank"), "tp_rank") == rank &&
              profile.at("host") == tp4::hosts.at(rank) && profile.at("attention_profile") == "flash_1017_v1" &&
              profile.at("kernel_layout_sha256") == target.layout_sha256 &&
              u64(profile.at("positions"), "positions") == tp4::positions &&
              u64(profile.at("expert_block_count"), "expert_block_count") == geometry.expert_blocks &&
              u64(profile.at("slot_bytes"), "slot_bytes") == target.block_bytes &&
              u64(profile.at("stream_slots"), "stream_slots") == stream,
          "TP4 profile identity/geometry differs");
  if (target.pipelined())
    require(profile.contains("pipeline") && canonical_sha(profile.at("pipeline")) == canonical_sha(pipeline_json()),
            "TP4 profile is not this pipeline stage");
  const auto residency = expert_residency(profile, geometry.expert_blocks);
  same(profile.at("activation"), activation, "profile activation differs from activation.json");
  require(profile.at("activation_sha256") == canonical_sha(activation), "profile activation digest differs");
  const auto budget = doc(stage / "memory-budget.json");
  same(profile.at("memory_budget"), budget, "profile memory budget differs from memory-budget.json");
  require(profile.at("memory_budget_sha256") == canonical_sha(budget), "profile memory budget digest differs");

  // Budget: this package, this rank, colsplit4 slots, the TP4 reserves.
  require(budget.at("model_index_sha256") == target.package_sha256.at(rank) && budget.at("plan_sha256") == plan_sha &&
              u64(budget.at("tp_rank"), "tp_rank") == rank && u64(budget.at("slot_bytes"), "slot_bytes") == target.block_bytes &&
              u64(budget.at("minimum_slots"), "minimum_slots") == tp4::stream_slots &&
              u64(budget.at("stream_slots"), "stream_slots") == stream &&
              (residency.full ? u64(budget.at("maximum_slots"), "maximum_slots") == geometry.expert_blocks + stream
                              : u64(budget.at("maximum_slots"), "maximum_slots") >= residency.slots + stream &&
                                    u64(budget.at("maximum_slots"), "maximum_slots") <=
                                        geometry.expert_blocks + stream) &&
              u64(budget.at("os_floor_bytes"), "os_floor_bytes") == tp4::os_floor_bytes &&
              // A stage charges its co-located stage processes (co-tenants)
              // to its external baseline; only rank 0 of stage 0 runs the
              // frontend (3 GB), every other stage rank declares 2 GB. A3: a
              // paged rank charges the other rank processes of its host the same way.
              (target.pipelined()
                   ? u64(budget.at("external_baseline_bytes"), "external_baseline_bytes") >=
                         tp4::external_baseline_bytes.at(engram_owner ? 0 : 1) + tp4::additional_host_reserve_bytes
                   : residency.full
                         ? u64(budget.at("external_baseline_bytes"), "external_baseline_bytes") ==
                               tp4::external_baseline_bytes.at(rank) + tp4::additional_host_reserve_bytes
                         : u64(budget.at("external_baseline_bytes"), "external_baseline_bytes") >=
                               tp4::external_baseline_bytes.at(rank) + tp4::additional_host_reserve_bytes),
          "memory budget geometry/reserves differ");
  const auto* collectives = term(budget, tp4::collectives_term);
  require(collectives != nullptr && collectives->at("steady_state") == true &&
              u64(collectives->at("bytes"), "collectives") >= tp4::r4_staging_bytes,
          "memory budget must declare cuda_context_collectives covering the R4 staging (world x 8 MiB)");
  // tp4::resident_states resident 1,048,576-position banks (the cursor
  // frontend's histories; world 4 has no parked side-slot mode).
  const auto* bank = term(budget, "runtime_state_bank");
  // (side_positions stays positive: deepseek_v41_memory_budget requires it.)
  require(bank != nullptr && bank->at("steady_state") == true && u64(bank->at("bytes"), "runtime_state_bank") > 0 &&
              u64(profile.at("side_slots"), "side_slots") == 0 &&
              u64(profile.at("resident_states"), "resident_states") == banks,
          "TP4 serves " + std::to_string(banks) +
              " resident banks: the budget needs runtime_state_bank, resident_states=" +
              std::to_string(banks) + " and side_slots=0");
  // M5: the DSpark drafter reserve, the pinned value, recorded consistently in
  // the budget, the derivation inputs and the totals.
  const auto* reserve = term(budget, tp4::dspark_reserve_term);
  // Pipeline stages run no drafter (module A2 refuses speculation across
  // stages): the stage term is 0 (or absent); A6 may pin it on the last stage.
  if (target.pipelined()) {
    const auto bytes = reserve != nullptr ? u64(reserve->at("bytes"), "dspark_drafter_reserve") : 0;
    require((reserve == nullptr || reserve->at("steady_state") == true) &&
                (bytes == 0 || (bytes == tp4::dspark_reserve_bytes && geometry.lm_head)) &&
                u64(profile.at("totals").at("dspark_reserve_bytes"), "totals dspark_reserve_bytes") == bytes,
            "stage DSpark reserve differs (0, or the pin on the last stage)");
  } else if (!residency.full) {
    // A paged rank refuses DSpark (A4): its reserve is the pin or 0 (A3 virtual
    // ranks give it to the Expert pool), recorded consistently.
    const auto bytes = reserve != nullptr ? u64(reserve->at("bytes"), "dspark_drafter_reserve") : 0;
    require(reserve != nullptr && reserve->at("steady_state") == true &&
                (bytes == 0 || bytes == tp4::dspark_reserve_bytes) &&
                u64(profile.at("derivation_inputs").at("dspark_reserve_bytes"), "dspark_reserve_bytes") == bytes &&
                u64(profile.at("totals").at("dspark_reserve_bytes"), "totals dspark_reserve_bytes") == bytes,
            "paged TP4 rank DSpark reserve differs (the pin " + std::to_string(tp4::dspark_reserve_bytes) + " or 0)");
  } else
  require(reserve != nullptr && reserve->at("steady_state") == true &&
              u64(reserve->at("bytes"), "dspark_drafter_reserve") == tp4::dspark_reserve_bytes &&
              u64(profile.at("derivation_inputs").at("dspark_reserve_bytes"), "dspark_reserve_bytes") ==
                  tp4::dspark_reserve_bytes &&
              u64(profile.at("totals").at("dspark_reserve_bytes"), "totals dspark_reserve_bytes") ==
                  tp4::dspark_reserve_bytes,
          "TP4 budget must reserve " + std::to_string(tp4::dspark_reserve_bytes) + " B for the DSpark drafter (" +
              std::string(tp4::dspark_reserve_term) + ")");
  const auto* engram_term = term(budget, "engram_row_cache");
  require(engram_term != nullptr &&
              u64(engram_term->at("bytes"), "engram_row_cache") == (engram_owner ? tp4::engram_row_cache_bytes : 0),
          "Engram row cache term differs (rank 0 only)");

  // Independent Rule H on the profile's MemTotal, which this host must have.
  const auto mem_total = u64(profile.at("derivation_inputs").at("mem_total_bytes"), "mem_total_bytes");
  require(host_mem_total >= mem_total, "host MemTotal " + std::to_string(host_mem_total) +
                                           " is below the profile's " + std::to_string(mem_total));
  auto rule = derive_rule_h(budget, mem_total);
  same(profile.at("rule_h"), rule.document, "profile Rule H differs from its independent derivation");
  require(rule.numbers.expert_slots == residency.slots,
          "rank " + std::to_string(rank) + " holds " + std::to_string(rule.numbers.expert_slots) + " of " +
              (target.pipelined() ? "the stage's " + std::to_string(geometry.expert_blocks)
                                  : std::string("15,360")) +
              " Expert blocks, its profile " + std::to_string(residency.slots) +
              (residency.full ? " (full residency keeps every block resident)" : " (paged)"));
  const auto& totals = profile.at("totals");
  require(u64(totals.at("mem_available_floor_bytes"), "floor") == tp4::mem_available_floor_bytes &&
              u64(totals.at("headroom_bytes"), "headroom") == rule.numbers.headroom_bytes &&
              u64(totals.at("expert_arena_bytes"), "arena") ==
                  multiply(residency.slots + stream, target.block_bytes),
          "profile totals differ from the Rule H derivation");
  rule.numbers.prewarm_blocks = validate_activation(activation, plan, target, rank, rule.numbers, residency);
  rule.numbers.full_expert_residency = residency.full;
  for (const auto* name : {"binding.json", "mounts.json"})
    require(fs::is_regular_file(stage / name), std::string("stage is missing ") + name);
  rule.numbers.rank = rank;
  rule.numbers.collectives_bytes = collectives->at("bytes").get<std::uint64_t>();
  rule.numbers.mem_available_floor_bytes = tp4::mem_available_floor_bytes;
  rule.numbers.expert_blocks = geometry.expert_blocks;
  rule.numbers.resident_states = banks;
  return rule.numbers;
}
}  // namespace

TpGroupStageGeometry tp_group_stage_geometry(const TpGroupTarget& target) {
  const auto& p = target.pipeline;
  TpGroupStageGeometry g;
  g.layer_begin = p.layer_begin;
  g.layer_end = p.layer_end;
  require(g.layer_begin < g.layer_end && g.layer_end <= tp4::layers, "pipeline layer range differs");
  g.expert_blocks = std::uint64_t{g.layers()} * tp4::experts;
  g.embedding = p.stage == 0;
  g.lm_head = p.stage + 1 == p.stages;
  for (const auto layer : pipeline_engram_layers)
    if (layer >= g.layer_begin && layer < g.layer_end) ++g.engram_nodes;
  return g;
}

PipelinePlacement tp_group_placement(const TpGroupTarget& target, std::uint32_t rank) {
  const auto& p = target.pipeline;
  return {p.stages, p.stage, target.tp_world, rank, p.layer_begin, p.layer_end};
}

bool is_tp_group_target(const fs::path& path) {
  const auto value = mirage::detail::parse_strict_json(file_bytes(path));
  return value.is_object() && value.contains("kind") && value.at("kind") == tp_group_target_kind;
}

TpGroupTarget read_tp_group_target(const fs::path& path) {
  return target_from_json(mirage::detail::parse_strict_json(file_bytes(path)));
}

std::array<std::byte, 32> tp_group_connection(const std::array<std::byte, 32>& nonce, const TpGroupTarget& target) {
  require(hex64(Json(target.sha256)), "target digest missing");
  mirage::detail::Sha256 hash;
  constexpr char domain[] = "mirage.v41.tp-group-connection.v1";
  hash.update(reinterpret_cast<const std::byte*>(domain), sizeof(domain));
  hash.update(nonce.data(), nonce.size());
  hash.update(reinterpret_cast<const std::byte*>(target.sha256.data()), target.sha256.size());
  return hash.finish();
}

TpGroupRankBudget admit_tp_group_rank(const fs::path& activation, const TpGroupTarget& target, std::uint32_t rank,
                                      std::uint64_t host_mem_total,
                                      const std::function<void(V41AttentionProfile)>& create_plugins) {
  NativeReadSet reads;
  const auto budget = admit(reads, activation, target, rank, host_mem_total);
  reads.verify();
  if (create_plugins) {
    create_plugins(V41AttentionProfile::flash_1017_v1);  // descriptors retained through registration
    reads.verify();
  }
  return budget;
}

std::uint64_t host_mem_total_bytes() {
  std::ifstream meminfo("/proc/meminfo");
  std::string key, unit;
  std::uint64_t value{};
  while (meminfo >> key >> value >> unit)
    if (key == "MemTotal:" && unit == "kB") return value * 1024;
  throw std::runtime_error("TP group target: /proc/meminfo has no MemTotal");
}

}  // namespace mirage::experiments::deepseek_v41::serve
