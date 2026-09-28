#include "descriptor_preflight.hpp"
#include "sha256.hpp"
#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_contract.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mirage::experiments::full_target_runtime {
namespace {
using Json = nlohmann::json;
void require(bool value, const char* message) { if (!value) throw std::invalid_argument(message); }
const std::string& text(const Json& value) {
  require(value.is_string(), "descriptor identifier must be a string");
  const auto& result = value.get_ref<const std::string&>();
  require(!result.empty() && result.find('\0') == std::string::npos, "descriptor identifier is empty or contains NUL");
  return result;
}
std::size_t number(const Json& value) {
  require(value.is_number_unsigned() || (value.is_number_integer() && value.get<std::int64_t>() >= 0),
          "descriptor integer must be nonnegative and integral");
  const auto result = value.get<std::uint64_t>();
  require(result <= std::numeric_limits<std::size_t>::max(), "descriptor integer exceeds size_t");
  return static_cast<std::size_t>(result);
}
std::size_t add(std::size_t a, std::size_t b) {
  require(b <= std::numeric_limits<std::size_t>::max() - a, "descriptor size addition overflows");
  return a + b;
}
std::size_t multiply(std::size_t a, std::size_t b) {
  require(a == 0 || b <= std::numeric_limits<std::size_t>::max() / a, "descriptor size multiplication overflows");
  return a * b;
}
std::size_t alignment(const Json& value) {
  const auto result = number(value);
  require(result && (result & (result - 1)) == 0, "descriptor alignment is not a power of two");
  return result;
}
std::uint32_t number32(const Json& value) {
  const auto result = number(value);
  require(result <= UINT32_MAX, "routed domain integer exceeds uint32");
  return static_cast<std::uint32_t>(result);
}
RuntimeTensorDescriptorV1 tensor(const Json& row, const char* key) {
  constexpr std::array<std::pair<std::string_view, ScalarType>, 9> types{{
      {"fp32", ScalarType::fp32}, {"bf16", ScalarType::bf16}, {"fp16", ScalarType::fp16},
      {"fp8_e4m3", ScalarType::fp8_e4m3}, {"fp8_e5m2", ScalarType::fp8_e5m2},
      {"int8", ScalarType::int8}, {"uint8", ScalarType::uint8},
      {"int32", ScalarType::int32}, {"int64", ScalarType::int64}}};
  const auto& dtype = text(row.at("dtype"));
  const auto found = std::find_if(types.begin(), types.end(), [&](auto pair) { return pair.first == dtype; });
  require(found != types.end(), "compiler descriptor dtype is unsupported");
  const auto width = found->second == ScalarType::int64 ? 8U :
      found->second == ScalarType::fp32 || found->second == ScalarType::int32 ? 4U :
      found->second == ScalarType::bf16 || found->second == ScalarType::fp16 ? 2U : 1U;
  require(number(row.at("element_bytes")) == width, "descriptor element width differs from dtype");
  const auto& shape = row.at("shape"); const auto& strides = row.at("element_strides");
  require(shape.is_array() && !shape.empty() && shape.size() <= 4 && strides.is_array() &&
          shape.size() == strides.size(), "descriptor shape/stride rank differs");
  RuntimeTensorDescriptorV1 result{text(row.at(key)).c_str(), number(row.at("bytes")), found->second,
                                  static_cast<std::uint32_t>(shape.size()), {}, {}};
  std::size_t span = 1;
  for (std::size_t i = 0; i != shape.size(); ++i) {
    const auto extent = number(shape[i]), stride = number(strides[i]);
    require(extent && stride && extent <= INT64_MAX && stride <= INT64_MAX,
            "descriptor axes must fit positive int64");
    result.shape[i] = static_cast<std::int64_t>(extent);
    result.element_strides[i] = static_cast<std::int64_t>(stride);
    span = add(span, multiply(extent - 1, stride));
  }
  require(result.bytes && multiply(span, width) <= result.bytes, "descriptor physical span exceeds declared bytes");
  return result;
}
template<class Descriptor>
std::vector<Descriptor> select(const Json& ids, const std::map<std::string_view, Descriptor>& source) {
  require(ids.is_array(), "descriptor references must be an array");
  std::vector<Descriptor> result;
  result.reserve(ids.size());
  for (const auto& id : ids) result.push_back(source.at(text(id)));
  return result;
}
}  // namespace

Json preflight_descriptors(const Json& plan, const KernelRegistry& registry) {
  require(number(plan.at("schema_version")) == 1 && text(plan.at("plan_kind")) == "mirage-model-execution-plan" &&
          number(plan.at("identity").at("kernel_plugin_abi")) == kernel_plugin_abi_v1,
          "compiler Plan schema/kind/ABI differs");
  const auto& target = text(plan.at("identity").at("target_sm"));
  const auto& nodes = plan.at("nodes");
  require(nodes.is_array() && !nodes.empty() && plan.at("buffers").is_array() &&
          plan.at("resident_operands").is_array() && plan.at("routed_domains").is_array(),
          "compiler Plan descriptor arrays differ");
  std::map<std::string_view, const Json*> domains;
  for (const auto& domain : plan.at("routed_domains"))
    require(domains.emplace(text(domain.at("expert_node_id")), &domain).second,
            "compiler Plan repeats a routed Expert node");
  std::map<std::string_view, RuntimeTensorDescriptorV1> buffers;
  for (const auto& row : plan.at("buffers")) {
    auto value = tensor(row, "buffer_id");
    require(buffers.emplace(value.buffer_id, value).second, "compiler Plan repeats a buffer");
  }
  std::map<std::string_view, ResidentOperandDescriptorV1> operands;
  Json layout = Json::array();
  std::size_t cursor = 0, data_bytes = 0;
  // Same placement as resident_build._reconcile_journal: start at zero, then
  // align(cursor + length, 4096) after EVERY view, including the last one.
  for (const auto& row : plan.at("resident_operands")) {
    const auto t = tensor(row, "view_id");
    ResidentOperandDescriptorV1 value{t.buffer_id, cursor, t.bytes, t.dtype, t.rank, {}, {}};
    std::copy(std::begin(t.shape), std::end(t.shape), value.shape);
    std::copy(std::begin(t.element_strides), std::end(t.element_strides), value.element_strides);
    require(operands.emplace(value.view_id, value).second, "compiler Plan repeats a Resident view");
    layout.push_back({value.view_id, value.offset, value.bytes});
    cursor = add(add(cursor, value.bytes), 4095) / 4096 * 4096;
    data_bytes = add(data_bytes, value.bytes);
  }
  Json rows = Json::array();
  std::size_t resident_count = 0, routed_count = 0;
  std::set<std::string_view> node_ids;
  bool accepted = true;
  for (std::size_t ordinal = 0; ordinal != nodes.size(); ++ordinal) {
    const auto& node = nodes[ordinal];
    const auto& id = text(node.at("node_id")); const auto& kind = text(node.at("node_kind"));
    const auto& kernel = text(node.at("kernel_id"));
    try {
      require(node_ids.insert(id).second, "compiler Plan repeats a node ID");
      require(number(node.at("kernel_plugin_abi")) == kernel_plugin_abi_v1, "node ABI differs");
      const auto inputs = select(node.at("inputs"), buffers), outputs = select(node.at("outputs"), buffers);
      const auto state = select(node.at("mutable_state"), buffers);
      const auto weights = select(node.at("resident_views"), operands);
      const ResidentNodeDescriptorV1 descriptor{text(node.at("operation_id")).c_str(), kernel.c_str(), target.c_str(),
          number(node.at("workspace_bytes")), alignment(node.at("workspace_alignment")),
          inputs.data(), inputs.size(), outputs.data(), outputs.size(), state.data(), state.size(),
          weights.data(), weights.size()};
      const char* reason = nullptr;
      const char* provider = nullptr;
      const char* validation = nullptr;
      bool ok = false;
      if (kind == "resident" || kind == "router") {
        ++resident_count;
        require(!domains.contains(id), "routed domain targets a non-Expert node");
        validation = "resident-plugin-callback";
        const auto* binding = registry.find_resident(kernel);
        provider = binding ? binding->plugin.plugin_id : nullptr;
        ok = binding && binding->plugin.validate && binding->plugin.validate(&descriptor, &reason);
        if (!binding) reason = "registered Resident Kernel is absent";
      } else {
        require(kind == "routed-expert", "unsupported preflight node kind");
        ++routed_count;
        const auto& raw_domain = *domains.at(id);
        require(text(raw_domain.at("expert_kernel_id")) == kernel &&
                number(raw_domain.at("expert_kernel_plugin_abi")) == kernel_plugin_abi_v1,
                "routed domain Kernel/ABI differs from node");
        const RoutedDomainDescriptorV1 domain{number32(raw_domain.at("layer_id")),
            number32(raw_domain.at("expert_id_start")), number32(raw_domain.at("expert_count")),
            number(raw_domain.at("top_k"))};
        validation = "routed-production-static";
        const auto* binding = registry.find_routed_expert(kernel);
        provider = binding ? binding->plugin.plugin_id : nullptr;
        // An activation-scoped public callback cannot be called with nullptr
        // or a fake instance. These are the exact two static production checks
        // used by the model adapter and the real AOT backend respectively.
        ok = binding && plugins::glm_moe_dsa::RoutedExpertPluginV1::validate_node(&descriptor, &domain, &reason) &&
             backends::deepgemm_aot::routed::validate_node_contract(descriptor, domain, &reason);
        if (!binding) reason = "registered routed Kernel is absent";
      }
      accepted &= ok;
      rows.push_back({{"ordinal", ordinal}, {"node_id", id}, {"kernel_id", kernel}, {"node_kind", kind},
                      {"accepted", ok}, {"validation", validation},
                      {"plugin_id", provider ? Json(provider) : Json(nullptr)},
                      {"reason", ok ? "" : reason ? reason : "provider rejected descriptor without a reason"}});
    } catch (const std::exception& error) {
      throw std::invalid_argument("node " + id + " [" + kernel + "]: " + error.what());
    }
  }
  require(routed_count == domains.size(), "compiler Plan has an orphan routed domain");
  return {{"accepted", accepted}, {"node_count", nodes.size()}, {"resident_nodes", resident_count},
          {"routed_nodes", routed_count}, {"nodes", rows},
          {"planned_resident_layout", {{"alignment", 4096}, {"view_count", operands.size()},
              {"data_bytes", data_bytes}, {"pack_bytes", cursor},
              {"layout_sha256", detail::sha256_hex(layout.dump())},
              {"hash_encoding", "UTF-8 compact JSON array of [view_id,planned_offset,bytes] in Plan order"}}},
          {"scope", "planned-descriptor-validation-only"}, {"create_performed", false},
          {"launch_performed", false}, {"actual_package_verified", false},
          {"routed_instance_validated", false}};
}
}  // namespace mirage::experiments::full_target_runtime
