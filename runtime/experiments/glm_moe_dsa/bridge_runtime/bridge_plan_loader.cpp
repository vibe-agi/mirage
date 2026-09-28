#include "bridge_plan_loader.hpp"

#include "sha256.hpp"
#include "strict_json.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mirage::experiments::glm_moe_dsa::bridge_runtime {
namespace {
namespace candidate = model_runtime_candidate;
using Json = nlohmann::json;

void require(const bool condition, const char* reason) {
  if (!condition) throw std::invalid_argument(reason);
}

void digest(const std::string_view value) {
  require(value.size() == 64 &&
              value.find_first_not_of("0123456789abcdef") == std::string_view::npos,
          "Bridge expected SHA-256 is malformed");
}

std::size_t number(const Json& value) {
  require(value.is_number_unsigned() ||
              (value.is_number_integer() && value.get<std::int64_t>() >= 0),
          "Bridge artifact integer is negative or non-integral");
  const auto result = value.get<std::uint64_t>();
  require(result <= std::numeric_limits<std::size_t>::max(),
          "Bridge artifact integer overflows size_t");
  return static_cast<std::size_t>(result);
}

std::uint32_t number32(const Json& value) {
  const auto result = number(value);
  require(result <= std::numeric_limits<std::uint32_t>::max(),
          "Bridge artifact integer overflows uint32");
  return static_cast<std::uint32_t>(result);
}

ScalarType dtype(const Json& value) {
  const std::map<std::string, ScalarType> types{
      {"bf16", ScalarType::bf16}, {"fp32", ScalarType::fp32},
      {"fp8_e4m3", ScalarType::fp8_e4m3}, {"int32", ScalarType::int32},
      {"int64", ScalarType::int64}, {"uint8", ScalarType::uint8}};
  return types.at(value.get<std::string>());
}

std::array<std::int64_t, 4> axes(const Json& value) {
  require(value.is_array() && !value.empty() && value.size() <= 4,
          "Bridge artifact rank is unsupported");
  std::array<std::int64_t, 4> result{};
  for (std::size_t index = 0; index < value.size(); ++index) {
    const auto item = number(value[index]);
    require(item > 0 && item <= static_cast<std::uint64_t>(
                                     std::numeric_limits<std::int64_t>::max()),
            "Bridge artifact axis is outside int64");
    result[index] = static_cast<std::int64_t>(item);
  }
  return result;
}

using Ordinals = std::map<std::string, std::size_t>;

Ordinals ordinals(const Json& rows, const char* id) {
  require(rows.is_array(), "Bridge artifact records must be an array");
  Ordinals result;
  for (std::size_t index = 0; index < rows.size(); ++index) {
    const auto key = rows[index].at(id).get<std::string>();
    require(!key.empty() && key.find('\0') == std::string::npos &&
                result.emplace(key, index).second,
            "Bridge artifact record ID is empty or duplicated");
  }
  return result;
}

std::vector<std::size_t> resolve(const Json& ids, const Ordinals& mapping) {
  require(ids.is_array(), "Bridge references must be an array");
  std::vector<std::size_t> result;
  for (const auto& id : ids) result.push_back(mapping.at(id.get<std::string>()));
  return result;
}

void preserve_descriptors(const Json& artifact) {
  const auto& projection = artifact.at("projection");
  const auto& original = artifact.at("source_rows");
  require(projection.at("resident_operands") == original.at("resident_operands"),
          "Bridge extraction changed a Resident descriptor");
  for (const auto* collection : {"nodes", "buffers"}) {
    const auto& rows = projection.at(collection);
    const auto& source = original.at(collection);
    const auto& positions = artifact.at("source_ordinals").at(collection);
    require(rows.size() == source.size() && rows.size() == positions.size(),
            "Bridge source record cardinality differs");
    std::size_t prior = 0;
    for (std::size_t index = 0; index < rows.size(); ++index) {
      const auto position = number(positions[index]);
      require(index == 0 || position > prior, "Bridge source order changed");
      prior = position;
      auto left = rows[index];
      auto right = source[index];
      if (std::string_view(collection) == "nodes") {
        left.erase("dependencies");
        right.erase("dependencies");
      } else {
        for (const auto* field : {"storage", "initialization", "live_from",
                                   "live_through"}) {
          left.erase(field);
          right.erase(field);
        }
      }
      require(left == right, "Bridge extraction changed an executable descriptor");
    }
  }
}

}  // namespace

candidate::ActivatedModel load_bridge_plan(
    const std::filesystem::path& path, const std::string_view artifact_sha256,
    const std::string_view source_plan_sha256, candidate::ResidentImage resident,
    const std::span<const ResidentBindingV1> bindings) {
  digest(artifact_sha256);
  digest(source_plan_sha256);
  constexpr std::size_t maximum_bytes = 128 * 1024;
  std::ifstream stream(path, std::ios::binary);
  require(stream.is_open(), "Bridge artifact is missing");
  std::string payload(maximum_bytes + 1, '\0');
  stream.read(payload.data(), static_cast<std::streamsize>(payload.size()));
  require(!stream.bad(), "Bridge artifact read failed");
  payload.resize(static_cast<std::size_t>(stream.gcount()));
  require(!payload.empty() && payload.size() <= maximum_bytes,
          "Bridge artifact exceeds bounded reader");
  require(detail::sha256_hex(payload) == artifact_sha256,
          "Bridge artifact SHA-256 differs");
  const auto artifact = mirage::detail::parse_strict_json(payload);
  require(artifact.at("schema_version") == 1 &&
              artifact.at("kind") == "glm-moe-dsa-layer3-bridge-plan" &&
              artifact.at("status") == "extracted-not-executed" &&
              artifact.at("source_plan_sha256") == source_plan_sha256,
          "Bridge artifact source identity differs");
  require(artifact.at("boundary").at("state_fixture_buffers").empty(),
          "Bridge external state requires an explicit fixture-transfer contract");
  preserve_descriptors(artifact);
  const auto& input = artifact.at("projection");
  require(input.at("nodes").size() == 4 &&
              input.at("resident_operands").size() == 6 &&
              input.at("routed_domains").size() == 1 && bindings.size() == 6 &&
              input.at("buffers").size() <= 32,
          "Bridge artifact cardinality differs");
  const auto buffer_ids = ordinals(input.at("buffers"), "buffer_id");
  const auto view_ids = ordinals(input.at("resident_operands"), "view_id");
  const auto node_ids = ordinals(input.at("nodes"), "node_id");
  std::map<std::string, std::size_t> offsets;
  for (const auto& binding : bindings) {
    require(view_ids.contains(std::string(binding.view_id)) &&
                offsets.emplace(binding.view_id, binding.offset).second,
            "Bridge Resident index binding differs or is duplicated");
  }
  candidate::PlanSpec plan;
  plan.kernel_plugin_abi = number32(input.at("identity").at("kernel_plugin_abi"));
  plan.target_sm = input.at("identity").at("target_sm").get<std::string>();
  plan.max_sessions = number(input.at("limits").at("max_sessions"));
  plan.max_positions = number(input.at("limits").at("max_positions"));
  const std::map<std::string, candidate::BufferStorage> storage{
      {"input", candidate::BufferStorage::input},
      {"scratch", candidate::BufferStorage::scratch},
      {"output", candidate::BufferStorage::output}};
  for (const auto& row : input.at("buffers")) {
    require(row.at("shape").size() == row.at("element_strides").size(),
            "Bridge buffer shape/stride rank differs");
    plan.buffers.push_back(candidate::BufferSpec{
        row.at("buffer_id"), storage.at(row.at("storage")), dtype(row.at("dtype")),
        static_cast<std::uint32_t>(row.at("shape").size()), axes(row.at("shape")),
        axes(row.at("element_strides")), number(row.at("bytes")),
        number(row.at("alignment")), number(row.at("live_from")),
        number(row.at("live_through"))});
  }
  for (const auto& row : input.at("resident_operands")) {
    require(row.at("shape").size() == row.at("element_strides").size(),
            "Bridge Resident shape/stride rank differs");
    plan.resident_operands.push_back(candidate::ResidentOperandSpec{
        row.at("view_id"), offsets.at(row.at("view_id")), number(row.at("bytes")),
        dtype(row.at("dtype")), static_cast<std::uint32_t>(row.at("shape").size()),
        axes(row.at("shape")), axes(row.at("element_strides"))});
  }
  const std::map<std::string, candidate::NodeKind> kinds{
      {"resident", candidate::NodeKind::resident},
      {"router", candidate::NodeKind::router},
      {"routed-expert", candidate::NodeKind::routed_expert}};
  for (const auto& row : input.at("nodes")) {
    plan.nodes.push_back(candidate::NodeSpec{
        row.at("node_id"), kinds.at(row.at("node_kind")), row.at("operation_id"),
        row.at("kernel_id"), resolve(row.at("dependencies"), node_ids),
        resolve(row.at("inputs"), buffer_ids), resolve(row.at("outputs"), buffer_ids),
        resolve(row.at("mutable_state"), buffer_ids),
        resolve(row.at("resident_views"), view_ids), number(row.at("workspace_bytes")),
        number(row.at("workspace_alignment"))});
  }
  const auto& domain = input.at("routed_domains")[0];
  plan.routed_domains.push_back(candidate::RoutedDomainSpec{
      domain.at("domain_id"), number32(domain.at("layer_id")),
      node_ids.at(domain.at("router_node_id")), node_ids.at(domain.at("expert_node_id")),
      buffer_ids.at(domain.at("route_ids_buffer")),
      buffer_ids.at(domain.at("route_weights_buffer")),
      number32(domain.at("expert_id_start")), number32(domain.at("expert_count")),
      number(domain.at("top_k")), domain.at("expert_kernel_id"),
      domain.at("quantization_id"), 0});
  plan.output_buffers = resolve(input.at("output_buffers"), buffer_ids);
  return candidate::ActivatedModel{std::move(plan), std::move(resident)};
}

}  // namespace mirage::experiments::glm_moe_dsa::bridge_runtime
