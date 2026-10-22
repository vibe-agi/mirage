#include "model_package_plan.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace mirage::model_runtime_candidate {
namespace {
using Json = nlohmann::json;
using Ordinals = std::map<std::string, std::size_t>;

void require(const bool condition, const char* reason) {
  if (!condition) throw std::invalid_argument(reason);
}

void fields(const Json& value, const std::initializer_list<std::string_view> names) {
  require(value.is_object() && value.size() == names.size(),
          "Model Package object has missing or unknown fields");
  for (const auto name : names) {
    require(value.contains(name), "Model Package object has missing or unknown fields");
  }
}

// Every required field, any of the optional ones, nothing else.
void fields(const Json& value, const std::initializer_list<std::string_view> names,
            const std::initializer_list<std::string_view> optional) {
  require(value.is_object(), "Model Package object has missing or unknown fields");
  std::size_t present = 0;
  for (const auto name : names) {
    require(value.contains(name), "Model Package object has missing or unknown fields");
  }
  for (const auto name : optional) present += value.contains(name) ? 1 : 0;
  require(value.size() == names.size() + present,
          "Model Package object has missing or unknown fields");
}

const std::string& identifier(const Json& value) {
  require(value.is_string(), "Model Package string has an invalid type");
  const auto& result = value.get_ref<const std::string&>();
  require(!result.empty() && result.find('\0') == std::string::npos,
          "Model Package string is empty or contains NUL");
  return result;
}

void digest(const Json& value) {
  const auto& result = identifier(value);
  require(result.size() == 64 &&
              result.find_first_not_of("0123456789abcdef") == std::string::npos,
          "Model Package SHA-256 is malformed");
}

std::uint64_t unsigned_integer(const Json& value) {
  require(value.is_number_unsigned() ||
              (value.is_number_integer() && value.get<std::int64_t>() >= 0),
          "Model Package integer is negative or non-integral");
  return value.get<std::uint64_t>();
}

std::size_t number(const Json& value) {
  const auto result = unsigned_integer(value);
  require(result <= std::numeric_limits<std::size_t>::max(),
          "Model Package integer exceeds size_t");
  return static_cast<std::size_t>(result);
}

std::size_t alignment(const Json& value) {
  const auto result = number(value);
  require(result != 0 && (result & (result - 1)) == 0,
          "Model Package alignment is not a power of two");
  return result;
}

std::size_t add(const std::size_t left, const std::size_t right) {
  require(right <= std::numeric_limits<std::size_t>::max() - left,
          "Model Package byte arithmetic overflows");
  return left + right;
}

std::size_t multiply(const std::size_t left, const std::size_t right) {
  require(right == 0 || left <= std::numeric_limits<std::size_t>::max() / right,
          "Model Package tensor byte arithmetic overflows");
  return left * right;
}

void relative_path(const Json& value) {
  const std::filesystem::path path(identifier(value));
  require(!path.is_absolute() && path != "." &&
              std::none_of(path.begin(), path.end(), [](const auto& part) {
                return part == "..";
              }), "Model Package path is not a safe relative path");
}

void validate_identity(const Json& value) {
  fields(value, {"model_id", "revision", "source_layout_sha256", "graph_sha256",
                 "graph_variant", "target_sm", "kernel_plugin_abi",
                 "checkpoint_storage_dtype", "compute_dtype", "accumulation_dtype",
                 "router_scoring_dtype", "tokenizer_sha256"});
  for (const auto* name : {"source_layout_sha256", "graph_sha256", "tokenizer_sha256"}) {
    digest(value.at(name));
  }
  for (const auto* name : {"model_id", "revision", "graph_variant",
                           "checkpoint_storage_dtype", "compute_dtype",
                           "accumulation_dtype", "router_scoring_dtype"}) {
    static_cast<void>(identifier(value.at(name)));
  }
  require(unsigned_integer(value.at("kernel_plugin_abi")) == kernel_plugin_abi_v1,
          "Model Package Kernel Plugin ABI is unsupported");
  const auto& sm = identifier(value.at("target_sm"));
  require(sm.size() >= 5 && sm.starts_with("sm_") &&
              sm.find_first_not_of("0123456789", 3) == std::string::npos,
          "Model Package target SM is malformed");
}

std::array<std::int64_t, 4> axes(const Json& value) {
  require(value.is_array() && !value.empty() && value.size() <= 4,
          "Model Package tensor rank is invalid");
  std::array<std::int64_t, 4> result{};
  for (std::size_t index = 0; index < value.size(); ++index) {
    const auto axis = number(value[index]);
    require(axis != 0 && axis <= static_cast<std::uint64_t>(
                                    std::numeric_limits<std::int64_t>::max()),
            "Model Package tensor axis exceeds positive int64");
    result[index] = static_cast<std::int64_t>(axis);
  }
  return result;
}

std::uint32_t number32(const Json& value) {
  const auto result = number(value);
  require(result <= std::numeric_limits<std::uint32_t>::max(),
          "Model Package integer exceeds uint32");
  return static_cast<std::uint32_t>(result);
}

ScalarType dtype(const Json& value) {
  // v1's positive integer element_bytes describes whole-byte scalar types.
  // Do not guess a packed-nibble encoding from a dtype name.
  constexpr std::pair<std::string_view, ScalarType> types[]{
      {"fp32", ScalarType::fp32}, {"bf16", ScalarType::bf16},
      {"fp16", ScalarType::fp16}, {"fp8_e4m3", ScalarType::fp8_e4m3},
      {"fp8_e5m2", ScalarType::fp8_e5m2}, {"int8", ScalarType::int8},
      {"uint8", ScalarType::uint8}, {"int32", ScalarType::int32},
      {"int64", ScalarType::int64}};
  const auto& name = identifier(value);
  for (const auto& [text, type] : types) {
    if (name == text) return type;
  }
  throw std::invalid_argument("Model Package scalar type is unsupported");
}

void validate_tensor(const Json& row, const char* byte_field) {
  const auto type = dtype(row.at("dtype"));
  const auto width = type == ScalarType::int64 ? 8U :
                     type == ScalarType::fp32 || type == ScalarType::int32 ? 4U :
                     type == ScalarType::bf16 || type == ScalarType::fp16 ? 2U : 1U;
  require(number(row.at("element_bytes")) == width,
          "Model Package element bytes differ from scalar type");
  const auto shape = axes(row.at("shape"));
  const auto strides = axes(row.at("element_strides"));
  require(row.at("shape").size() == row.at("element_strides").size(),
          "Model Package shape/stride rank differs");
  std::size_t elements = 1;
  std::size_t maximum_offset = 0;
  for (std::size_t index = 0; index < row.at("shape").size(); ++index) {
    const auto extent = static_cast<std::size_t>(shape[index]);
    elements = multiply(elements, extent);
    maximum_offset = add(maximum_offset,
                          multiply(extent - 1, static_cast<std::size_t>(strides[index])));
  }
  const auto bytes = number(row.at(byte_field));
  require(multiply(elements, width) == bytes &&
              multiply(add(maximum_offset, 1), width) <= bytes,
          "Model Package tensor shape/stride byte accounting differs");
}

Ordinals ordinals(const Json& rows, const char* id) {
  require(rows.is_array(), "Model Package records are not an array");
  Ordinals result;
  for (std::size_t index = 0; index < rows.size(); ++index) {
    const auto key = rows[index].at(id).get<std::string>();
    require(!key.empty() && key.find('\0') == std::string::npos &&
                result.emplace(key, index).second,
            "Model Package record ID is empty or duplicated");
  }
  return result;
}

std::vector<std::size_t> resolve(const Json& ids, const Ordinals& mapping) {
  require(ids.is_array(), "Model Package references are not an array");
  std::vector<std::size_t> result;
  std::set<std::size_t> seen;
  for (const auto& id : ids) {
    const auto index = mapping.at(identifier(id));
    require(seen.insert(index).second, "Model Package repeats a reference");
    result.push_back(index);
  }
  return result;
}

std::vector<std::size_t> parse_outputs(const Json& outputs,
                                     const std::uint64_t schema,
                                     const Ordinals& buffer_ids) {
  std::vector<std::size_t> result;
  if (schema == 1) {
    fields(outputs, {"final_hidden_buffer", "logits_buffer", "greedy_token_buffer"});
    for (const auto* field : {"final_hidden_buffer", "logits_buffer", "greedy_token_buffer"}) {
      result.push_back(buffer_ids.at(outputs.at(field)));
    }
  } else {
    require(outputs.is_array() && !outputs.empty(),
            "Model Package outputs are not a non-empty array");
    std::set<std::string> names;
    for (const auto& row : outputs) {
      fields(row, {"name", "buffer_id"});
      require(names.insert(identifier(row.at("name"))).second,
              "Model Package repeats a public output name");
      result.push_back(buffer_ids.at(identifier(row.at("buffer_id"))));
    }
  }
  require(std::set(result.begin(), result.end()).size() == result.size(),
          "Model Package repeats a public output");
  return result;
}

// Portable admission only: no Plugin resolution, native resource allocation or
// execution. The typed Runtime also admits the Plan against its actual stores.
void validate_graph(const PlanSpec& plan) {
  constexpr auto absent = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> producer(plan.buffers.size(), absent);
  std::vector<std::size_t> first_use(plan.buffers.size(), absent);
  std::vector<std::size_t> last_use(plan.buffers.size(), 0);
  std::vector<bool> operand_used(plan.resident_operands.size(), false);
  // ponytail: activation-only ancestor sets match v1's bounded serialized DAG;
  // use targeted reachability only if large-Plan metadata profiling requires it.
  std::vector<std::set<std::size_t>> ancestors(plan.nodes.size());
  const auto consume = [&](const std::size_t buffer, const std::size_t node) {
    first_use[buffer] = std::min(first_use[buffer], node);
    last_use[buffer] = std::max(last_use[buffer], node);
  };
  for (std::size_t index = 0; index < plan.nodes.size(); ++index) {
    const auto& node = plan.nodes[index];
    for (const auto dependency : node.dependencies) {
      require(dependency < index, "Model Package dependency is not earlier in Plan order");
      ancestors[index].insert(dependency);
      ancestors[index].insert(ancestors[dependency].begin(), ancestors[dependency].end());
    }
    std::set<std::size_t> roles;
    for (const auto* references : {&node.inputs, &node.outputs, &node.mutable_state}) {
      for (const auto buffer : *references) {
        require(roles.insert(buffer).second, "Model Package node buffer roles overlap");
      }
    }
    for (const auto buffer : node.inputs) consume(buffer, index);
    for (const auto buffer : node.mutable_state) {
      require(plan.buffers[buffer].storage == BufferStorage::session_state,
              "Model Package node mutates non-session storage");
      consume(buffer, index);
    }
    for (const auto buffer : node.outputs) {
      const auto storage = plan.buffers[buffer].storage;
      require(storage != BufferStorage::input && storage != BufferStorage::session_state &&
                  producer[buffer] == absent,
              "Model Package output overwrites initialized storage or another producer");
      producer[buffer] = index;
    }
    for (const auto view : node.resident_operands) operand_used[view] = true;
  }
  require(std::find(operand_used.begin(), operand_used.end(), false) == operand_used.end(),
          "Model Package Resident reference closure differs");
  std::vector<bool> output_used(plan.buffers.size(), false);
  for (const auto output : plan.output_buffers) {
    require(plan.buffers[output].storage == BufferStorage::output,
            "Model Package public output does not name output storage");
    output_used[output] = true;
    consume(output, plan.nodes.size());
  }
  for (std::size_t index = 0; index < plan.buffers.size(); ++index) {
    const auto& buffer = plan.buffers[index];
    require((buffer.storage == BufferStorage::output) == output_used[index],
            "Model Package output closure differs");
    const auto initialized = buffer.storage == BufferStorage::input ||
                             buffer.storage == BufferStorage::session_state;
    require(first_use[index] != absent && (initialized || producer[index] != absent),
            "Model Package buffer has no consumer or producer");
    const auto start = initialized ? 0 : producer[index];
    require(initialized || first_use[index] > start,
            "Model Package buffer is used before its definition");
    require(buffer.live_from == start &&
                buffer.live_through == std::max(start, last_use[index]),
            "Model Package buffer liveness is not exact");
  }
  for (std::size_t index = 0; index < plan.nodes.size(); ++index) {
    for (const auto input : plan.nodes[index].inputs) {
      require(producer[input] == absent || ancestors[index].contains(producer[input]),
              "Model Package input lacks its producer dependency closure");
    }
  }

  const auto contains = [](const auto& values, const std::size_t value) {
    return std::find(values.begin(), values.end(), value) != values.end();
  };
  std::vector<bool> router_seen(plan.nodes.size(), false);
  std::vector<bool> expert_seen(plan.nodes.size(), false);
  for (std::size_t index = 0; index < plan.routed_domains.size(); ++index) {
    const auto& domain = plan.routed_domains[index];
    const auto& router = plan.nodes[domain.router_node];
    const auto& expert = plan.nodes[domain.expert_node];
    require(router.kind == NodeKind::router && expert.kind == NodeKind::routed_expert &&
                !router_seen[domain.router_node] && !expert_seen[domain.expert_node] &&
                expert.kernel_id == domain.expert_kernel_id,
            "Model Package routed node/domain closure differs");
    router_seen[domain.router_node] = true;
    expert_seen[domain.expert_node] = true;
    require(contains(expert.dependencies, domain.router_node) &&
                contains(router.outputs, domain.route_ids_buffer) &&
                contains(router.outputs, domain.route_weights_buffer) &&
                contains(expert.inputs, domain.route_ids_buffer) &&
                contains(expert.inputs, domain.route_weights_buffer),
            "Model Package routed dataflow is incomplete");
    const auto& ids = plan.buffers[domain.route_ids_buffer];
    const auto& weights = plan.buffers[domain.route_weights_buffer];
    require(ids.dtype == ScalarType::int32 && weights.dtype == ScalarType::fp32 &&
                ids.rank == 2 && weights.rank == 2 && ids.shape == weights.shape &&
                ids.shape[1] == static_cast<std::int64_t>(domain.top_k) &&
                ids.element_strides[0] == static_cast<std::int64_t>(domain.top_k) &&
                ids.element_strides[1] == 1 && ids.element_strides == weights.element_strides,
            "Model Package routed buffers violate dense [tokens, top_k] v1 ABI");
    require(domain.fixed_rows == 0 ||
                static_cast<std::int64_t>(domain.fixed_rows) == ids.shape[0],
            "Model Package fixed routed rows differ from the route buffers' rows");
    const auto end = static_cast<std::uint64_t>(domain.expert_id_start) + domain.expert_count;
    for (std::size_t prior = 0; prior < index; ++prior) {
      const auto& other = plan.routed_domains[prior];
      const auto other_end = static_cast<std::uint64_t>(other.expert_id_start) + other.expert_count;
      require(domain.layer_id != other.layer_id ||
                  std::max(domain.expert_id_start, other.expert_id_start) >= std::min(end, other_end),
              "Model Package same-layer Expert domains overlap");
    }
  }
  for (std::size_t index = 0; index < plan.nodes.size(); ++index) {
    require((plan.nodes[index].kind == NodeKind::router) == router_seen[index] &&
                (plan.nodes[index].kind == NodeKind::routed_expert) == expert_seen[index],
            "Model Package has an orphan Router or routed Expert node");
  }
}
}  // namespace

PlanSpec project_model_plan(const Json& input, const Json& resident,
                           const std::span<const ExpertPoolKey> pools,
                           const std::size_t max_sessions,
                           const std::uint64_t max_positions,
                           const std::span<const SharedOperandBinding> shared) {
  fields(input, {"schema_version", "plan_kind", "identity", "limits", "buffers",
                 "resident_operands", "nodes", "routed_domains", "outputs"});
  const auto schema = unsigned_integer(input.at("schema_version"));
  require((schema == 1 || schema == 2) &&
              identifier(input.at("plan_kind")) == "mirage-model-execution-plan",
          "Model Execution Plan schema/kind is unsupported");
  fields(resident, {"schema_version", "package_kind", "compiler_id", "identity",
                    "plan_sha256", "build_contract_sha256", "pack_relative_path",
                    "pack_sha256", "alignment", "data_bytes", "padding_bytes",
                    "pack_bytes", "views"});
  require(unsigned_integer(resident.at("schema_version")) == 1 &&
              identifier(resident.at("package_kind")) == "mirage-resident-execution-package",
          "Resident Package schema/kind is unsupported");
  validate_identity(input.at("identity"));
  validate_identity(resident.at("identity"));
  require(input.at("identity") == resident.at("identity"),
          "Plan and Resident identities differ");
  static_cast<void>(identifier(resident.at("compiler_id")));
  relative_path(resident.at("pack_relative_path"));
  // The file loader verifies raw document/payload hashes and provenance. This
  // projection checks digest syntax only; it never opens a source or pack file.
  for (const auto* name : {"plan_sha256", "build_contract_sha256", "pack_sha256"}) {
    digest(resident.at(name));
  }
  const auto& limits = input.at("limits");
  fields(limits, {"max_sessions", "max_positions", "vocab_size"});
  require(max_sessions != 0 && max_sessions <= number(limits.at("max_sessions")) &&
              max_positions != 0 && max_positions <= unsigned_integer(limits.at("max_positions")) &&
              unsigned_integer(limits.at("vocab_size")) != 0,
          "Model Runtime limits exceed compiled Plan limits");
  const auto buffer_ids = ordinals(input.at("buffers"), "buffer_id");
  const auto operand_ids = ordinals(input.at("resident_operands"), "view_id");
  const auto node_ids = ordinals(input.at("nodes"), "node_id");
  static_cast<void>(ordinals(input.at("routed_domains"), "domain_id"));
  const auto index_ids = ordinals(resident.at("views"), "view_id");
  require(!buffer_ids.empty() && !operand_ids.empty() && !node_ids.empty() &&
              !index_ids.empty(), "Model Package has an empty required record array");
  // Shared operands: Plan operands another Package's bytes serve. Each binding
  // names a Plan operand that is not a Resident view; the closure is exact.
  std::map<std::string, const SharedOperandBinding*> shared_by_id;
  for (const auto& binding : shared) {
    require(!binding.view_id.empty() && binding.view_id.find('\0') == std::string::npos &&
                binding.device != nullptr && binding.bytes != 0 && binding.owner != nullptr &&
                binding.rank != 0 && binding.rank <= 4,
            "Model Package shared operand binding is incomplete");
    require(shared_by_id.emplace(binding.view_id, &binding).second,
            "Model Package repeats a shared operand binding");
    require(!index_ids.contains(binding.view_id),
            "Model Package shared operand is also a Resident view");
    require(operand_ids.contains(binding.view_id),
            "Model Package shared operand binding is unused by the Plan");
  }
  require(operand_ids.size() == add(index_ids.size(), shared_by_id.size()),
          "Plan/Resident view closure differs");
  const auto pack_alignment = alignment(resident.at("alignment"));
  const auto pack_bytes = number(resident.at("pack_bytes"));
  const auto data_bytes = number(resident.at("data_bytes"));
  require(pack_bytes != 0 && add(data_bytes, number(resident.at("padding_bytes"))) == pack_bytes,
          "Resident Package byte accounting differs");
  std::size_t previous_end = 0;
  std::size_t computed_data_bytes = 0;
  for (const auto& view : resident.at("views")) {
    fields(view, {"view_id", "offset", "length", "dtype", "element_bytes", "shape",
                  "element_strides", "alignment", "sha256", "sources", "source_set_sha256"});
    validate_tensor(view, "length");
    const auto offset = number(view.at("offset"));
    const auto bytes = number(view.at("length"));
    const auto view_alignment = alignment(view.at("alignment"));
    require(view_alignment <= pack_alignment && offset % view_alignment == 0 &&
                offset >= previous_end && offset <= pack_bytes && bytes <= pack_bytes - offset,
            "Resident view order/range/alignment differs");
    previous_end = offset + bytes;
    computed_data_bytes = add(computed_data_bytes, bytes);
    digest(view.at("sha256"));
    digest(view.at("source_set_sha256"));
  }
  require(computed_data_bytes == data_bytes, "Resident view byte total differs");
  PlanSpec result;
  result.target_sm = input.at("identity").at("target_sm").get<std::string>();
  result.max_sessions = max_sessions;
  result.max_positions = max_positions;
  const std::map<std::string, BufferStorage> storage{
      {"input", BufferStorage::input}, {"scratch", BufferStorage::scratch},
      {"session-state", BufferStorage::session_state}, {"output", BufferStorage::output}};
  for (const auto& row : input.at("buffers")) {
    fields(row, {"buffer_id", "storage", "dtype", "element_bytes", "shape",
                 "element_strides", "bytes", "alignment", "initialization",
                 "live_from", "live_through"});
    const auto kind = storage.at(identifier(row.at("storage")));
    const auto expected = kind == BufferStorage::input ? "caller" :
                          kind == BufferStorage::session_state ? "zero" : "undefined";
    require(identifier(row.at("initialization")) == expected,
            "Model Package buffer initialization differs from storage");
    validate_tensor(row, "bytes");
    result.buffers.push_back(BufferSpec{
        row.at("buffer_id"), kind, dtype(row.at("dtype")),
        static_cast<std::uint32_t>(row.at("shape").size()), axes(row.at("shape")),
        axes(row.at("element_strides")), number(row.at("bytes")),
        alignment(row.at("alignment")), number(row.at("live_from")),
        number(row.at("live_through"))});
  }
  for (const auto& row : input.at("resident_operands")) {
    fields(row, {"view_id", "dtype", "element_bytes", "shape", "element_strides", "bytes"});
    validate_tensor(row, "bytes");
    const auto& view_id = identifier(row.at("view_id"));
    if (const auto found = shared_by_id.find(view_id); found != shared_by_id.end()) {
      // The borrowing descriptor equals the lender's, field for field.
      const auto& binding = *found->second;
      const auto shape = axes(row.at("shape"));
      const auto strides = axes(row.at("element_strides"));
      require(dtype(row.at("dtype")) == binding.dtype &&
                  static_cast<std::uint32_t>(row.at("shape").size()) == binding.rank &&
                  shape == binding.shape && strides == binding.element_strides &&
                  number(row.at("bytes")) == binding.bytes,
              "Plan/shared operand descriptors differ");
      result.resident_operands.push_back(ResidentOperandSpec{
          view_id, 0, binding.bytes, binding.dtype, binding.rank, shape, strides, true});
      continue;
    }
    require(index_ids.contains(view_id), "Plan operand has no Resident view or shared binding");
    const auto& view = resident.at("views").at(index_ids.at(view_id));
    for (const auto* name : {"dtype", "element_bytes", "shape", "element_strides"}) {
      require(row.at(name) == view.at(name), "Plan/Resident tensor descriptors differ");
    }
    require(number(row.at("bytes")) == number(view.at("length")),
            "Plan/Resident operand bytes differ");
    result.resident_operands.push_back(ResidentOperandSpec{
        row.at("view_id"), number(view.at("offset")), number(view.at("length")),
        dtype(row.at("dtype")), static_cast<std::uint32_t>(row.at("shape").size()),
        axes(row.at("shape")), axes(row.at("element_strides")), false});
  }
  const std::map<std::string, NodeKind> kinds{
      {"resident", NodeKind::resident}, {"router", NodeKind::router},
      {"routed-expert", NodeKind::routed_expert}};
  for (const auto& row : input.at("nodes")) {
    fields(row, {"node_id", "node_kind", "operation_id", "kernel_id", "kernel_plugin_abi",
                 "dependencies", "inputs", "outputs", "mutable_state", "resident_views",
                 "workspace_bytes", "workspace_alignment"});
    require(unsigned_integer(row.at("kernel_plugin_abi")) == kernel_plugin_abi_v1,
            "Model Package node Kernel Plugin ABI is unsupported");
    result.nodes.push_back(NodeSpec{
        row.at("node_id"), kinds.at(row.at("node_kind")), identifier(row.at("operation_id")),
        identifier(row.at("kernel_id")), resolve(row.at("dependencies"), node_ids),
        resolve(row.at("inputs"), buffer_ids), resolve(row.at("outputs"), buffer_ids),
        resolve(row.at("mutable_state"), buffer_ids),
        resolve(row.at("resident_views"), operand_ids), number(row.at("workspace_bytes")),
        alignment(row.at("workspace_alignment"))});
  }
  std::map<ExpertPoolKey, std::size_t> pool_ids;
  for (std::size_t index = 0; index < pools.size(); ++index) {
    require(!pools[index].first.empty() && !pools[index].second.empty() &&
                pools[index].first.find('\0') == std::string::npos &&
                pools[index].second.find('\0') == std::string::npos,
            "Model Package Expert pool identity is invalid");
    require(pool_ids.emplace(pools[index], index).second,
            "Model Package Expert pool contract is duplicated");
  }
  std::vector<bool> pool_used(pools.size(), false);
  for (const auto& domain : input.at("routed_domains")) {
    // Optional Expert-parallel ownership (both fields or neither) and fixed
    // routed rows (`rows`, the DSpark drafter: see RoutedDomainSpec).
    const bool owned = domain.is_object() && domain.contains("owned_expert_start");
    if (owned)
      fields(domain, {"domain_id", "layer_id", "router_node_id", "expert_node_id",
                      "route_ids_buffer", "route_weights_buffer", "expert_id_start",
                      "expert_count", "top_k", "expert_kernel_id",
                      "expert_kernel_plugin_abi", "quantization_id",
                      "owned_expert_start", "owned_expert_count"}, {"rows"});
    else
      fields(domain, {"domain_id", "layer_id", "router_node_id", "expert_node_id",
                      "route_ids_buffer", "route_weights_buffer", "expert_id_start",
                      "expert_count", "top_k", "expert_kernel_id",
                      "expert_kernel_plugin_abi", "quantization_id"}, {"rows"});
    std::size_t fixed_rows = 0;
    if (domain.contains("rows")) {
      fixed_rows = number(domain.at("rows"));
      require(fixed_rows != 0, "Model Package fixed routed rows must be positive");
    }
    require(unsigned_integer(domain.at("expert_kernel_plugin_abi")) == kernel_plugin_abi_v1,
            "Model Package domain Kernel Plugin ABI is unsupported");
    const auto start = number32(domain.at("expert_id_start"));
    const auto count = number32(domain.at("expert_count"));
    const auto top_k = number(domain.at("top_k"));
    require(count != 0 && top_k != 0 && top_k <= count &&
                static_cast<std::uint64_t>(start) + count <= (std::uint64_t{1} << 32),
            "Model Package Expert domain range is invalid");
    const auto owned_start = owned ? number32(domain.at("owned_expert_start")) : start;
    const auto owned_count = owned ? number32(domain.at("owned_expert_count")) : count;
    require(owned_count != 0 && owned_start >= start &&
                static_cast<std::uint64_t>(owned_start) + owned_count <=
                    static_cast<std::uint64_t>(start) + count,
            "Model Package owned Expert range lies outside its domain");
    const auto pool = pool_ids.at(ExpertPoolKey{
        domain.at("expert_kernel_id"), domain.at("quantization_id")});
    pool_used[pool] = true;
    result.routed_domains.push_back(RoutedDomainSpec{
        domain.at("domain_id"), number32(domain.at("layer_id")),
        node_ids.at(domain.at("router_node_id")), node_ids.at(domain.at("expert_node_id")),
        buffer_ids.at(domain.at("route_ids_buffer")),
        buffer_ids.at(domain.at("route_weights_buffer")),
        start, count, top_k, domain.at("expert_kernel_id"),
        domain.at("quantization_id"), pool, owned_start, owned_count, fixed_rows});
  }
  require(std::find(pool_used.begin(), pool_used.end(), false) == pool_used.end(),
          "Model Package has an unused Expert pool");
  result.output_buffers = parse_outputs(input.at("outputs"), schema, buffer_ids);
  validate_graph(result);
  return result;
}

PlanSpec project_model_plan_v1(const Json& input, const Json& resident,
                              const std::span<const ExpertPoolKey> pools,
                              const std::size_t max_sessions,
                              const std::uint64_t max_positions) {
  require(unsigned_integer(input.at("schema_version")) == 1,
          "Model Execution Plan schema/kind is unsupported");
  return project_model_plan(input, resident, pools, max_sessions, max_positions);
}
}  // namespace mirage::model_runtime_candidate
