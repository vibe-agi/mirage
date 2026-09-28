#include "observation.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace mirage::experiments::full_target_runtime::observation {
namespace {
using Json = nlohmann::json;
constexpr auto absent = std::numeric_limits<std::size_t>::max();
void require(bool ok, const char* why) { if (!ok) throw std::invalid_argument(why); }
const std::string& text(const Json& v) {
  require(v.is_string(), "observation identifier is not a string");
  const auto& s = v.get_ref<const std::string&>();
  require(!s.empty() && s.find('\0') == s.npos, "observation identifier is empty or contains NUL");
  return s;
}
std::size_t number(const Json& v) {
  require(v.is_number_unsigned() || (v.is_number_integer() && v.get<std::int64_t>() >= 0),
      "observation size is not a nonnegative integer");
  auto n = v.get<std::uint64_t>();
  require(n <= SIZE_MAX, "observation size exceeds host range"); return static_cast<std::size_t>(n);
}
std::size_t add(std::size_t a, std::size_t b) {
  require(b <= SIZE_MAX - a, "observation size addition overflows"); return a + b;
}
std::size_t multiply(std::size_t a, std::size_t b) {
  require(a == 0 || b <= SIZE_MAX / a, "observation size multiplication overflows"); return a * b;
}
std::size_t alignment(const Json& v) {
  const auto n = number(v); require(n && !(n & (n - 1)), "observation alignment is invalid"); return n;
}
std::uint32_t number32(const Json& v) {
  const auto n = number(v); require(n <= UINT32_MAX, "observation domain exceeds uint32");
  return static_cast<std::uint32_t>(n);
}
std::size_t width(ScalarType t) noexcept {
  switch (t) {
    case ScalarType::int64: return 8;
    case ScalarType::fp32: case ScalarType::int32: return 4;
    case ScalarType::bf16: case ScalarType::fp16: return 2;
    default: return 1;
  }
}
RuntimeTensorDescriptorV1 tensor(const Json& raw, const char* id) {
  static constexpr std::pair<std::string_view, ScalarType> types[]{
      {"bf16", ScalarType::bf16}, {"fp16", ScalarType::fp16}, {"fp32", ScalarType::fp32},
      {"fp8_e4m3", ScalarType::fp8_e4m3}, {"fp8_e5m2", ScalarType::fp8_e5m2},
      {"int8", ScalarType::int8}, {"uint8", ScalarType::uint8},
      {"int32", ScalarType::int32}, {"int64", ScalarType::int64}};
  const auto& dtype = text(raw.at("dtype"));
  const auto it = std::find_if(std::begin(types), std::end(types), [&](auto x) { return x.first == dtype; });
  require(it != std::end(types), "observation dtype is unsupported");
  const auto& shape = raw.at("shape"); const auto& strides = raw.at("element_strides");
  require(shape.is_array() && !shape.empty() && shape.size() <= 4 && strides.is_array() &&
      shape.size() == strides.size(), "observation tensor rank differs");
  RuntimeTensorDescriptorV1 result{text(raw.at(id)).c_str(), number(raw.at("bytes")), it->second,
      static_cast<std::uint32_t>(shape.size()), {}, {}};
  require(number(raw.at("element_bytes")) == width(result.dtype), "observation element width differs");
  std::size_t span = 1;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    const auto extent = number(shape[i]), stride = number(strides[i]);
    require(extent && stride && extent <= INT64_MAX && stride <= INT64_MAX, "observation axis is invalid");
    result.shape[i] = static_cast<std::int64_t>(extent); result.element_strides[i] = static_cast<std::int64_t>(stride);
    span = add(span, multiply(extent - 1, stride));
  }
  require(result.bytes && multiply(span, width(result.dtype)) <= result.bytes, "observation tensor footprint exceeds bytes");
  return result;
}
enum class Source { input, output, state };
struct Capture { std::size_t role, index; Source source; bool before; };
struct Contract {
  ResidentNodeDescriptorV1 descriptor{};
  std::vector<RuntimeTensorDescriptorV1> inputs, outputs, states;
  std::vector<std::size_t> input_ids, output_ids, state_ids;
  std::vector<ResidentOperandDescriptorV1> operands;
  std::vector<Capture> captures;
  bool routed{};
  RoutedDomainDescriptorV1 domain{};
  std::size_t route_offset{}, route_role{absent}, router_node{absent}, producer{absent}, edge{absent};
};
struct Producer { std::size_t node, buffer, last_consumer; };
std::int64_t layer_of(std::string_view operation) {
  if (!operation.starts_with("layer.")) return -1;
  const auto end = operation.find('.', 6); require(end != operation.npos, "layer operation lacks suffix");
  const auto digits = operation.substr(6, end - 6);
  require(!digits.empty() && (digits.size() == 1 || digits.front() != '0'), "layer ID is not canonical");
  std::int64_t n = -1; const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), n);
  require(parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size() && n >= 0,
      "layer ID is invalid"); return n;
}
} // namespace

struct Specification {
  Json plan; // Owns all strings addressed by descriptors; never mutated after construction.
  std::vector<RuntimeTensorDescriptorV1> buffers;
  std::vector<std::size_t> buffer_alignments;
  std::vector<Contract> nodes;
  std::vector<Role> roles;
  std::vector<Producer> producers;
  std::vector<std::pair<std::size_t, std::size_t>> edges;
  std::size_t bytes{}, route_count{}, max_positions{};
};
ObservationSpec::ObservationSpec(std::shared_ptr<const Specification> v) : value_(std::move(v)) {}
std::span<const Role> ObservationSpec::roles() const noexcept { return value_->roles; }
std::size_t ObservationSpec::frame_bytes() const noexcept { return value_->bytes; }
std::size_t ObservationSpec::node_count() const noexcept { return value_->nodes.size(); }

ObservationSpec make_observation_spec(const Json& caller_plan) {
  auto s = std::make_shared<Specification>(); s->plan = caller_plan; const auto& plan = s->plan;
  require(number(plan.at("schema_version")) == 1 && text(plan.at("plan_kind")) == "mirage-model-execution-plan" &&
      number(plan.at("identity").at("kernel_plugin_abi")) == kernel_plugin_abi_v1, "observation Plan version/kind/ABI differs");
  const auto* target = text(plan.at("identity").at("target_sm")).c_str();
  s->max_positions = number(plan.at("limits").at("max_positions"));
  require(s->max_positions != 0, "observation Plan has no position capacity");
  std::map<std::string_view, std::size_t> buffers, operations, node_ids;
  std::map<std::string_view, ResidentOperandDescriptorV1> operands;
  require(plan.at("buffers").is_array() && plan.at("resident_operands").is_array() &&
      plan.at("nodes").is_array() && !plan.at("nodes").empty() && plan.at("routed_domains").is_array(),
      "observation Plan arrays differ");
  for (const auto& row : plan.at("buffers")) {
    const auto t = tensor(row, "buffer_id");
    require(buffers.emplace(t.buffer_id, s->buffers.size()).second, "observation buffer repeats");
    s->buffers.push_back(t); s->buffer_alignments.push_back(row.contains("alignment") ? alignment(row.at("alignment")) : width(t.dtype));
  }
  std::size_t cursor = 0;
  for (const auto& row : plan.at("resident_operands")) {
    const auto t = tensor(row, "view_id");
    ResidentOperandDescriptorV1 v{t.buffer_id, cursor, t.bytes, t.dtype, t.rank, {}, {}};
    std::copy_n(t.shape, 4, v.shape); std::copy_n(t.element_strides, 4, v.element_strides);
    require(operands.emplace(t.buffer_id, v).second, "observation Resident view repeats");
    cursor = add(add(cursor, t.bytes), 4095) / 4096 * 4096;
  }
  s->nodes.reserve(plan.at("nodes").size());
  std::set<std::int64_t> layers;
  for (const auto& row : plan.at("nodes")) {
    require(number(row.at("kernel_plugin_abi")) == kernel_plugin_abi_v1, "observation node ABI differs");
    Contract c;
    const auto& op = text(row.at("operation_id")); const auto& kind = text(row.at("node_kind"));
    require(operations.emplace(op, s->nodes.size()).second &&
        node_ids.emplace(text(row.at("node_id")), s->nodes.size()).second, "observation node repeats");
    const auto layer = layer_of(op); if (layer >= 0) layers.insert(layer);
    require(kind == "resident" || kind == "router" || kind == "routed-expert", "observation node kind differs");
    c.routed = kind == "routed-expert";
    auto select = [&](const char* field, auto& out, auto& ids) {
      require(row.at(field).is_array(), "observation references are not an array");
      for (const auto& id : row.at(field)) {
        const auto index = buffers.at(text(id)); out.push_back(s->buffers[index]); ids.push_back(index);
      }
    };
    select("inputs", c.inputs, c.input_ids); select("outputs", c.outputs, c.output_ids);
    select("mutable_state", c.states, c.state_ids);
    require(row.at("resident_views").is_array(), "observation Resident references are not an array");
    for (const auto& id : row.at("resident_views")) c.operands.push_back(operands.at(text(id)));
    c.descriptor = {op.c_str(), text(row.at("kernel_id")).c_str(), target,
        number(row.at("workspace_bytes")), alignment(row.at("workspace_alignment")),
        c.inputs.data(), c.inputs.size(), c.outputs.data(), c.outputs.size(), c.states.data(), c.states.size(),
        c.operands.data(), c.operands.size()};
    s->nodes.push_back(std::move(c));
  }
  require(!layers.empty() && *layers.begin() == 0 && static_cast<std::uint64_t>(*layers.rbegin()) == layers.size() - 1,
      "observation layer domain is not contiguous");
  auto at = [&](const std::string& id) -> std::size_t { return operations.at(id); };
  auto role = [&](std::int64_t layer, std::string name, std::size_t node, Source source, std::size_t index, bool before) {
    auto& c = s->nodes.at(node);
    const auto& t = (source == Source::input ? c.inputs : source == Source::output ? c.outputs : c.states).at(index);
    // All selected reference roles have a fully defined dense physical image.
    std::size_t stride = 1;
    for (std::size_t i = t.rank; i-- != 0;) {
      require(static_cast<std::uint64_t>(t.element_strides[i]) == stride, "captured role is not contiguous");
      stride = multiply(stride, static_cast<std::size_t>(t.shape[i]));
    }
    require(multiply(stride, width(t.dtype)) == t.bytes, "captured role contains undefined padding");
    Role r{layer, std::move(name), t.buffer_id, s->bytes, t.bytes, t.dtype, t.rank, {}, {}};
    std::copy_n(t.shape, 4, r.shape.begin()); std::copy_n(t.element_strides, 4, r.element_strides.begin());
    c.captures.push_back({s->roles.size(), index, source, before});
    s->bytes = add(s->bytes, t.bytes); s->roles.push_back(std::move(r));
    return s->roles.size() - 1;
  };
  require(at("model.embedding") == 0, "observation graph does not start at embedding");
  std::map<std::size_t, std::size_t> producer_by_buffer;
  std::size_t latest_producer = absent, previous_ffn = absent;
  for (const auto layer : layers) {
    const auto p = "layer." + std::to_string(layer);
    const auto input = at(p + ".input_residual_rmsnorm"), norm = at(p + ".norm_rope_cache"),
        sparse = at(p + ".sparse_attention"), post = at(p + ".post_attention_residual_rmsnorm");
    const bool dense = operations.contains(p + ".dense_swiglu"), shared = operations.contains(p + ".shared_expert");
    require(dense != shared, "observation layer has ambiguous or missing FFN boundary");
    const auto ffn = at(p + (dense ? ".dense_swiglu" : ".shared_expert"));
    require(input < norm && norm < sparse && sparse < post && post < ffn &&
        (previous_ffn == absent || previous_ffn < input), "observation layer boundaries are out of order");
    if (previous_ffn != absent)
      require(s->nodes[input].input_ids.at(0) == s->nodes[previous_ffn].output_ids.at(0), "layer input does not consume the preceding layer output");
    previous_ffn = ffn;
    role(layer, "input_hidden", input, Source::input, 0, true);
    if (layer != 0) role(layer, "input_residual", input, Source::state, 0, true);
    role(layer, "hidden", ffn, Source::output, 0, false);
    role(layer, "residual", post, Source::state, 0, false);
    require(std::string_view(s->nodes[norm].states.at(0).buffer_id) == "state." + p + ".mla_cache", "MLA cache owner differs");
    role(layer, "model.layers." + std::to_string(layer) + ".self_attn.attn", norm, Source::state, 0, false);
    const bool full = operations.contains(p + ".indexer_topk");
    require(s->nodes[norm].states.size() == (full ? 2U : 1U), "full/shared indexer cache contract differs");
    if (full) {
      require(std::string_view(s->nodes[norm].states[1].buffer_id) == "state." + p + ".indexer_cache", "indexer cache owner differs");
      role(layer, "model.layers." + std::to_string(layer) + ".self_attn.indexer.k_cache", norm, Source::state, 1, false);
      const auto producer = at(p + ".indexer_topk");
      require(norm < producer && producer < sparse, "indexer producer is not before consumer");
      const auto buffer = s->nodes[producer].output_ids.at(0);
      require(producer_by_buffer.emplace(buffer, s->producers.size()).second, "indexer buffer has more than one producer");
      latest_producer = s->producers.size(); s->nodes[producer].producer = latest_producer;
      s->producers.push_back({producer, buffer, sparse});
      role(layer, "topk", producer, Source::output, 0, false);
    } else role(layer, "topk", sparse, Source::input, 2, true);
    require(latest_producer != absent && s->nodes[sparse].input_ids.at(2) == s->producers[latest_producer].buffer,
        "sparse consumer is not wired to its latest full indexer");
    s->producers[latest_producer].last_consumer = sparse;
    s->nodes[sparse].edge = s->edges.size(); s->edges.emplace_back(latest_producer, sparse);
    if (!dense) {
      const auto router = at(p + ".router_topk"), routed = at(p + ".routed_expert");
      require(post < router && router < routed && routed < ffn && s->nodes[routed].routed,
          "routed layer boundaries are out of order");
      s->nodes[routed].router_node = router;
      s->nodes[routed].route_role = role(layer, "route_ids", router, Source::output, 0, false);
      const auto& ids = s->nodes[router].outputs.at(0);
      require(ids.dtype == ScalarType::int32 && ids.rank == 2 && ids.shape[0] == 1 &&
          s->nodes[routed].input_ids.at(1) == s->nodes[router].output_ids.at(0), "Router IDs contract differs");
    }
  }
  const auto final_norm = at("model.final_rmsnorm"), logits = at("model.lm_head"), greedy = at("model.greedy_argmax");
  require(final_norm == s->nodes.size() - 3 && logits == final_norm + 1 && greedy == logits + 1 &&
      previous_ffn < final_norm && s->nodes[final_norm].input_ids.at(0) == s->nodes[previous_ffn].output_ids.at(0),
      "observation tail is incomplete or disconnected");
  role(-1, "final_norm", final_norm, Source::output, 0, false);
  role(-1, "logits", logits, Source::output, 0, false); role(-1, "greedy", greedy, Source::output, 0, false);
  std::set<std::size_t> domains;
  for (const auto& raw : plan.at("routed_domains")) {
    const auto n = node_ids.at(text(raw.at("expert_node_id"))); auto& c = s->nodes[n];
    require(c.routed && domains.insert(n).second && c.route_role != absent &&
        node_ids.at(text(raw.at("router_node_id"))) == c.router_node &&
        text(raw.at("expert_kernel_id")) == c.descriptor.kernel_id &&
        number(raw.at("expert_kernel_plugin_abi")) == kernel_plugin_abi_v1, "routed domain node/Kernel differs");
    c.domain = {number32(raw.at("layer_id")), number32(raw.at("expert_id_start")), number32(raw.at("expert_count")), number(raw.at("top_k"))};
    require(c.domain.layer_id == layer_of(c.descriptor.operation_id) && c.domain.expert_count && c.domain.top_k &&
        c.domain.top_k <= c.domain.expert_count && c.domain.expert_id_start <= UINT32_MAX - (c.domain.expert_count - 1) &&
        c.domain.top_k == static_cast<std::size_t>(s->roles[c.route_role].shape[1]), "routed domain extent differs");
    c.route_offset = s->route_count; s->route_count = add(s->route_count, c.domain.top_k);
  }
  require(domains.size() == static_cast<std::size_t>(std::count_if(s->nodes.begin(), s->nodes.end(), [](const auto& n) { return n.routed; })),
      "observation routed domain is missing");
  return ObservationSpec{std::move(s)};
}

namespace {
bool same(const char* a, const char* b) noexcept { return a && b && std::strcmp(a, b) == 0; }
bool range(const void* p, std::size_t n) noexcept {
  return p && n && n <= UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(p);
}
bool overlap(const void* a, std::size_t an, const void* b, std::size_t bn) noexcept {
  return reinterpret_cast<std::uintptr_t>(a) < reinterpret_cast<std::uintptr_t>(b) + bn &&
      reinterpret_cast<std::uintptr_t>(b) < reinterpret_cast<std::uintptr_t>(a) + an;
}
bool same_tensor(const RuntimeTensorDescriptorV1& a, const RuntimeTensorDescriptorV1& b) noexcept {
  return same(a.buffer_id, b.buffer_id) && a.bytes == b.bytes && a.dtype == b.dtype && a.rank == b.rank &&
      std::equal(a.shape, a.shape + 4, b.shape) && std::equal(a.element_strides, a.element_strides + 4, b.element_strides);
}
bool same_operand(const ResidentOperandDescriptorV1& a, const ResidentOperandDescriptorV1& b) noexcept {
  return same(a.view_id, b.view_id) && a.offset == b.offset && a.bytes == b.bytes && a.dtype == b.dtype &&
      a.rank == b.rank && std::equal(a.shape, a.shape + 4, b.shape) &&
      std::equal(a.element_strides, a.element_strides + 4, b.element_strides);
}
bool same_descriptor(const ResidentNodeDescriptorV1* actual, const Contract& c) noexcept {
  if (!actual) return false;
  const auto& a = *actual; const auto& b = c.descriptor;
  // Counts are checked before any array dereference (including a corrupted
  // count with storage that still only holds the original three elements).
  if (!same(a.operation_id, b.operation_id) || !same(a.kernel_id, b.kernel_id) || !same(a.target_sm, b.target_sm) ||
      a.workspace_bytes != b.workspace_bytes || a.workspace_alignment != b.workspace_alignment ||
      a.input_count != c.inputs.size() || a.output_count != c.outputs.size() ||
      a.mutable_state_count != c.states.size() || a.resident_operand_count != c.operands.size() ||
      (a.input_count && !a.inputs) || (a.output_count && !a.outputs) ||
      (a.mutable_state_count && !a.mutable_state) || (a.resident_operand_count && !a.resident_operands)) return false;
  for (std::size_t i = 0; i < a.input_count; ++i) if (!same_tensor(a.inputs[i], c.inputs[i])) return false;
  for (std::size_t i = 0; i < a.output_count; ++i) if (!same_tensor(a.outputs[i], c.outputs[i])) return false;
  for (std::size_t i = 0; i < a.mutable_state_count; ++i) if (!same_tensor(a.mutable_state[i], c.states[i])) return false;
  for (std::size_t i = 0; i < a.resident_operand_count; ++i) if (!same_operand(a.resident_operands[i], c.operands[i])) return false;
  return true;
}
ResidentLaunchV1 ordinary(const RoutedExpertLaunchV1& r) noexcept {
  return {r.descriptor, r.inputs, r.outputs, r.mutable_state, r.resident_operands,
      r.workspace, r.tokens, r.session_id, r.position, r.stream};
}
constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
constexpr auto failed = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
enum class Call { resident, routed, dispatch };
} // namespace

struct Probe::State {
  std::shared_ptr<const Specification> spec;
  std::span<std::byte> host;
  CopyAsync copy;
  const RoutedObservation mode;
  Evidence evidence;
  std::vector<const void*> pointers;
  std::vector<Endpoint> producers;
  std::vector<std::uint8_t> seen;
  std::size_t next{};
  bool active{}, pending{}, has_last{};
  Call pending_kind{Call::resident};
  std::uint64_t epoch{}, last_position{};
  ResidentLaunchV1 pending_request{};
  const RoutedExpertBindingV1* pending_routes{};
  const std::uint32_t* pending_ids{};
  const RoutedDomainDescriptorV1* pending_domain{};

  State(std::shared_ptr<const Specification> s, std::span<std::byte> h, CopyAsync f, RoutedObservation m)
      : spec(std::move(s)), host(h), copy(f), mode(m), pointers(spec->buffers.size()),
        producers(spec->producers.size()), seen(spec->roles.size()) {
    require(copy && host.size() == spec->bytes && range(host.data(), host.size()), "observation frame/copy callback is invalid");
    require(mode == RoutedObservation::local_plugin || mode == RoutedObservation::owner_dispatch,
        "unknown routed observation mode");
    evidence.indexer_edges.resize(spec->edges.size());
    if (mode == RoutedObservation::local_plugin) evidence.routed.resize(spec->route_count);
    else evidence.logical_routes.resize(spec->route_count);
  }
  bool fail() noexcept { evidence.failed = true; evidence.complete = false; return false; }
  bool disjoint(const void* p, std::size_t n) const noexcept {
    return range(p, n) && !overlap(host.data(), host.size(), p, n);
  }
  template<class P>
  bool pointer_array(P pointers_in, std::size_t count) const noexcept {
    return !count || (count <= SIZE_MAX / sizeof(void*) && disjoint(pointers_in, count * sizeof(void*)));
  }
  template<class P>
  bool views(const std::vector<std::size_t>& ids, P actual) noexcept {
    if (!pointer_array(actual, ids.size())) return false;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const auto id = ids[i]; const auto* p = actual[i]; const auto& d = spec->buffers[id];
      if (!disjoint(p, d.bytes) || reinterpret_cast<std::uintptr_t>(p) % spec->buffer_alignments[id] ||
          (pointers[id] && pointers[id] != p)) return false;
      pointers[id] = p;
    }
    return true;
  }
  bool launch_ranges(const ResidentLaunchV1& r, const Contract& c) noexcept {
    const auto metadata = [&](const void* p, std::size_t count, std::size_t element) {
      return !count || (count <= SIZE_MAX / element && disjoint(p, count * element));
    };
    if (!disjoint(&r, sizeof(r)) || !disjoint(r.descriptor, sizeof(*r.descriptor)) ||
        !metadata(r.descriptor->inputs, c.inputs.size(), sizeof(RuntimeTensorDescriptorV1)) ||
        !metadata(r.descriptor->outputs, c.outputs.size(), sizeof(RuntimeTensorDescriptorV1)) ||
        !metadata(r.descriptor->mutable_state, c.states.size(), sizeof(RuntimeTensorDescriptorV1)) ||
        !metadata(r.descriptor->resident_operands, c.operands.size(), sizeof(ResidentOperandDescriptorV1)) ||
        !views(c.input_ids, r.inputs) || !views(c.output_ids, r.outputs) || !views(c.state_ids, r.mutable_state) ||
        !pointer_array(r.resident_operands, c.operands.size())) return false;
    for (std::size_t i = 0; i < c.operands.size(); ++i)
      if (!disjoint(r.resident_operands[i], c.operands[i].bytes) ||
          reinterpret_cast<std::uintptr_t>(r.resident_operands[i]) % width(c.operands[i].dtype)) return false;
    return !c.descriptor.workspace_bytes || (disjoint(r.workspace, c.descriptor.workspace_bytes) &&
        reinterpret_cast<std::uintptr_t>(r.workspace) % c.descriptor.workspace_alignment == 0);
  }
  const void* source(const ResidentLaunchV1& r, const Capture& c) const noexcept {
    return c.source == Source::input ? r.inputs[c.index] : c.source == Source::output ? r.outputs[c.index] : r.mutable_state[c.index];
  }
  bool capture(const ResidentLaunchV1& r, const Contract& node, bool before) noexcept {
    for (const auto& c : node.captures) if (c.before == before) {
      if (seen[c.role]) return fail();
      const auto& role = spec->roles[c.role];
      if (!copy(host.data() + role.offset, source(r, c), role.bytes, r.stream)) return fail();
      seen[c.role] = 1; ++evidence.copies;
    }
    return true;
  }
  Endpoint endpoint(const ResidentLaunchV1& r, const void* p, std::size_t bytes) const noexcept {
    return {reinterpret_cast<std::uintptr_t>(p), reinterpret_cast<std::uintptr_t>(r.stream), bytes, next,
        evidence.epoch, r.position, r.session_id};
  }
  bool protected_writes(const ResidentLaunchV1& r, const Contract& c) const noexcept {
    for (std::size_t i = 0; i < producers.size(); ++i) {
      const auto& e = producers[i];
      if (!e.pointer || next > spec->producers[i].last_consumer) continue;
      const auto* p = reinterpret_cast<const void*>(e.pointer);
      for (std::size_t j = 0; j < c.outputs.size(); ++j)
        if (overlap(p, e.bytes, r.outputs[j], c.outputs[j].bytes)) return false;
      for (std::size_t j = 0; j < c.states.size(); ++j)
        if (overlap(p, e.bytes, r.mutable_state[j], c.states[j].bytes)) return false;
      if (c.descriptor.workspace_bytes && overlap(p, e.bytes, r.workspace, c.descriptor.workspace_bytes)) return false;
    }
    return true;
  }
  bool before(const ResidentLaunchV1* request, Call kind) noexcept {
    if (!request || !active || pending || evidence.failed || next >= spec->nodes.size()) return fail();
    const auto& r = *request; const auto& c = spec->nodes[next];
    if ((kind != Call::resident) != c.routed ||
        (kind == Call::routed && mode != RoutedObservation::local_plugin) ||
        (kind == Call::dispatch && mode != RoutedObservation::owner_dispatch) ||
        r.tokens != 1 || !r.stream || r.position != evidence.position ||
        (evidence.stream && (evidence.stream != reinterpret_cast<std::uintptr_t>(r.stream) || evidence.session_id != r.session_id)) ||
        !same_descriptor(r.descriptor, c) || !launch_ranges(r, c) || !protected_writes(r, c)) return fail();
    if (c.edge != absent) {
      const auto& e = producers[spec->edges[c.edge].first];
      if (!e.pointer || e.pointer != reinterpret_cast<std::uintptr_t>(r.inputs[2]) ||
          e.bytes != c.inputs[2].bytes || e.epoch != evidence.epoch || e.position != r.position ||
          e.session_id != r.session_id || e.stream != reinterpret_cast<std::uintptr_t>(r.stream)) return fail();
    }
    if (!capture(r, c, true)) return false;
    pending_request = r; pending = true; pending_kind = kind;
    evidence.stream = reinterpret_cast<std::uintptr_t>(r.stream); evidence.session_id = r.session_id;
    if (kind == Call::dispatch) ++evidence.logical_dispatches;
    else {
      ++evidence.total_launches;
      if (kind == Call::routed) ++evidence.routed_launches; else ++evidence.resident_launches;
    }
    return true;
  }
  bool after(const ResidentLaunchV1* request, Call kind) noexcept {
    if (!request || !active || !pending || evidence.failed || pending_kind != kind || next >= spec->nodes.size()) return fail();
    const auto& r = *request; const auto& p = pending_request; const auto& c = spec->nodes[next];
    if (r.descriptor != p.descriptor || r.inputs != p.inputs || r.outputs != p.outputs || r.mutable_state != p.mutable_state ||
        r.resident_operands != p.resident_operands || r.workspace != p.workspace || r.tokens != p.tokens ||
        r.session_id != p.session_id || r.position != p.position || r.stream != p.stream ||
        !same_descriptor(r.descriptor, c) || !launch_ranges(r, c) || !capture(r, c, false)) return fail();
    if (c.producer != absent)
      producers[c.producer] = endpoint(r, r.outputs[0], c.outputs[0].bytes);
    if (c.edge != absent) {
      auto& e = evidence.indexer_edges[c.edge];
      e.producer = producers[spec->edges[c.edge].first]; e.consumer = endpoint(r, r.inputs[2], c.inputs[2].bytes);
      e.observed = true;
    }
    pending = false; ++next; return true;
  }
  bool before_routed(const RoutedExpertLaunchV1* request) noexcept {
    if (mode != RoutedObservation::local_plugin || !request || next >= spec->nodes.size() ||
        !active || pending || evidence.failed) return fail();
    const auto& r = *request; const auto& c = spec->nodes[next];
    if (!c.routed || !r.domain || r.route_count != c.domain.top_k || !r.routes ||
        r.workspace_bytes != c.descriptor.workspace_bytes || r.domain->layer_id != c.domain.layer_id ||
        r.domain->expert_id_start != c.domain.expert_id_start || r.domain->expert_count != c.domain.expert_count ||
        r.domain->top_k != c.domain.top_k ||
        !disjoint(&r, sizeof(r)) || !disjoint(r.domain, sizeof(*r.domain)) ||
        r.route_count > SIZE_MAX / sizeof(RoutedExpertBindingV1) ||
        !disjoint(r.routes, r.route_count * sizeof(RoutedExpertBindingV1))) return fail();
    for (std::size_t i = 0; i < r.route_count; ++i) {
      const auto& x = r.routes[i];
      if (x.layer_id != c.domain.layer_id || x.expert_id < c.domain.expert_id_start ||
          x.expert_id - c.domain.expert_id_start >= c.domain.expert_count || !x.expected_generation ||
          !disjoint(x.device_block, x.block_bytes)) return fail();
      for (std::size_t j = 0; j < i; ++j) if (r.routes[j].expert_id == x.expert_id) return fail();
    }
    const auto launch = ordinary(r);
    if (!before(&launch, Call::routed)) return false;
    pending_routes = r.routes; pending_domain = r.domain;
    for (std::size_t i = 0; i < r.route_count; ++i) {
      const auto& x = r.routes[i];
      evidence.routed[c.route_offset + i] = {next, i, x.layer_id, x.expert_id, x.page_index,
          x.expected_generation, reinterpret_cast<std::uintptr_t>(x.device_block), x.block_bytes};
      ++evidence.consumed_routes;
    }
    return true;
  }
  bool after_routed(const RoutedExpertLaunchV1* request) noexcept {
    if (!request || !active || !pending || pending_kind != Call::routed || evidence.failed || next >= spec->nodes.size()) return fail();
    const auto& r = *request; const auto& c = spec->nodes[next];
    if (r.routes != pending_routes || r.domain != pending_domain || r.route_count != c.domain.top_k ||
        r.workspace_bytes != c.descriptor.workspace_bytes || r.domain->layer_id != c.domain.layer_id ||
        r.domain->expert_id_start != c.domain.expert_id_start || r.domain->expert_count != c.domain.expert_count ||
        r.domain->top_k != c.domain.top_k) return fail();
    for (std::size_t i = 0; i < r.route_count; ++i) {
      const auto& a = r.routes[i]; const auto& b = evidence.routed[c.route_offset + i];
      if (a.layer_id != b.layer_id || a.expert_id != b.expert_id || a.page_index != b.page_index ||
          a.expected_generation != b.expected_generation || reinterpret_cast<std::uintptr_t>(a.device_block) != b.device_block ||
          a.block_bytes != b.block_bytes) return fail();
    }
    const auto view = ordinary(r); return after(&view, Call::routed);
  }
  bool dispatch_contract(const ResidentLaunchV1* request, const RoutedDomainDescriptorV1* domain,
      std::span<const std::uint32_t> ids, std::size_t workspace_bytes, const Contract& c) const noexcept {
    if (mode != RoutedObservation::owner_dispatch || !c.routed ||
        !disjoint(request, sizeof(*request)) || !disjoint(domain, sizeof(*domain)) ||
        reinterpret_cast<std::uintptr_t>(request) % alignof(ResidentLaunchV1) ||
        reinterpret_cast<std::uintptr_t>(domain) % alignof(RoutedDomainDescriptorV1) ||
        ids.size() != c.domain.top_k || ids.size() > SIZE_MAX / sizeof(std::uint32_t) ||
        !disjoint(ids.data(), ids.size_bytes()) ||
        reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(std::uint32_t) ||
        domain->layer_id != c.domain.layer_id || domain->expert_id_start != c.domain.expert_id_start ||
        domain->expert_count != c.domain.expert_count || domain->top_k != c.domain.top_k ||
        workspace_bytes != c.descriptor.workspace_bytes) return false;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] < c.domain.expert_id_start || ids[i] - c.domain.expert_id_start >= c.domain.expert_count) return false;
      for (std::size_t j = 0; j < i; ++j) if (ids[i] == ids[j]) return false;
    }
    return true;
  }
  bool before_dispatch(const ResidentLaunchV1* request, const RoutedDomainDescriptorV1* domain,
      std::span<const std::uint32_t> ids, std::size_t workspace_bytes) noexcept {
    if (!active || pending || evidence.failed || next >= spec->nodes.size()) return fail();
    const auto& c = spec->nodes[next];
    if (!dispatch_contract(request, domain, ids, workspace_bytes, c)) return fail();
    if (!before(request, Call::dispatch)) return false;
    pending_domain = domain; pending_ids = ids.data();
    for (std::size_t i = 0; i < ids.size(); ++i)
      evidence.logical_routes[c.route_offset + i] = {next, i, c.domain.layer_id, ids[i]};
    return true;
  }
  bool after_dispatch(const ResidentLaunchV1* request, const RoutedDomainDescriptorV1* domain,
      std::span<const std::uint32_t> ids, std::size_t workspace_bytes) noexcept {
    if (!active || !pending || pending_kind != Call::dispatch || evidence.failed || next >= spec->nodes.size()) return fail();
    const auto& c = spec->nodes[next];
    if (domain != pending_domain || ids.data() != pending_ids ||
        !dispatch_contract(request, domain, ids, workspace_bytes, c)) return fail();
    for (std::size_t i = 0; i < ids.size(); ++i)
      if (ids[i] != evidence.logical_routes[c.route_offset + i].expert_id) return fail();
    return after(request, Call::dispatch);
  }
};

Probe::Probe(ObservationSpec spec, std::span<std::byte> host, CopyAsync copy, RoutedObservation mode)
    : state_(std::make_unique<State>(std::move(spec.value_), host, copy, mode)) {}
Probe::~Probe() = default;
bool Probe::begin(std::uint64_t position) noexcept {
  auto& s = *state_; auto& e = s.evidence;
  if (s.active || s.pending || e.failed || s.epoch == UINT64_MAX || position >= s.spec->max_positions ||
      (!s.has_last && position != 0) || (s.has_last && position != 0 && position != s.last_position + 1)) return s.fail();
  e.total_launches = e.resident_launches = e.routed_launches = e.copies = e.consumed_routes = e.logical_dispatches = 0;
  e.epoch = ++s.epoch; e.position = position; e.session_id = 0; e.stream = 0; e.complete = false;
  std::fill(s.pointers.begin(), s.pointers.end(), nullptr); std::fill(s.producers.begin(), s.producers.end(), Endpoint{});
  std::fill(s.seen.begin(), s.seen.end(), 0); std::fill(e.routed.begin(), e.routed.end(), RouteUse{});
  std::fill(e.logical_routes.begin(), e.logical_routes.end(), LogicalRouteUse{});
  for (std::size_t i = 0; i < e.indexer_edges.size(); ++i) {
    const auto [producer, consumer] = s.spec->edges[i];
    e.indexer_edges[i] = {s.spec->producers[producer].node, consumer, {}, {}, false};
  }
  s.next = 0; s.active = true; return true;
}
bool Probe::finish() noexcept {
  auto& s = *state_; auto& e = s.evidence;
  const bool logical = s.mode == RoutedObservation::owner_dispatch;
  if (!s.active || s.pending || e.failed || s.next != s.spec->nodes.size() ||
      e.copies != s.spec->roles.size() || e.consumed_routes != (logical ? 0 : s.spec->route_count) ||
      std::find(s.seen.begin(), s.seen.end(), 0) != s.seen.end() ||
      std::any_of(e.indexer_edges.begin(), e.indexer_edges.end(), [](const auto& x) { return !x.observed; })) return s.fail();
  std::size_t routed_nodes = 0;
  for (const auto& c : s.spec->nodes) if (c.routed) {
    ++routed_nodes;
    const auto& role = s.spec->roles[c.route_role];
    for (std::size_t i = 0; i < c.domain.top_k; ++i) {
      std::int32_t id{}; std::memcpy(&id, s.host.data() + role.offset + i * sizeof(id), sizeof(id));
      if (logical) {
        const auto& used = e.logical_routes[c.route_offset + i];
        if (id < 0 || static_cast<std::uint32_t>(id) != used.expert_id || used.layer_id != c.domain.layer_id ||
            used.node != static_cast<std::size_t>(&c - s.spec->nodes.data()) || used.route_index != i) return s.fail();
      } else {
        const auto& used = e.routed[c.route_offset + i];
        if (id < 0 || static_cast<std::uint32_t>(id) != used.expert_id || used.layer_id != c.domain.layer_id) return s.fail();
      }
    }
  }
  if (e.logical_dispatches != (logical ? routed_nodes : 0) ||
      (logical && (!e.routed.empty() || e.routed_launches != 0))) return s.fail();
  e.complete = true; s.active = false; s.has_last = true; s.last_position = e.position; return true;
}
void Probe::poison() noexcept { static_cast<void>(state_->fail()); }
bool Probe::before_dispatch(const ResidentLaunchV1* request, const RoutedDomainDescriptorV1* domain,
    std::span<const std::uint32_t> ids, std::size_t workspace_bytes) noexcept {
  return state_->before_dispatch(request, domain, ids, workspace_bytes);
}
bool Probe::after_dispatch(const ResidentLaunchV1* request, const RoutedDomainDescriptorV1* domain,
    std::span<const std::uint32_t> ids, std::size_t workspace_bytes) noexcept {
  return state_->after_dispatch(request, domain, ids, workspace_bytes);
}
const Evidence& Probe::evidence() const noexcept { return state_->evidence; }
std::span<const Role> Probe::roles() const noexcept { return state_->spec->roles; }

struct Access {
  static bool activation(const Probe& p, const ResidentNodeDescriptorV1* const* nodes, std::size_t count) noexcept {
    if (!nodes || !count || count > p.state_->spec->nodes.size()) return false;
    for (std::size_t i = 0; i < count; ++i) {
      bool found = false;
      for (const auto& c : p.state_->spec->nodes)
        if (!c.routed && same_descriptor(nodes[i], c)) { found = true; break; }
      if (!found) return false;
    }
    return true;
  }
  static bool before(Probe& p, const ResidentLaunchV1* r) noexcept { return p.state_->before(r, Call::resident); }
  static bool after(Probe& p, const ResidentLaunchV1* r) noexcept { return p.state_->after(r, Call::resident); }
  static bool before_routed(Probe& p, const RoutedExpertLaunchV1* r) noexcept { return p.state_->before_routed(r); }
  static bool after_routed(Probe& p, const RoutedExpertLaunchV1* r) noexcept {
    return p.state_->after_routed(r);
  }
};
namespace {
template<class Plugin> struct Activation { Plugin delegate; std::shared_ptr<const void> owner; std::shared_ptr<Probe> probe; };
template<class Plugin> struct Instance {
  Activation<Plugin> activation; void* native{};
  ~Instance() {
    if (native) { try { activation.delegate.destroy(native); } catch (...) { activation.probe->poison(); } }
  }
};
using ResidentActivation = Activation<ResidentKernelPluginV1>;
using ResidentInstance = Instance<ResidentKernelPluginV1>;
using RoutedActivation = Activation<RoutedExpertKernelPluginV1>;
using RoutedInstance = Instance<RoutedExpertKernelPluginV1>;
template<class A> bool owned(const A* a) noexcept {
  return a && a->owner && a->owner.use_count() && a->probe && a->probe.use_count();
}
void* create_resident(const void* opaque, const ResidentNodeDescriptorV1* const* nodes, std::size_t count, const char** why) noexcept {
  if (why) *why = nullptr;
  const auto* a = static_cast<const ResidentActivation*>(opaque);
  if (!owned(a) || !Access::activation(*a->probe, nodes, count)) {
    if (a && a->probe) a->probe->poison();
    if (why) *why = "invalid full-target observation activation/descriptor";
    return nullptr;
  }
  try {
    auto instance = std::make_unique<ResidentInstance>(); instance->activation = *a;
    instance->native = a->delegate.create(a->owner.get(), nodes, count, why);
    if (!instance->native) { a->probe->poison(); return nullptr; } return instance.release();
  } catch (...) { a->probe->poison(); if (why) *why = "full-target observation create failed"; return nullptr; }
}
void destroy_resident(void* opaque) noexcept { delete static_cast<ResidentInstance*>(opaque); }
std::int32_t launch_resident(void* opaque, const ResidentLaunchV1* r) noexcept {
  auto* instance = static_cast<ResidentInstance*>(opaque);
  if (!instance) return invalid;
  auto& p = *instance->activation.probe;
  if (!Access::before(p, r)) return invalid;
  try {
    const auto status = instance->activation.delegate.launch(instance->native, r);
    if (status) { p.poison(); return status; }
    return Access::after(p, r) ? 0 : failed;
  } catch (...) { p.poison(); return failed; }
}
void* create_routed(const void* opaque, const PackageKernelDescriptor* package, const char** why) noexcept {
  if (why) *why = nullptr;
  const auto* a = static_cast<const RoutedActivation*>(opaque);
  if (!owned(a) || !package) {
    if (a && a->probe) a->probe->poison();
    if (why) *why = "invalid full-target routed observation activation";
    return nullptr;
  }
  try {
    auto instance = std::make_unique<RoutedInstance>(); instance->activation = *a;
    instance->native = a->delegate.create(a->owner.get(), package, why);
    if (!instance->native) { a->probe->poison(); return nullptr; } return instance.release();
  } catch (...) { a->probe->poison(); if (why) *why = "full-target routed observation create failed"; return nullptr; }
}
void destroy_routed(void* opaque) noexcept { delete static_cast<RoutedInstance*>(opaque); }
bool validate_routed(void* opaque, const ResidentNodeDescriptorV1* node, const RoutedDomainDescriptorV1* domain, const char** why) noexcept {
  auto* i = static_cast<RoutedInstance*>(opaque);
  if (!i) { if (why) *why = "missing full-target routed observation instance"; return false; }
  try { return i->activation.delegate.validate_node(i->native, node, domain, why); }
  catch (...) { i->activation.probe->poison(); if (why) *why = "routed validation threw"; return false; }
}
std::int32_t launch_routed(void* opaque, const RoutedExpertLaunchV1* r) noexcept {
  auto* i = static_cast<RoutedInstance*>(opaque); if (!i) return invalid;
  auto& p = *i->activation.probe;
  if (!Access::before_routed(p, r)) return invalid;
  try {
    const auto status = i->activation.delegate.launch(i->native, r);
    if (status) { p.poison(); return status; } return Access::after_routed(p, r) ? 0 : failed;
  } catch (...) { p.poison(); return failed; }
}
template<class P> bool identity(const P& p) noexcept {
  if (p.abi_version != kernel_plugin_abi_v1 || !p.plugin_id || !*p.plugin_id || !p.kernel_ids || !p.kernel_count) return false;
  for (std::size_t i = 0; i < p.kernel_count; ++i) if (!p.kernel_ids[i] || !*p.kernel_ids[i]) return false;
  return true;
}
} // namespace
ResidentKernelBinding observe(const ResidentKernelPluginV1& native, std::shared_ptr<const void> owner, std::shared_ptr<Probe> probe) {
  require(owner && owner.use_count() && probe && probe.use_count() && identity(native) && native.validate &&
      native.create && native.destroy && native.launch, "full-target observer needs a complete Plugin and real owners");
  auto wrapped = native; wrapped.create = &create_resident; wrapped.destroy = &destroy_resident; wrapped.launch = &launch_resident;
  return {wrapped, std::make_shared<const ResidentActivation>(ResidentActivation{native, std::move(owner), std::move(probe)})};
}
RoutedExpertKernelBinding observe_routed(const RoutedExpertKernelPluginV1& native, std::shared_ptr<const void> owner, std::shared_ptr<Probe> probe) {
  require(owner && owner.use_count() && probe && probe.use_count() && identity(native) && native.validate_package &&
      native.validate_node && native.create && native.destroy && native.launch, "full-target routed observer needs a complete Plugin and real owners");
  auto wrapped = native; wrapped.create = &create_routed; wrapped.destroy = &destroy_routed;
  wrapped.validate_node = &validate_routed; wrapped.launch = &launch_routed;
  return {wrapped, std::make_shared<const RoutedActivation>(RoutedActivation{native, std::move(owner), std::move(probe)})};
}
} // namespace mirage::experiments::full_target_runtime::observation
