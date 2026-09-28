// HOST-ONLY: literal metadata, external Plugin and queued device-copy seams.
// No model arithmetic or claim of CUDA/numerical reference qualification.
#include "observation.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace o = mirage::experiments::full_target_runtime::observation;
using Json = nlohmann::json;
bool forbid_observation_heap{};
// Keep the actual replaceable-allocation seam out of line. Inlining the test
// delete into std::allocator makes GCC misattribute malloc-backed replacements
// as new/free mismatches, and obscures what the no-allocation guard observes.
[[gnu::noinline]] void* operator new(std::size_t n) {
  if (forbid_observation_heap) throw std::bad_alloc();
  if (auto* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new[](std::size_t n) { return ::operator new(n); }
[[gnu::noinline]] void* operator new(std::size_t n, std::align_val_t a) {
  if (forbid_observation_heap) throw std::bad_alloc();
  void* p{};
  if (::posix_memalign(&p, static_cast<std::size_t>(a), n ? n : 1) == 0) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
Json fixture() {
  Json p{{"schema_version", 1}, {"plan_kind", "mirage-model-execution-plan"},
      {"identity", {{"target_sm", "sm_121"}, {"kernel_plugin_abi", 1}}},
      {"limits", {{"max_positions", 4}, {"max_tokens_per_step", 1}}},
      {"buffers", Json::array()}, {"resident_operands", Json::array()},
      {"nodes", Json::array()}, {"routed_domains", Json::array()}};
  auto buffer = [&](const char* id, const char* dtype, int width, Json shape) {
    std::size_t bytes = static_cast<std::size_t>(width), stride = 1;
    Json strides = Json::array();
    for (auto i = shape.rbegin(); i != shape.rend(); ++i) {
      strides.insert(strides.begin(), stride); stride *= i->get<std::size_t>();
    }
    bytes *= stride;
    p["buffers"].push_back({{"buffer_id", id}, {"dtype", dtype}, {"element_bytes", width},
        {"shape", shape}, {"element_strides", strides}, {"bytes", bytes}, {"alignment", 256}});
  };
  buffer("input.token_ids", "int64", 8, {1});
  buffer("input.positions", "int64", 8, {1});
  for (const char* id : {"activation.embedding", "state.residual", "layer0.norm", "layer0.attn",
       "layer0.post", "activation.layer.0.ffn_output", "layer1.norm", "layer1.attn", "layer1.post",
       "layer1.routed", "activation.layer.1.ffn_output", "output.final_hidden"})
    buffer(id, "bf16", 2, {1, 4});
  buffer("state.layer.0.mla_cache", "uint8", 1, {2, 2, 4});
  buffer("state.layer.1.mla_cache", "uint8", 1, {2, 2, 4});
  buffer("state.layer.0.indexer_cache", "uint8", 1, {2, 2, 2});
  buffer("activation.layer.0.selected_positions", "int32", 4, {1, 2});
  buffer("layer1.route_ids", "int32", 4, {1, 2});
  buffer("layer1.route_weights", "fp32", 4, {1, 2});
  buffer("output.logits", "bf16", 2, {1, 8});
  buffer("output.greedy_token", "int64", 8, {1});
  p["resident_operands"].push_back({{"view_id", "weight.a"}, {"dtype", "bf16"},
      {"element_bytes", 2}, {"shape", {1, 4}}, {"element_strides", {4, 1}}, {"bytes", 8}});
  auto node = [&](const char* id, const char* kernel, Json inputs, Json outputs,
                  Json states = Json::array(), const char* kind = "resident") {
    p["nodes"].push_back({{"node_id", id}, {"operation_id", id}, {"kernel_id", kernel},
        {"node_kind", kind}, {"kernel_plugin_abi", 1}, {"inputs", inputs}, {"outputs", outputs},
        {"mutable_state", states}, {"resident_views", Json::array()},
        {"workspace_bytes", 256}, {"workspace_alignment", 256}});
  };
  node("model.embedding", "glm_moe_dsa.embedding.v1", {"input.token_ids"}, {"activation.embedding"});
  p["nodes"][0]["resident_views"] = {"weight.a"};
  node("layer.0.input_residual_rmsnorm", "glm_moe_dsa.initialize_residual_rmsnorm.v1",
      {"activation.embedding"}, {"layer0.norm"}, {"state.residual"});
  node("layer.0.norm_rope_cache", "glm_moe_dsa.fused_norm_rope_cache.v1", {"layer0.norm"},
      {"layer0.attn"}, {"state.layer.0.mla_cache", "state.layer.0.indexer_cache"});
  node("layer.0.indexer_topk", "glm_moe_dsa.sparse_indexer_topk.v1", {"layer0.attn"},
      {"activation.layer.0.selected_positions"});
  node("layer.0.sparse_attention", "glm_moe_dsa.sparse_mla_attention.v1",
      {"layer0.attn", "state.layer.0.mla_cache", "activation.layer.0.selected_positions"}, {"layer0.attn"});
  node("layer.0.post_attention_residual_rmsnorm", "glm_moe_dsa.post_attention_residual_rmsnorm.v1",
      {"layer0.attn"}, {"layer0.post"}, {"state.residual"});
  node("layer.0.dense_swiglu", "glm_moe_dsa.fp8_dense_swiglu.v1", {"layer0.post"}, {"activation.layer.0.ffn_output"});
  node("layer.1.input_residual_rmsnorm", "glm_moe_dsa.input_residual_rmsnorm.v1",
      {"activation.layer.0.ffn_output"}, {"layer1.norm"}, {"state.residual"});
  node("layer.1.norm_rope_cache", "glm_moe_dsa.fused_norm_rope_cache.v1", {"layer1.norm"},
      {"layer1.attn"}, {"state.layer.1.mla_cache"});
  node("layer.1.sparse_attention", "glm_moe_dsa.sparse_mla_attention.v1",
      {"layer1.attn", "state.layer.1.mla_cache", "activation.layer.0.selected_positions"}, {"layer1.attn"});
  node("layer.1.post_attention_residual_rmsnorm", "glm_moe_dsa.post_attention_residual_rmsnorm.v1",
      {"layer1.attn"}, {"layer1.post"}, {"state.residual"});
  node("layer.1.router_topk", "glm_moe_dsa.router_sigmoid_noaux_topk.v1", {"layer1.post"},
      {"layer1.route_ids", "layer1.route_weights"}, Json::array(), "router");
  node("layer.1.routed_expert", "glm_moe_dsa.fp8_routed_expert.v1",
      {"layer1.post", "layer1.route_ids", "layer1.route_weights"}, {"layer1.routed"}, Json::array(), "routed-expert");
  node("layer.1.shared_expert", "glm_moe_dsa.fp8_shared_expert.v1",
      {"layer1.post", "layer1.routed"}, {"activation.layer.1.ffn_output"});
  node("model.final_rmsnorm", "glm_moe_dsa.final_rmsnorm.v1", {"activation.layer.1.ffn_output", "state.residual"}, {"output.final_hidden"});
  node("model.lm_head", "glm_moe_dsa.lm_head_logits.v1", {"output.final_hidden"}, {"output.logits"});
  node("model.greedy_argmax", "glm_moe_dsa.greedy_argmax.v1", {"output.logits"}, {"output.greedy_token"});
  p["routed_domains"].push_back({{"domain_id", "fixture.domain"}, {"layer_id", 1},
      {"router_node_id", "layer.1.router_topk"}, {"expert_node_id", "layer.1.routed_expert"},
      {"route_ids_buffer", "layer1.route_ids"}, {"route_weights_buffer", "layer1.route_weights"},
      {"expert_id_start", 0}, {"expert_count", 4}, {"top_k", 2},
      {"expert_kernel_id", "glm_moe_dsa.fp8_routed_expert.v1"}, {"expert_kernel_plugin_abi", 1}});
  return p;
}
void owns_compiler_contract_and_exact_role_layout() {
  auto plan = fixture();
  auto spec = o::make_observation_spec(plan);
  plan["nodes"][0]["operation_id"] = "mutated"; plan["buffers"] = Json::array();
  require(spec.node_count() == 17 && spec.roles().size() == 16 && spec.frame_bytes() == 152,
      "owned role/extent/node contract differs from literal fixture");
  require(spec.roles()[0].layer == 0 && spec.roles()[0].name == "input_hidden" &&
      spec.roles()[0].offset == 0 && spec.roles()[6].layer == 1 &&
      spec.roles()[7].name == "input_residual" && spec.roles()[13].name == "final_norm",
      "reference role order or layer0 residual absence differs");
}
using namespace mirage;
struct Command { void* dst; const void* src; std::size_t size; unsigned char fill; void* stream; };
std::array<Command, 4096> queue{};
std::size_t queued{}, attempts{}, failed_copy{};
bool copy_async(void* target, const void* source, std::size_t bytes, void* stream) noexcept {
  if (++attempts == failed_copy || queued == queue.size()) return false;
  queue[queued++] = {target, source, bytes, 0, stream}; return true;
}
bool fill_async(void* target, std::size_t bytes, unsigned char value, void* stream) noexcept {
  if (queued == queue.size()) return false;
  queue[queued++] = {target, nullptr, bytes, value, stream}; return true;
}
void drain() {
  for (std::size_t i = 0; i < queued; ++i) {
    const auto& q = queue[i];
    if (q.src) std::memcpy(q.dst, q.src, q.size); else std::memset(q.dst, q.fill, q.size);
  }
  queued = 0;
}
struct Memory {
  void* data{}; std::size_t bytes{};
  explicit Memory(std::size_t n) : bytes(n) {
    if (::posix_memalign(&data, 256, n ? n : 256)) throw std::bad_alloc();
    std::memset(data, 0, n);
  }
  ~Memory() { std::free(data); }
  Memory(const Memory&) = delete;
};
struct External {
  std::size_t creates{}, destroys{}, launches{}, routed_calls{}, ordinal{};
  std::size_t fail_at = SIZE_MAX;
  bool fail_create{}, throw_launch{}, change_route_on_return{};
};
bool validate(const ResidentNodeDescriptorV1*, const char**) { return true; }
bool validate_package(const PackageKernelDescriptor*, const char**) { return true; }
bool validate_domain(void*, const ResidentNodeDescriptorV1*, const RoutedDomainDescriptorV1*, const char**) { return true; }
void* create(const void* owner, const ResidentNodeDescriptorV1* const*, std::size_t, const char**) {
  auto* e = const_cast<External*>(static_cast<const External*>(owner)); ++e->creates;
  return e->fail_create ? nullptr : e;
}
void* create_routed(const void* owner, const PackageKernelDescriptor*, const char**) {
  return create(owner, nullptr, 0, nullptr);
}
void destroy(void* owner) { ++static_cast<External*>(owner)->destroys; }
std::int32_t launch(void* owner, const ResidentLaunchV1* r) {
  auto& e = *static_cast<External*>(owner); ++e.launches;
  if (e.throw_launch) throw std::runtime_error("external ABI violation");
  if (e.ordinal++ == e.fail_at) return 17;
  static constexpr std::int32_t ids[]{0, 1};
  for (std::size_t i = 0; i < r->descriptor->output_count; ++i) {
    const auto& d = r->descriptor->outputs[i];
    const bool route = std::string_view(d.buffer_id) == "layer1.route_ids";
    if (!(route ? copy_async(r->outputs[i], ids, sizeof(ids), r->stream) :
        fill_async(r->outputs[i], d.bytes, static_cast<unsigned char>(e.ordinal), r->stream))) return 3;
  }
  for (std::size_t i = 0; i < r->descriptor->mutable_state_count; ++i)
    if (!fill_async(r->mutable_state[i], r->descriptor->mutable_state[i].bytes,
        static_cast<unsigned char>(0x80 + e.ordinal), r->stream)) return 3;
  return 0;
}
std::int32_t launch_routed(void* owner, const RoutedExpertLaunchV1* r) {
  ++static_cast<External*>(owner)->routed_calls;
  const ResidentLaunchV1 ordinary{r->descriptor, r->inputs, r->outputs, r->mutable_state,
      r->resident_operands, r->workspace, r->tokens, r->session_id, r->position, r->stream};
  const auto result = launch(owner, &ordinary);
  if (static_cast<External*>(owner)->change_route_on_return)
    ++const_cast<RoutedExpertBindingV1*>(r->routes)[0].expected_generation;
  return result;
}
const char* kernel_ids[]{"external.literal.v1"};
const ResidentKernelPluginV1 native{1, "external.literal", kernel_ids, 1, validate, create, destroy, launch};
const RoutedExpertKernelPluginV1 native_routed{1, "external.literal.routed", kernel_ids, 1,
    validate_package, create_routed, destroy, validate_domain, launch_routed};
struct Node {
  std::vector<RuntimeTensorDescriptorV1> inputs, outputs, states;
  std::vector<ResidentOperandDescriptorV1> operands;
  std::vector<const void*> input_ptrs, operand_ptrs;
  std::vector<void*> output_ptrs, state_ptrs;
  ResidentNodeDescriptorV1 descriptor{};
  ResidentLaunchV1 request{};
};
struct Fixture {
  Json plan = fixture();
  o::ObservationSpec spec = o::make_observation_spec(plan);
  Memory host{spec.frame_bytes()};
  std::span<std::byte> frame{static_cast<std::byte*>(host.data), host.bytes};
  std::shared_ptr<o::Probe> probe;
  std::shared_ptr<External> external = std::make_shared<External>();
  std::map<std::string, std::unique_ptr<Memory>> memory;
  std::map<std::string, RuntimeTensorDescriptorV1> buffers;
  std::vector<std::unique_ptr<Node>> nodes;
  std::vector<const ResidentNodeDescriptorV1*> selected;
  Memory workspace{256}, operand{8}, blocks{512};
  ResidentKernelBinding binding = o::observe(native, external, probe);
  RoutedExpertKernelBinding routed = o::observe_routed(native_routed, external, probe);
  void* instance{}; void* routed_instance{};
  RoutedDomainDescriptorV1 domain{1, 0, 4, 2};
  std::array<RoutedExpertBindingV1, 2> routes{};
  std::array<std::uint32_t, 2> logical_ids{0, 1};
  explicit Fixture(o::RoutedObservation mode = o::RoutedObservation::local_plugin)
      : probe(std::make_shared<o::Probe>(spec, frame, &copy_async, mode)) {
    queued = attempts = failed_copy = 0;
    std::fill(frame.begin(), frame.end(), std::byte{0xee});
    for (const auto& row : plan.at("buffers")) {
      const auto id = row.at("buffer_id").get<std::string>();
      const std::map<std::string, ScalarType> types{{"int64", ScalarType::int64}, {"int32", ScalarType::int32},
          {"uint8", ScalarType::uint8}, {"bf16", ScalarType::bf16}, {"fp32", ScalarType::fp32}};
      RuntimeTensorDescriptorV1 d{row.at("buffer_id").get_ref<const std::string&>().c_str(), row.at("bytes"),
          types.at(row.at("dtype")), static_cast<std::uint32_t>(row.at("shape").size()), {}, {}};
      for (std::size_t i = 0; i < d.rank; ++i) { d.shape[i] = row.at("shape")[i]; d.element_strides[i] = row.at("element_strides")[i]; }
      buffers.emplace(id, d); memory.emplace(id, std::make_unique<Memory>(d.bytes));
    }
    for (const auto& raw : plan.at("nodes")) {
      auto n = std::make_unique<Node>();
      auto add = [&](const char* key, auto& descriptions, auto& pointers) {
        for (const auto& value : raw.at(key)) {
          const auto id = value.get<std::string>(); descriptions.push_back(buffers.at(id)); pointers.push_back(memory.at(id)->data);
        }
      };
      add("inputs", n->inputs, n->input_ptrs); add("outputs", n->outputs, n->output_ptrs);
      add("mutable_state", n->states, n->state_ptrs);
      if (!raw.at("resident_views").empty()) {
        n->operands.push_back({"weight.a", 0, 8, ScalarType::bf16, 2, {1, 4}, {4, 1}});
        n->operand_ptrs.push_back(operand.data);
      }
      n->descriptor = {raw.at("operation_id").get_ref<const std::string&>().c_str(),
          raw.at("kernel_id").get_ref<const std::string&>().c_str(), "sm_121", 256, 256,
          n->inputs.data(), n->inputs.size(), n->outputs.data(), n->outputs.size(), n->states.data(), n->states.size(),
          n->operands.data(), n->operands.size()};
      n->request = {&n->descriptor, n->input_ptrs.data(), n->output_ptrs.data(), n->state_ptrs.data(),
          n->operand_ptrs.data(), workspace.data, 1, 7, 0, reinterpret_cast<void*>(0x1000)};
      if (raw.at("node_kind") != "routed-expert") selected.push_back(&n->descriptor);
      nodes.push_back(std::move(n));
    }
    for (std::size_t i = 0; i < routes.size(); ++i)
      routes[i] = {1, static_cast<std::uint32_t>(i), i, 11 + i,
          static_cast<std::byte*>(blocks.data) + 256 * i, 256};
    instance = binding.plugin.create(binding.activation_input.get(), selected.data(), selected.size(), nullptr);
    PackageKernelDescriptor package{};
    routed_instance = routed.plugin.create(routed.activation_input.get(), &package, nullptr);
    require(instance && routed_instance, "external Plugin activation failed");
  }
  ~Fixture() {
    drain();
    if (instance) binding.plugin.destroy(instance);
    if (routed_instance) routed.plugin.destroy(routed_instance);
  }
  int call(std::size_t i) {
    auto& r = nodes.at(i)->request;
    if (i != 12) return binding.plugin.launch(instance, &r);
    const RoutedExpertLaunchV1 request{r.descriptor, &domain, routes.data(), routes.size(),
        r.inputs, r.outputs, r.mutable_state, r.resident_operands, r.workspace, r.descriptor->workspace_bytes,
        r.tokens, r.session_id, r.position, r.stream};
    return routed.plugin.launch(routed_instance, &request);
  }
  void run() {
    require(probe->begin(), "begin rejected");
    for (std::size_t i = 0; i < nodes.size(); ++i) require(call(i) == 0, "actual external launch rejected");
    drain(); require(probe->finish(), "complete literal graph rejected");
  }
  bool before_dispatch() {
    return probe->before_dispatch(&nodes[12]->request, &domain, logical_ids, workspace.bytes);
  }
  bool after_dispatch() {
    return probe->after_dispatch(&nodes[12]->request, &domain, logical_ids, workspace.bytes);
  }
  int call_dispatch(std::size_t i) {
    if (i != 12) return call(i);
    if (!before_dispatch()) return 1;
    // Literal owner-work stand-in, not a local routed Plugin invocation or
    // numerical Oracle. It queues the same output as the old literal Plugin.
    const auto status = launch(external.get(), &nodes[i]->request);
    if (status) { probe->poison(); return status; }
    return after_dispatch() ? 0 : 1;
  }
  void before_router_dispatch() {
    require(probe->begin(), "logical prefix begin rejected");
    for (std::size_t i = 0; i < 12; ++i) require(call(i) == 0, "logical prefix rejected");
  }
};
void actual_delegates_and_deferred_copies_keep_pre_post_state() {
  Fixture f; f.run();
  const auto& evidence = f.probe->evidence();
  require(evidence.complete && !evidence.failed && evidence.total_launches == 17 &&
      evidence.resident_launches == 16 && evidence.routed_launches == 1 && evidence.copies == 16 &&
      evidence.consumed_routes == 2 && evidence.routed[1].expert_id == 1 &&
      evidence.routed[1].expected_generation == 12 && evidence.indexer_edges.size() == 2 &&
      evidence.indexer_edges[1].observed && evidence.indexer_edges[1].producer.node == 3 &&
      evidence.indexer_edges[1].consumer.node == 9, "complete evidence does not reflect actual delegates");
  auto first = [&](std::size_t role) { return std::to_integer<unsigned>(f.frame[f.spec.roles()[role].offset]); };
  require(first(0) == 1 && first(2) == 0x86 && first(7) == 0x86 && first(9) == 0x8b,
      "in-place residual PRE/POST capture did not preserve stream ordering");
  require(f.external->creates == 2 && f.external->launches == 17 && f.external->routed_calls == 1,
      "the real external Plugin was replaced or skipped");
}
void observation_frame_cannot_overwrite_borrowed_descriptors() {
  Fixture f;
  static_assert(sizeof(RuntimeTensorDescriptorV1) < 152);
  auto* in_frame = std::construct_at(reinterpret_cast<RuntimeTensorDescriptorV1*>(f.frame.data()), f.nodes[0]->inputs[0]);
  f.nodes[0]->descriptor.inputs = in_frame;
  require(f.probe->begin(), "begin failed");
  require(f.call(0) != 0 && f.external->launches == 0 && attempts == 0,
      "frame alias of native descriptor metadata reached delegate");
  require(!f.probe->finish() && f.probe->evidence().failed, "descriptor alias was not sticky");
  std::destroy_at(in_frame);
}
void changed_consumed_capability_cannot_be_reported_as_original() {
  Fixture f; f.external->change_route_on_return = true;
  require(f.probe->begin(), "begin failed");
  for (std::size_t i = 0; i < 12; ++i) require(f.call(i) == 0, "prefix rejected");
  require(f.call(12) != 0 && f.external->routed_calls == 1,
      "mutated native generation was silently reported as the pre-call capability");
  drain(); require(!f.probe->finish() && f.probe->evidence().failed, "changed route did not poison observation");
}
void complete_step_uses_no_launch_heap_and_keeps_generations_owned() {
  Fixture f;
  struct NoHeap { NoHeap() { forbid_observation_heap = true; } ~NoHeap() { forbid_observation_heap = false; } } ban;
  f.run();
  f.routes[0] = {};
  require(f.probe->evidence().routed[0].expected_generation == 11 &&
      f.probe->evidence().routed[0].block_bytes == 256, "borrowed route array changed owned completed evidence");
}
void malformed_descriptor_is_rejected_before_copy_or_native() {
  for (unsigned variant = 0; variant != 10; ++variant) {
    Fixture f; auto& n = *f.nodes[0];
    if (variant == 0) n.descriptor.input_count = 2; // Only ONE stored descriptor and pointer.
    if (variant == 1) n.inputs[0].rank = 4;
    if (variant == 2) n.inputs[0].element_strides[0] = 2;
    if (variant == 3) n.inputs[0].dtype = ScalarType::fp32;
    if (variant == 4) n.descriptor.kernel_id = "wrong.kernel";
    if (variant == 5) n.descriptor.workspace_bytes = 255;
    if (variant == 6) n.request.workspace = static_cast<std::byte*>(f.workspace.data) + 1;
    if (variant == 7) n.operands[0].offset = 4096;
    if (variant == 8) n.output_ptrs[0] = reinterpret_cast<void*>(UINTPTR_MAX - 3);
    if (variant == 9) n.descriptor.target_sm = "sm_120";
    require(f.probe->begin() && f.call(0) != 0 && f.external->launches == 0 && attempts == 0,
        "wrong descriptor/range reached copy or delegate");
    drain(); require(!f.probe->finish() && !f.probe->begin(), "invalid descriptor did not latch");
  }
}
void frame_aliases_are_rejected_without_native_writes() {
  for (unsigned variant = 0; variant != 3; ++variant) {
    Fixture f; auto& n = *f.nodes[0];
    if (variant == 0) n.output_ptrs[0] = f.frame.data();
    if (variant == 1) n.operand_ptrs[0] = f.frame.data();
    if (variant == 2) { n.request.workspace = f.frame.data(); n.descriptor.workspace_bytes = 256; }
    require(f.probe->begin() && f.call(0) != 0 && f.external->launches == 0 && attempts == 0,
        "live device range aliases observation storage");
  }
}
void equal_bytes_wrong_source_and_previous_position_topk_are_rejected() {
  for (unsigned variant = 0; variant != 3; ++variant) {
    Fixture f; Memory impostor{8};
    if (variant != 0) {
      f.run(); std::memcpy(impostor.data, f.memory.at("activation.layer.0.selected_positions")->data, 8);
      for (auto& node : f.nodes) node->request.position = 1;
      f.external->ordinal = 0;
    }
    require(f.probe->begin(variant ? 1 : 0), "next position rejected");
    for (std::size_t i = 0; i < 9; ++i) require(f.call(i) == 0, "prefix rejected");
    drain();
    if (variant == 0) std::memcpy(impostor.data, f.memory.at("activation.layer.0.selected_positions")->data, 8);
    if (variant == 2) f.nodes[9]->request.position = 0;
    else f.nodes[9]->input_ptrs[2] = impostor.data;
    const auto launches = f.external->launches;
    require(f.call(9) != 0 && f.external->launches == launches && !f.probe->finish(),
        "equal-value or stale source passed actual producer identity check");
  }
}
void actual_router_bytes_must_equal_consumed_route_order() {
  Fixture f; f.routes[0].expert_id = 2;
  require(f.probe->begin(), "begin failed");
  for (std::size_t i = 0; i < f.nodes.size(); ++i) require(f.call(i) == 0, "valid-address consumption rejected early");
  drain();
  require(f.external->routed_calls == 1 && !f.probe->finish() && f.probe->evidence().failed,
      "Router raw IDs were not compared with the actual consumed route order");
}
void partial_graph_order_session_and_repeated_callbacks_fail_closed() {
  for (unsigned variant = 0; variant != 5; ++variant) {
    Fixture f; require(f.probe->begin(), "begin failed");
    if (variant == 0) { require(!f.probe->finish(), "empty graph passed"); continue; }
    require(f.call(0) == 0, "embedding rejected");
    if (variant == 1) require(f.call(0) != 0, "repeated node passed");
    if (variant == 2) require(f.call(2) != 0, "skipped node passed");
    if (variant == 3) { f.nodes[1]->request.session_id = 8; require(f.call(1) != 0, "session switched mid-step"); }
    if (variant == 4) { f.nodes[1]->request.stream = reinterpret_cast<void*>(0x2000); require(f.call(1) != 0, "stream switched mid-step"); }
    drain(); require(!f.probe->finish() && !f.probe->begin(), "partial failure was reusable");
  }
}
void every_partial_copy_failure_is_sticky_and_drainable() {
  for (std::size_t failure = 1; failure <= 17; ++failure) {
    Fixture f; failed_copy = failure; require(f.probe->begin(), "begin failed");
    bool rejected = false;
    for (std::size_t i = 0; i < f.nodes.size(); ++i) if (f.call(i) != 0) { rejected = true; break; }
    require(rejected && attempts == failure && f.probe->evidence().failed, "actual copy failure was swallowed");
    drain();
    require(!f.probe->finish() && !f.probe->begin(), "copy failure did not remain sticky after drain");
  }
}
void native_failure_cannot_publish_complete_and_owners_survive_wrappers() {
  for (unsigned variant = 0; variant != 3; ++variant) {
    Fixture f;
    f.external->fail_at = variant == 0 ? 1 : 12;
    if (variant == 2) f.external->throw_launch = true;
    require(f.probe->begin(), "begin failed");
    bool rejected = false;
    for (std::size_t i = 0; i < f.nodes.size(); ++i) if (f.call(i) != 0) { rejected = true; break; }
    require(rejected && f.probe->evidence().failed && !f.probe->finish(), "native failure became a successful frame");
    const std::weak_ptr<o::Probe> weak = f.probe;
    f.probe.reset(); f.binding.activation_input.reset(); f.routed.activation_input.reset();
    require(!weak.expired(), "active native instances did not retain Probe owner");
    drain(); f.binding.plugin.destroy(f.instance); f.instance = nullptr;
    require(!weak.expired(), "routed instance did not retain observer through drain");
    f.routed.plugin.destroy(f.routed_instance); f.routed_instance = nullptr;
    require(weak.expired() && f.external->destroys == 2, "delegate or observer was not retired exactly once");
  }
}
void activation_rejects_nonowners_and_failed_native_create() {
  Fixture f;
  std::shared_ptr<const void> no_owner(std::shared_ptr<const void>{}, f.external.get());
  bool rejected = false;
  try { static_cast<void>(o::observe(native, no_owner, f.probe)); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "ownerless alias accepted");
  f.external->fail_create = true;
  auto* instance = f.binding.plugin.create(f.binding.activation_input.get(), f.selected.data(), f.selected.size(), nullptr);
  require(instance == nullptr && f.external->creates == 3 && f.probe->evidence().failed,
      "failed real create was replaced or not recorded");
}
void malformed_routed_create_latches_the_owned_observer() {
  Fixture f;
  auto* instance = f.routed.plugin.create(f.routed.activation_input.get(), nullptr, nullptr);
  require(instance == nullptr && f.external->creates == 2 && f.probe->evidence().failed && !f.probe->begin(),
      "rejected routed activation left the owned observer reusable");
}
void completed_position_can_advance_or_reset_but_cannot_skip() {
  Fixture f; f.run();
  for (auto& node : f.nodes) node->request.position = 1;
  f.external->ordinal = 0;
  require(f.probe->begin(1), "next position rejected");
  for (std::size_t i = 0; i < f.nodes.size(); ++i) require(f.call(i) == 0, "next-position delegate rejected");
  drain(); require(f.probe->finish() && f.probe->evidence().epoch == 2, "second complete position rejected");
  // begin(0) is the caller's explicit reset boundary, not proof Runtime reset.
  require(f.probe->begin(0) && f.probe->evidence().epoch == 3, "explicit reset boundary rejected");
  f.probe->poison(); require(!f.probe->begin(0), "poison was cleared by reset");
  Fixture g; g.run(); require(!g.probe->begin(2), "position skip accepted");
}
void malformed_plan_capture_roles_and_topology_are_rejected() {
  for (unsigned variant = 0; variant != 5; ++variant) {
    auto p = fixture();
    if (variant == 0) p["nodes"].erase(p["nodes"].end() - 1);
    if (variant == 1) p["nodes"][9]["inputs"][2] = "layer1.route_ids";
    if (variant == 2) p["buffers"][2]["bytes"] = 7;
    if (variant == 3) p["buffers"][2]["element_strides"][1] = 2;
    if (variant == 4) p["routed_domains"][0]["top_k"] = 3;
    bool rejected = false;
    try { static_cast<void>(o::make_observation_spec(p)); } catch (const std::exception&) { rejected = true; }
    require(rejected, "incomplete/invalid role or producer topology accepted");
  }
}
void logical_capture_matches_local_bytes_without_local_capabilities_or_launch_heap() {
  Fixture local; local.run();
  const std::vector<std::byte> expected(local.frame.begin(), local.frame.end());
  Fixture f(o::RoutedObservation::owner_dispatch);
  require(f.probe->evidence().routed.empty() && f.probe->evidence().logical_routes.size() == 2,
      "logical route storage was not reserved separately at construction");
  const auto* storage = f.probe->evidence().logical_routes.data();
  struct NoHeap { NoHeap() { forbid_observation_heap = true; } ~NoHeap() { forbid_observation_heap = false; } } ban;
  const std::array<std::uint64_t, 4> positions{0, 1, 0, 0};
  for (std::size_t step = 0; step < positions.size(); ++step) {
    for (auto& node : f.nodes) { node->request.position = positions[step]; node->request.session_id = step == 3 ? 8 : 7; }
    f.external->ordinal = 0;
    require(f.probe->begin(positions[step]), "logical consecutive/reset begin rejected");
    for (std::size_t i = 0; i < f.nodes.size(); ++i) require(f.call_dispatch(i) == 0, "logical node rejected");
    drain(); require(f.probe->finish(), "complete logical graph rejected");
    const auto& e = f.probe->evidence();
    require(e.complete && !e.failed && e.total_launches == 16 && e.resident_launches == 16 &&
        e.routed_launches == 0 && e.consumed_routes == 0 && e.routed.empty() && e.logical_dispatches == 1 &&
        e.logical_routes.size() == 2 && e.logical_routes.data() == storage && e.copies == 16 &&
        e.epoch == step + 1 && e.position == positions[step] && e.session_id == (step == 3 ? 8 : 7) &&
        e.indexer_edges[1].observed && e.indexer_edges[1].producer.node == 3 &&
        e.indexer_edges[1].consumer.node == 9 && f.external->routed_calls == 0,
        "logical capture counters, Indexer or storage lifetime differs");
    for (std::size_t i = 0; i < e.logical_routes.size(); ++i)
      require(e.logical_routes[i].node == 12 && e.logical_routes[i].route_index == i &&
          e.logical_routes[i].layer_id == 1 && e.logical_routes[i].expert_id == i,
          "logical evidence is not original Plan domain/order");
    require(std::equal(expected.begin(), expected.end(), f.frame.begin()), "logical/local capture bytes differ");
  }
  f.logical_ids = {3, 2};
  require(f.probe->evidence().logical_routes[0].expert_id == 0, "caller IDs changed owned completed evidence");
}
void logical_mode_cannot_mix_with_local_plugin_or_resident_completion() {
  Fixture local; local.before_router_dispatch();
  require(!local.before_dispatch() && local.external->routed_calls == 0 && !local.probe->finish(),
      "local lifetime accepted logical dispatch");
  drain();
  for (unsigned variant = 0; variant != 5; ++variant) {
    Fixture f(o::RoutedObservation::owner_dispatch); f.before_router_dispatch();
    if (variant < 2) require(f.before_dispatch(), "valid before dispatch failed");
    if (variant == 0 || variant == 2) require(f.call(12) != 0, "logical lifetime accepted local routed Plugin");
    if (variant == 1) require(f.binding.plugin.launch(f.instance, &f.nodes[12]->request) != 0,
        "resident wrapper completed a logical dispatch");
    if (variant == 3) require(!f.after_dispatch(), "logical after without before succeeded");
    if (variant == 4) {
      require(f.before_dispatch() && f.after_dispatch(), "logical callback pair rejected");
      require(!f.after_dispatch(), "repeated logical after succeeded");
    }
    require(f.external->routed_calls == 0 && f.external->launches == 12 && !f.probe->finish() &&
        !f.probe->begin(), "mixed mode advanced a delegate or failed to poison");
  }
  bool rejected = false;
  try { Fixture invalid_mode(static_cast<o::RoutedObservation>(99)); }
  catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "unknown lifetime mode accepted");
}
void logical_domain_request_ids_and_workspace_are_checked_before_work() {
  for (unsigned variant = 0; variant != 21; ++variant) {
    Fixture f(o::RoutedObservation::owner_dispatch); f.before_router_dispatch();
    auto* request = &f.nodes[12]->request; const auto* domain = &f.domain;
    std::array<std::uint32_t, 3> larger{0, 1, 2};
    std::span<const std::uint32_t> ids = f.logical_ids;
    std::size_t bytes = f.workspace.bytes;
    if (variant == 0) request = nullptr;
    if (variant == 1) domain = nullptr;
    if (variant == 2) ++f.domain.layer_id;
    if (variant == 3) ++f.domain.expert_id_start;
    if (variant == 4) ++f.domain.expert_count;
    if (variant == 5) --f.domain.top_k;
    if (variant == 6) f.logical_ids[1] = f.logical_ids[0];
    if (variant == 7) f.logical_ids[1] = 4;
    if (variant == 8) f.logical_ids[1] = UINT32_MAX;
    if (variant == 9) ids = {};
    if (variant == 10) ids = ids.first(1);
    if (variant == 11) ids = larger;
    if (variant == 12) --bytes;
    if (variant == 13) ++bytes;
    if (variant == 14) request->tokens = 2;
    if (variant == 15) ++request->session_id;
    if (variant == 16) ++request->position;
    if (variant == 17) request->stream = nullptr;
    if (variant == 18) request->workspace = static_cast<std::byte*>(f.workspace.data) + 1;
    if (variant == 19) f.nodes[12]->inputs[0].dtype = ScalarType::fp32;
    if (variant == 20) request->inputs = nullptr;
    const auto copies = attempts;
    require(!f.probe->before_dispatch(request, domain, ids, bytes) && attempts == copies &&
        f.probe->evidence().logical_dispatches == 0 && !f.probe->finish() && !f.probe->begin(),
        "invalid logical request produced evidence or escaped sticky failure");
  }
}
void logical_after_revalidates_domain_ids_workspace_and_launch_identity() {
  for (unsigned variant = 0; variant != 21; ++variant) {
    Fixture f(o::RoutedObservation::owner_dispatch); f.before_router_dispatch();
    require(f.before_dispatch(), "valid before dispatch rejected");
    auto* request = &f.nodes[12]->request; auto domain_copy = f.domain;
    const auto* domain = &f.domain;
    std::array<std::uint32_t, 3> larger{0, 1, 2};
    auto ids_copy = f.logical_ids;
    std::span<const std::uint32_t> ids = f.logical_ids;
    std::size_t bytes = f.workspace.bytes;
    auto descriptor_copy = *request->descriptor;
    if (variant == 0) request = nullptr;
    if (variant == 1) domain = nullptr;
    if (variant == 2) ++f.domain.layer_id;
    if (variant == 3) ++f.domain.expert_id_start;
    if (variant == 4) ++f.domain.expert_count;
    if (variant == 5) --f.domain.top_k;
    if (variant == 6) domain = &domain_copy;
    if (variant == 7) f.logical_ids[0] = 2; // Still distinct and in-domain, but not the original IDs.
    if (variant == 8) std::swap(f.logical_ids[0], f.logical_ids[1]);
    if (variant == 9) ids = ids_copy;
    if (variant == 10) ids = ids.first(1);
    if (variant == 11) ids = larger;
    if (variant == 12) --bytes;
    if (variant == 13) ++bytes;
    if (variant == 14) ++request->session_id;
    if (variant == 15) ++request->position;
    if (variant == 16) request->stream = reinterpret_cast<void*>(0x2000);
    if (variant == 17) request->descriptor = &descriptor_copy;
    if (variant == 18) request->workspace = f.blocks.data;
    if (variant == 19) f.nodes[12]->input_ptrs[0] = f.blocks.data;
    if (variant == 20) f.nodes[12]->descriptor.workspace_bytes = 255;
    const auto copies = attempts;
    require(!f.probe->after_dispatch(request, domain, ids, bytes) && attempts == copies &&
        !f.probe->finish() && f.probe->evidence().failed && !f.probe->begin(),
        "logical after accepted changed domain/IDs/workspace/request");
  }
}
void logical_frame_aliases_and_stale_indexer_still_fail_closed() {
  for (unsigned variant = 0; variant != 8; ++variant) {
    Fixture f(o::RoutedObservation::owner_dispatch); f.before_router_dispatch(); drain();
    auto* request = &f.nodes[12]->request; const auto* domain = &f.domain;
    std::span<const std::uint32_t> ids = f.logical_ids;
    if (variant == 0) request = std::construct_at(reinterpret_cast<ResidentLaunchV1*>(f.frame.data()), *request);
    if (variant == 1) domain = std::construct_at(reinterpret_cast<RoutedDomainDescriptorV1*>(f.frame.data()), f.domain);
    if (variant == 2) {
      auto* pointer = reinterpret_cast<std::uint32_t*>(f.frame.data());
      std::construct_at(pointer, 0U); std::construct_at(pointer + 1, 1U); ids = {pointer, 2};
    }
    if (variant == 3) f.nodes[12]->input_ptrs[0] = f.frame.data();
    if (variant == 4) f.nodes[12]->output_ptrs[0] = f.frame.data();
    if (variant == 5) request->workspace = f.frame.data();
    if (variant == 6) request = reinterpret_cast<ResidentLaunchV1*>(reinterpret_cast<std::byte*>(request) + 1);
    if (variant == 7) domain = reinterpret_cast<const RoutedDomainDescriptorV1*>(reinterpret_cast<const std::byte*>(domain) + 1);
    const auto copies = attempts;
    require(!f.probe->before_dispatch(request, domain, ids, f.workspace.bytes) && attempts == copies &&
        f.probe->evidence().logical_dispatches == 0 && !f.probe->finish(), "logical metadata/range aliases frame");
  }
  Fixture f(o::RoutedObservation::owner_dispatch); Memory impostor{8};
  require(f.probe->begin(), "logical begin rejected");
  for (std::size_t i = 0; i < 9; ++i) require(f.call(i) == 0, "logical shared-indexer prefix rejected");
  drain(); std::memcpy(impostor.data, f.memory.at("activation.layer.0.selected_positions")->data, 8);
  f.nodes[9]->input_ptrs[2] = impostor.data;
  require(f.call(9) != 0 && !f.probe->finish(), "logical mode weakened actual Indexer identity");
}
void logical_ids_do_not_overwrite_router_capture_and_require_completed_raw_match() {
  for (unsigned variant = 0; variant != 3; ++variant) {
    Fixture f(o::RoutedObservation::owner_dispatch);
    if (variant == 1) f.logical_ids = {1, 0}; // Valid metadata, wrong real Router order.
    require(f.probe->begin(), "logical begin rejected");
    for (std::size_t i = 0; i < f.nodes.size(); ++i) require(f.call_dispatch(i) == 0, "logical node rejected");
    require(std::all_of(f.frame.begin(), f.frame.end(), [](auto b) { return b == std::byte{0xee}; }),
        "logical evidence overwrote deferred actual numeric capture");
    f.logical_ids = {3, 2}; // The consumer's host scratch is no longer borrowed after completion.
    if (variant == 2) require(!f.probe->finish(), "initial undrained frame became complete");
    drain();
    if (variant == 0) require(f.probe->finish() && f.probe->evidence().logical_routes[0].expert_id == 0,
        "owned logical evidence failed after actual drain");
    else require(!f.probe->finish() && f.probe->evidence().failed && !f.probe->begin(),
        "Router mismatch/undrained failure was not sticky");
  }
  for (std::size_t failure = 1; failure <= 17; ++failure) {
    Fixture f(o::RoutedObservation::owner_dispatch); failed_copy = failure;
    require(f.probe->begin(), "logical begin rejected"); bool rejected = false;
    for (std::size_t i = 0; i < f.nodes.size(); ++i) if (f.call_dispatch(i) != 0) { rejected = true; break; }
    drain(); require(rejected && !f.probe->finish() && !f.probe->begin(), "logical copy failure was swallowed");
  }
}
void complete_compiler_plan_stdin() {
  // The test driver authenticates stdin's source SHA. This checks only Plan
  // transport/observation layout, never actual execution or numerical values.
  std::string raw; char block[4096];
  while (std::cin.read(block, sizeof(block)) || std::cin.gcount()) {
    require(raw.size() + static_cast<std::size_t>(std::cin.gcount()) <= 32 * 1024 * 1024, "Plan test input exceeds bound");
    raw.append(block, static_cast<std::size_t>(std::cin.gcount()));
  }
  require(std::cin.eof(), "Plan stdin failed");
  const auto spec = o::make_observation_spec(Json::parse(raw));
  require(spec.node_count() == 1150 && spec.roles().size() == 566 && spec.frame_bytes() == 11689320,
      "frozen complete compiler Plan observation extent differs");
  std::cout << "PASS full compiler Plan: 1150 nodes, 566 roles, 11689320 bytes (host only)\n";
}
} // namespace
int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--plan-stdin") { complete_compiler_plan_stdin(); return 0; }
    require(argc == 1, "unexpected test argument");
    owns_compiler_contract_and_exact_role_layout(); std::cout << "PASS owned role contract\n";
    actual_delegates_and_deferred_copies_keep_pre_post_state(); std::cout << "PASS actual delegates and deferred copies\n";
    observation_frame_cannot_overwrite_borrowed_descriptors(); std::cout << "PASS descriptor storage alias rejection\n";
    changed_consumed_capability_cannot_be_reported_as_original(); std::cout << "PASS changed consumed capability rejection\n";
    complete_step_uses_no_launch_heap_and_keeps_generations_owned(); std::cout << "PASS no launch heap and owned routes\n";
    malformed_descriptor_is_rejected_before_copy_or_native(); std::cout << "PASS exact descriptor prechecks\n";
    frame_aliases_are_rejected_without_native_writes(); std::cout << "PASS device frame aliases\n";
    equal_bytes_wrong_source_and_previous_position_topk_are_rejected(); std::cout << "PASS actual producer identity\n";
    actual_router_bytes_must_equal_consumed_route_order(); std::cout << "PASS Router versus consumed IDs\n";
    partial_graph_order_session_and_repeated_callbacks_fail_closed(); std::cout << "PASS ordered complete graph\n";
    every_partial_copy_failure_is_sticky_and_drainable(); std::cout << "PASS partial copy failures\n";
    native_failure_cannot_publish_complete_and_owners_survive_wrappers(); std::cout << "PASS native failure and owner retirement\n";
    activation_rejects_nonowners_and_failed_native_create(); std::cout << "PASS owner/create failures\n";
    malformed_routed_create_latches_the_owned_observer(); std::cout << "PASS routed activation failure is sticky\n";
    completed_position_can_advance_or_reset_but_cannot_skip(); std::cout << "PASS position/reset contract\n";
    malformed_plan_capture_roles_and_topology_are_rejected(); std::cout << "PASS malformed Plan rejection\n";
    logical_capture_matches_local_bytes_without_local_capabilities_or_launch_heap(); std::cout << "PASS logical capture/reset/no heap\n";
    logical_mode_cannot_mix_with_local_plugin_or_resident_completion(); std::cout << "PASS fixed logical/local mode\n";
    logical_domain_request_ids_and_workspace_are_checked_before_work(); std::cout << "PASS logical before contract\n";
    logical_after_revalidates_domain_ids_workspace_and_launch_identity(); std::cout << "PASS logical after mutation contract\n";
    logical_frame_aliases_and_stale_indexer_still_fail_closed(); std::cout << "PASS logical aliases/Indexer identity\n";
    logical_ids_do_not_overwrite_router_capture_and_require_completed_raw_match(); std::cout << "PASS logical actual Router/drain/copy failure\n";
  }
  catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
