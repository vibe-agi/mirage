// Host contract only: real prefix Probe, external Plugin/async-copy seam.
// Literal device writes do not emulate model mathematics or establish CUDA parity.
#include "prefix3_producer_negative.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

bool forbid_heap{};
void* operator new(std::size_t bytes) {
  if (forbid_heap) throw std::bad_alloc();
  if (auto* pointer = std::malloc(bytes ? bytes : 1)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_heap) throw std::bad_alloc();
  void* pointer{};
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), bytes ? bytes : 1) == 0) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) { return ::operator new(bytes, alignment); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

namespace p = mirage::experiments::prefix3_probe;
namespace n = mirage::experiments::prefix3_producer_negative;
using namespace mirage;
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
struct Memory {
  std::size_t size;
  std::byte* data;
  explicit Memory(std::size_t bytes) : size(bytes), data(static_cast<std::byte*>(
      ::operator new(bytes, std::align_val_t{256}))) { std::memset(data, 0, size); }
  ~Memory() { ::operator delete(data, std::align_val_t{256}); }
  Memory(const Memory&) = delete;
  Memory& operator=(const Memory&) = delete;
  std::span<std::byte> span() { return {data, size}; }
};
struct OwnedStorage { Memory audit{32768}, stale{8192}; };
struct Command { void* dst; const void* src; std::size_t bytes; unsigned char fill; void* stream; };
struct Driver {
  std::array<Command, 2048> commands{};
  std::size_t queued{}, injection_copies{}, device_copies{}, fail_injection_copy{};
  bool wrong_stream{};
  void* stream{reinterpret_cast<void*>(0x1000)};
  bool copy(void* dst, const void* src, std::size_t bytes, void* actual) noexcept {
    if (actual != stream) wrong_stream = true;
    if (queued == commands.size()) return false;
    commands[queued++] = {dst, src, bytes, 0, actual};
    return true;
  }
  void fill(void* dst, std::size_t bytes, unsigned char value, void* actual) {
    require(queued < commands.size(), "external command buffer exhausted");
    commands[queued++] = {dst, nullptr, bytes, value, actual};
  }
  void drain() {
    for (std::size_t i = 0; i < queued; ++i) {
      const auto& c = commands[i];
      if (c.src) std::memcpy(c.dst, c.src, c.bytes);
      else std::memset(c.dst, c.fill, c.bytes);
    }
    queued = 0;
  }
};
Driver* driver{};
bool probe_copy(void* dst, const void* src, std::size_t bytes, void* stream) noexcept {
  return driver->copy(dst, src, bytes, stream);
}
bool audit_copy(void* dst, const void* src, std::size_t bytes, void* stream) noexcept {
  if (++driver->injection_copies == driver->fail_injection_copy) return false;
  return driver->copy(dst, src, bytes, stream);
}
bool device_copy(void* dst, const void* src, std::size_t bytes, void* stream) noexcept {
  ++driver->device_copies;
  return audit_copy(dst, src, bytes, stream);
}
struct External {
  p::Probe* probe{};
  std::size_t node{}, creates{}, destroys{}, resident_calls{}, routed_calls{};
  std::array<unsigned, 65> sparse_calls{};
  int fail_node{-1};
  std::int32_t failure_code{17};
  bool fail_create{};
};
bool validate(const ResidentNodeDescriptorV1*, const char**) { return true; }
bool validate_package(const PackageKernelDescriptor*, const char**) { return true; }
void* create(const void* opaque, const ResidentNodeDescriptorV1* const*, std::size_t, const char**) {
  auto* owner = const_cast<External*>(static_cast<const External*>(opaque));
  ++owner->creates;
  return owner->fail_create ? nullptr : owner;
}
void destroy(void* opaque) { ++static_cast<External*>(opaque)->destroys; }
void* create_routed(const void* opaque, const PackageKernelDescriptor*, const char**) {
  return create(opaque, nullptr, 0, nullptr);
}
bool validate_routed(void*, const ResidentNodeDescriptorV1*, const RoutedDomainDescriptorV1*, const char**) {
  return true;
}
std::int32_t launch(void* opaque, const ResidentLaunchV1* request) {
  auto& owner = *static_cast<External*>(opaque);
  const auto node = owner.node++;
  ++owner.resident_calls;
  if (node == 49) ++owner.sparse_calls.at(request->position);
  for (std::size_t i = 0; i < request->descriptor->output_count; ++i) {
    // At N <= TopK, two different real producers may write identical bytes.
    const auto value = node == 23 || node == 37 ? request->position : node + 1;
    driver->fill(request->outputs[i], request->descriptor->outputs[i].bytes,
                 static_cast<unsigned char>(value), request->stream);
  }
  for (std::size_t i = 0; i < request->descriptor->mutable_state_count; ++i)
    driver->fill(request->mutable_state[i], request->descriptor->mutable_state[i].bytes,
                 static_cast<unsigned char>(node + 80), request->stream);
  if (node == 56 && !p::shared_callback(owner.probe, request->outputs[0], 12288, request->stream))
    return 3;
  return owner.fail_node == static_cast<int>(node) ? owner.failure_code : 0;
}
std::int32_t launch_routed(void* opaque, const RoutedExpertLaunchV1* request) {
  auto& owner = *static_cast<External*>(opaque);
  ++owner.node;
  ++owner.routed_calls;
  driver->fill(request->outputs[0], 12288, 0x38, request->stream);
  return 0;
}
const char* ids[]{"external.prefix3.v1"};
const ResidentKernelPluginV1 native{1, "external.prefix3", ids, 1, validate, create, destroy, launch};
const RoutedExpertKernelPluginV1 routed_native{
    1, "external.routed", ids, 1, validate_package, create_routed, destroy, validate_routed, launch_routed};
RuntimeTensorDescriptorV1 hidden(const char* id) {
  return {id, 12288, ScalarType::bf16, 2, {1, 6144}, {6144, 1}};
}
struct Buffer {
  RuntimeTensorDescriptorV1 view;
  Memory memory;
  explicit Buffer(RuntimeTensorDescriptorV1 v) : view(v), memory(v.bytes) {}
};
struct Node {
  std::string name, kernel;
  std::vector<RuntimeTensorDescriptorV1> inputs, outputs, states;
  std::vector<ResidentOperandDescriptorV1> operands;
  std::vector<const void*> input_ptrs, operand_ptrs;
  std::vector<void*> output_ptrs, state_ptrs;
  ResidentNodeDescriptorV1 descriptor{};
  ResidentLaunchV1 request{};
};
// Same complete 60-operation external fixture contract as prefix3_probe_test,
// not a replacement Probe and not a shortened direct-call model.
struct Fixture {
  Driver io;
  Memory probe_host{p::frame_bytes};
  std::shared_ptr<OwnedStorage> storage = std::make_shared<OwnedStorage>();
  std::shared_ptr<p::Probe> probe = std::make_shared<p::Probe>(probe_host.span(), &probe_copy);
  std::shared_ptr<External> external = std::make_shared<External>();
  std::shared_ptr<n::Injection> injection;
  std::map<std::string, std::unique_ptr<Buffer>> buffers;
  std::vector<std::unique_ptr<Node>> nodes;
  Memory workspace{33554944}, operand{256}, blocks{8 * 4096};
  ResidentKernelBinding resident;
  RoutedExpertKernelBinding routed;
  void* resident_instance{};
  void* routed_instance{};
  RoutedDomainDescriptorV1 domain{3, 0, 256, 8};
  std::array<RoutedExpertBindingV1, 8> routes{};
  RoutedExpertLaunchV1 routed_request{};

  Buffer& buffer(const std::string& name) {
    auto [it, inserted] = buffers.try_emplace(name);
    if (inserted) {
      auto view = hidden(it->first.c_str());
      if (name == "input.token_ids" || name == "input.positions" || name == "output.greedy_token")
        view = {it->first.c_str(), 8, ScalarType::int64, 1, {1}, {1}};
      else if (name.ends_with(".mla_cache"))
        view = {it->first.c_str(), 83968, ScalarType::uint8, 3, {2, 64, 656}, {41984, 656, 1}};
      else if (name.ends_with(".indexer_cache"))
        view = {it->first.c_str(), 16896, ScalarType::uint8, 3, {2, 64, 132}, {8448, 132, 1}};
      else if (name.ends_with(".selected_positions"))
        view = {it->first.c_str(), 8192, ScalarType::int32, 2, {1, 2048}, {2048, 1}};
      else if (name.ends_with(".route_ids"))
        view = {it->first.c_str(), 32, ScalarType::int32, 2, {1, 8}, {8, 1}};
      else if (name.ends_with(".route_weights"))
        view = {it->first.c_str(), 32, ScalarType::fp32, 2, {1, 8}, {8, 1}};
      else if (name == "output.logits")
        view = {it->first.c_str(), 309760, ScalarType::bf16, 2, {1, 154880}, {154880, 1}};
      it->second = std::make_unique<Buffer>(view);
    }
    return *it->second;
  }
  void add(std::string name, std::string kernel, std::vector<std::string> inputs,
           std::vector<std::string> outputs, std::vector<std::string> states,
           std::size_t operand_count, std::size_t workspace_bytes) {
    auto node = std::make_unique<Node>();
    node->name = std::move(name); node->kernel = "glm_moe_dsa." + kernel + ".v1";
    for (const auto& id : inputs) { auto& b = buffer(id); node->inputs.push_back(b.view); node->input_ptrs.push_back(b.memory.data); }
    for (const auto& id : outputs) { auto& b = buffer(id); node->outputs.push_back(b.view); node->output_ptrs.push_back(b.memory.data); }
    for (const auto& id : states) { auto& b = buffer(id); node->states.push_back(b.view); node->state_ptrs.push_back(b.memory.data); }
    for (std::size_t i = 0; i < operand_count; ++i) {
      node->operands.push_back({"external.fixture.operand", 0, 256, ScalarType::bf16, 1, {128}, {1}});
      node->operand_ptrs.push_back(operand.data);
    }
    node->descriptor = {node->name.c_str(), node->kernel.c_str(), "sm_121", workspace_bytes, 256,
        node->inputs.data(), node->inputs.size(), node->outputs.data(), node->outputs.size(),
        node->states.data(), node->states.size(), node->operands.data(), node->operands.size()};
    node->request = {&node->descriptor, node->input_ptrs.data(), node->output_ptrs.data(), node->state_ptrs.data(),
        node->operand_ptrs.data(), workspace_bytes ? workspace.data : nullptr, 1, 7, 0, io.stream};
    nodes.push_back(std::move(node));
  }
  explicit Fixture(n::Case selected) {
    driver = &io; external->probe = probe.get();
    injection = std::make_shared<n::Injection>(selected,
        n::Storage{storage->stale.data, storage->audit.span(), storage}, n::DeviceOps{&device_copy, &audit_copy});
    resident = n::inject(native, external, probe, injection);
    routed = p::observe_routed(routed_native, external, probe);
    add("model.embedding", "embedding", {"input.token_ids"}, {"activation.embedding"}, {}, 1, 0);
    for (int layer = 0; layer < 4; ++layer) {
      const auto l = "layer." + std::to_string(layer) + ".", a = "activation." + l, s = "state." + l;
      const auto prev = layer ? "activation.layer." + std::to_string(layer - 1) + ".ffn_output" : "activation.embedding";
      add(l + "input_residual_rmsnorm", layer ? "input_residual_rmsnorm" : "initialize_residual_rmsnorm",
          {prev}, {a + "attention_input"}, {"state.residual"}, 1, 0);
      add(l + "qkv_a", "fp8_qkv_a", {a + "attention_input"}, {a + "q_c", a + "kv_c", a + "k_pe"}, {}, 2, 32768);
      if (layer < 3) add(l + "full_indexer_kw", "full_indexer_kw", {a + "attention_input"}, {a + "index_k", a + "index_weights"}, {}, 1, 33554944);
      std::vector<std::string> norm_inputs{a + "q_c", a + "kv_c", a + "k_pe", "input.positions"}, norm_states{s + "mla_cache"};
      if (layer < 3) { norm_inputs.push_back(a + "index_k"); norm_states.push_back(s + "indexer_cache"); }
      add(l + "norm_rope_cache", "fused_norm_rope_cache", norm_inputs, {a + "normalized_q_c"}, norm_states, layer < 3 ? 5 : 3, 0);
      add(l + "q_b", "fp8_q_b", {a + "normalized_q_c"}, {a + "q"}, {}, 2, 2112);
      add(l + "q_latent", "q_latent_bmm", {a + "q"}, {a + "q_latent"}, {}, 1, 33554432);
      if (layer < 3) add(l + "indexer_q_b", "fp8_indexer_q_b", {a + "normalized_q_c"}, {a + "raw_index_query"}, {}, 2, 2112);
      std::vector<std::string> query_inputs{a + "q", a + "q_latent", "input.positions"}, query_outputs{a + "mla_query"};
      if (layer < 3) {
        query_inputs.insert(query_inputs.end(), {a + "raw_index_query", a + "index_weights"});
        query_outputs.insert(query_outputs.end(), {a + "index_query_fp8", a + "index_query_weight"});
      }
      add(l + "query_rope_quant", "fused_query_rope_quant", query_inputs, query_outputs, {}, 1, 0);
      if (layer < 3) add(l + "indexer_topk", "sparse_indexer_topk", {a + "index_query_fp8", a + "index_query_weight", s + "indexer_cache"}, {a + "selected_positions"}, {}, 0, 4608);
      add(l + "sparse_attention", "sparse_mla_attention", {a + "mla_query", s + "mla_cache", layer < 3 ? a + "selected_positions" : "activation.layer.2.selected_positions"}, {a + "latent_attention"}, {}, 0, 2105856);
      add(l + "value_latent", "value_latent_bmm", {a + "latent_attention"}, {a + "attention_value"}, {}, 1, 33554432);
      add(l + "attention_output", "fp8_attention_output", {a + "attention_value"}, {a + "attention_output"}, {}, 2, 16896);
      add(l + "post_attention_residual_rmsnorm", "post_attention_residual_rmsnorm", {a + "attention_output"}, {a + "ffn_input"}, {"state.residual"}, 1, 0);
      if (layer < 3) add(l + "dense_swiglu", "fp8_dense_swiglu", {a + "ffn_input"}, {a + "ffn_output"}, {}, 4, 92928);
      else {
        add(l + "router_gate", "router_gate_fp32", {a + "ffn_input"}, {a + "router_logits"}, {}, 1, 0);
        add(l + "router_topk", "router_sigmoid_noaux_topk", {a + "router_logits"}, {a + "route_ids", a + "route_weights"}, {}, 1, 0);
        add(l + "routed_expert", "fp8_routed_expert", {a + "ffn_input", a + "route_ids", a + "route_weights"}, {a + "routed_output"}, {}, 0, 12582912);
        add(l + "shared_expert", "fp8_shared_expert", {a + "ffn_input", a + "routed_output"}, {a + "ffn_output"}, {}, 4, 16896);
      }
    }
    add("model.final_rmsnorm", "final_rmsnorm", {"activation.layer.3.ffn_output", "state.residual"}, {"output.final_hidden"}, {}, 1, 0);
    add("model.lm_head", "lm_head_logits", {"output.final_hidden"}, {"output.logits"}, {}, 1, 33554432);
    add("model.greedy_argmax", "greedy_argmax", {"output.logits"}, {"output.greedy_token"}, {}, 0, 0);
    require(nodes.size() == 60, "complete external fixture required");
    std::vector<const ResidentNodeDescriptorV1*> descriptors;
    for (std::size_t i = 0; i < nodes.size(); ++i) if (i != 55) descriptors.push_back(&nodes[i]->descriptor);
    resident_instance = resident.plugin.create(resident.activation_input.get(), descriptors.data(), descriptors.size(), nullptr);
    PackageKernelDescriptor package{"external.fp8", "sm_121", "external.fixture", 4096, 1, nullptr, 0, 256, 1};
    routed_instance = routed.plugin.create(routed.activation_input.get(), &package, nullptr);
    require(resident_instance && routed_instance, "external Plugin activation failed");
    for (std::size_t i = 0; i < 8; ++i) routes[i] = {3, static_cast<std::uint32_t>(i), i, 1, blocks.data + i * 4096, 4096};
    auto& node = *nodes[55];
    routed_request = {&node.descriptor, &domain, routes.data(), routes.size(), node.input_ptrs.data(), node.output_ptrs.data(),
        nullptr, nullptr, workspace.data, 12582912, 1, 7, 0, io.stream};
  }
  ~Fixture() {
    io.drain();
    if (resident_instance) resident.plugin.destroy(resident_instance);
    if (routed_instance) routed.plugin.destroy(routed_instance);
    driver = nullptr;
  }
  void start(std::uint64_t position) {
    external->node = 0;
    for (auto& node : nodes) node->request.position = position;
    routed_request.position = position;
    require(probe->begin(position), "Probe begin failed");
  }
  std::int32_t run(std::size_t node) {
    return node == 55 ? routed.plugin.launch(routed_instance, &routed_request)
                      : resident.plugin.launch(resident_instance, &nodes[node]->request);
  }
  void through(std::size_t first, std::size_t last) {
    for (std::size_t i = first; i <= last; ++i) require(run(i) == 0, "real Probe/delegate rejected a valid step");
  }
  void history(unsigned positions = 64) {
    for (unsigned position = 0; position < positions; ++position) {
      start(position); through(0, 59); io.drain();
      require(probe->finish(), "complete preceding position did not close");
    }
  }
  bool audit_is(std::size_t part, unsigned char value) {
    return std::all_of(storage->audit.data + part * 8192, storage->audit.data + (part + 1) * 8192,
        [=](std::byte b) { return b == std::byte{value}; });
  }
};

void real_probe_rejects_wrong_predecessor_even_when_bytes_match() {
  Fixture f(n::Case::wrong_predecessor);
  f.history(); f.start(64); f.through(0, 48);
  require(f.external->sparse_calls[64] == 0, "p64 native consumer ran too early");
  require(f.run(49) == 1, "actual Probe did not reject the wrong source pointer");
  require(f.external->sparse_calls[64] == 0 && f.probe->evidence().failed,
      "negative ran native Sparse or bypassed the existing guard");
  require(f.injection->evidence().submitted_to_probe && f.injection->evidence().probe_rejected,
      "wrapper did not distinguish actual Probe rejection");
  f.io.drain();
  require(f.injection->finish_after_drain(true), "fully drained expected rejection did not close");
  require(f.audit_is(0, 63) && f.audit_is(1, 64) && f.audit_is(2, 64) && f.audit_is(3, 64),
      "audit did not copy actual deferred producer/submitted bytes");
  require(!f.io.wrong_stream && f.io.device_copies == 0, "wrong-source experiment performed unrelated device work");
}

void real_probe_rejects_a_retained_p63_device_buffer() {
  Fixture f(n::Case::stale_buffer);
  f.history();
  require(f.io.device_copies == 1, "p63 actual output was not retained exactly once");
  f.start(64); f.through(0, 48);
  require(f.run(49) == 1 && f.external->sparse_calls[64] == 0 && f.probe->evidence().failed,
      "stale submission bypassed the actual Probe guard or reached native Sparse");
  f.io.drain();
  require(f.injection->finish_after_drain(true), "drained stale-buffer experiment did not close");
  require(f.audit_is(0, 63) && f.audit_is(1, 64) && f.audit_is(2, 64) && f.audit_is(3, 63),
      "submitted audit did not preserve the actual previous-position bytes");
  const auto& e = f.injection->evidence();
  require(e.submitted == reinterpret_cast<std::uintptr_t>(f.storage->stale.data) &&
      e.submitted != e.p64_layer2 && e.probe_rejected && !f.io.wrong_stream,
      "stale device ownership/provenance was not recorded");
}

void premature_finish_is_a_sticky_failure() {
  Fixture f(n::Case::control);
  require(!f.injection->finish_after_drain(true) && f.injection->evidence().failed,
      "unfinished experiment returned failure without latching it");
  f.start(0);
  require(f.run(0) == 1 && f.external->resident_calls == 0,
      "finish-before-execution allowed later native work");
  require(!f.injection->finish_after_drain(true), "failed finish became recoverable");
}

void control_keeps_all_actual_calls_and_needs_no_launch_allocation() {
  Fixture f(n::Case::control);
  forbid_heap = true;
  f.history(); f.start(64); f.through(0, 59); f.io.drain();
  const bool probe_completed = f.probe->finish();
  const bool completed = f.injection->finish_after_drain(true);
  forbid_heap = false;
  require(probe_completed && completed, "unchanged control did not complete");
  const auto& e = f.injection->evidence();
  require(e.completed_positions == 65 && e.injections == 0 && e.audit_ready &&
      e.submitted_to_probe && !e.probe_rejected && !e.failed && e.submitted == e.p64_layer2,
      "control changed pointers or reported a rejection");
  require(f.external->resident_calls == 3835 && f.external->routed_calls == 65 &&
      std::all_of(f.external->sparse_calls.begin(), f.external->sparse_calls.end(), [](auto calls) { return calls == 1; }),
      "full 65-position control skipped or duplicated a native call");
  require(f.audit_is(0, 63) && f.audit_is(1, 64) && f.audit_is(2, 64) && f.audit_is(3, 64),
      "control audit did not describe its actual producers");
  require(!f.injection->finish_after_drain(true), "finished Injection was reused");
}

void drain_failure_cannot_qualify_an_expected_rejection() {
  Fixture f(n::Case::stale_buffer);
  f.history(); f.start(64); f.through(0, 48);
  require(f.run(49) == 1 && f.injection->evidence().probe_rejected && !f.injection->evidence().audit_ready,
      "deferred audit was prematurely marked host-readable");
  require(!f.audit_is(3, 63), "external asynchronous copy executed before stream drain");
  f.io.drain();
  require(!f.injection->finish_after_drain(false) && !f.injection->finish_after_drain(true),
      "failed drain was later promoted to expected rejection");
}

void failed_delegate_create_latches_and_does_not_destroy_uncreated_native() {
  Fixture f(n::Case::control);
  const auto created = f.external->creates, destroyed = f.external->destroys;
  f.external->fail_create = true;
  require(!f.resident.plugin.create(f.resident.activation_input.get(), nullptr, 0, nullptr),
      "failed native create returned an outer instance");
  require(f.external->creates == created + 1 && f.external->destroys == destroyed &&
      f.injection->evidence().failed, "failed native create was not sticky or destroyed an uncreated context");
  f.external->fail_create = false;
  require(!f.resident.plugin.create(f.resident.activation_input.get(), nullptr, 0, nullptr) &&
      f.external->creates == created + 1, "failed activation was retried on the same Injection");
}

void each_partial_device_copy_failure_stays_failed_until_cleanup() {
  constexpr unsigned masks[]{0, 1, 1, 3, 7};
  for (unsigned fail_at = 1; fail_at <= 5; ++fail_at) {
    Fixture f(n::Case::stale_buffer);
    f.io.fail_injection_copy = fail_at;
    std::int32_t status{};
    std::size_t failed_node{};
    for (unsigned position = 0; position < 65 && status == 0; ++position) {
      f.start(position);
      for (std::size_t node = 0; node < 60; ++node) {
        status = f.run(node);
        if (status != 0) { failed_node = node; break; }
      }
      if (status == 0) { f.io.drain(); require(f.probe->finish(), "valid pre-failure frame failed"); }
    }
    const auto& e = f.injection->evidence();
    require(status == 3 && e.failed && e.callback_failed && !e.probe_rejected &&
        e.audit_mask == masks[fail_at - 1] && f.external->sparse_calls[64] == 0 && f.io.queued > 0,
        "partial copy failure was mislabeled or lost its pending work");
    const auto copies = f.io.injection_copies, launches = f.external->resident_calls;
    require(f.run(failed_node) == 1 && f.io.injection_copies == copies && f.external->resident_calls == launches,
        "sticky copy failure submitted additional work");
    f.io.drain();
    require(!f.injection->finish_after_drain(true), "partial audit passed as expected rejection");
  }
}

void native_errors_are_not_reported_as_probe_rejections() {
  {
    Fixture f(n::Case::control);
    f.history(); f.start(64); f.through(0, 48);
    f.external->fail_node = 49; f.external->failure_code = 1;
    require(f.run(49) == 1 && f.external->sparse_calls[64] == 1 &&
        !f.injection->evidence().probe_rejected && f.injection->evidence().failed,
        "native invalid_launch was falsely attributed to the Probe guard");
    f.io.drain();
    require(!f.injection->finish_after_drain(true), "native error qualified as the intended negative");
  }
  {
    Fixture f(n::Case::stale_buffer);
    f.history(63); f.start(63); f.through(0, 36);
    f.external->fail_node = 37;
    require(f.run(37) == 17 && f.injection->evidence().audit_mask == 0 &&
        f.io.device_copies == 0 && !f.injection->evidence().probe_rejected && f.io.queued > 0,
        "failed actual producer published a stale buffer or lost the original error");
    f.io.drain();
    require(!f.injection->finish_after_drain(true), "failed producer qualified");
  }
}

void each_audit_row_records_the_actual_launch_identity() {
  Fixture f(n::Case::wrong_predecessor);
  f.history(); f.start(64); f.through(0, 48);
  require(f.run(49) == 1, "guard did not reject wrong predecessor");
  f.io.drain();
  const auto& e = f.injection->evidence();
  constexpr unsigned positions[]{63, 64, 64, 64}, orders[]{37, 23, 37, 49};
  const std::uintptr_t pointers[]{e.p63_layer2, e.p64_layer1, e.p64_layer2, e.submitted};
  for (std::size_t i = 0; i < 4; ++i) {
    const auto& row = e.captures[i];
    require(row.position == positions[i] && row.order == orders[i] && row.epoch == positions[i] + 1 &&
        row.session_id == 7 && row.stream == reinterpret_cast<std::uintptr_t>(f.io.stream) &&
        row.pointer == pointers[i] && row.bytes == 8192,
        "audit identity was inferred from the last position instead of its actual call");
  }
  require(f.injection->finish_after_drain(true), "recorded audit did not complete");
}

void late_create_failure_is_sticky_for_the_single_injection_lifetime() {
  Fixture f(n::Case::control);
  f.start(0); f.through(0, 0);
  const auto created = f.external->creates;
  require(!f.resident.plugin.create(f.resident.activation_input.get(), nullptr, 0, nullptr) &&
      f.external->creates == created && f.injection->evidence().failed,
      "late create refusal did not close the one-shot Injection");
  const auto calls = f.external->resident_calls;
  require(f.run(1) == 1 && f.external->resident_calls == calls,
      "late create failure was ignored by later launches");
}

void wrong_context_order_and_reuse_do_not_enqueue_new_work() {
  for (unsigned mode = 0; mode < 6; ++mode) {
    Fixture f(n::Case::wrong_predecessor);
    f.start(0); f.through(0, 36); f.io.drain();
    auto& request = f.nodes[37]->request;
    if (mode == 0) request.position = 1;
    if (mode == 1) request.session_id = 8;
    if (mode == 2) request.stream = reinterpret_cast<void*>(0x2000);
    if (mode == 3) request.tokens = 2;
    const auto calls = f.external->resident_calls, copies = f.io.injection_copies;
    const auto status = mode == 4 ? f.run(38) : mode == 5
        ? f.resident.plugin.launch(f.resident_instance, nullptr) : f.run(37);
    require(status == 1 && f.external->resident_calls == calls && f.io.injection_copies == copies &&
        f.io.queued == 0 && f.injection->evidence().failed && !f.injection->evidence().probe_rejected,
        "wrong context/order bypassed sticky admission");
  }
  {
    Fixture f(n::Case::control); f.start(0); f.through(0, 37); f.io.drain();
    const auto calls = f.external->resident_calls;
    require(f.run(37) == 1 && f.external->resident_calls == calls, "repeated producer was run twice");
  }
  for (bool reset : {false, true}) {
    Fixture f(n::Case::control);
    if (reset) f.history(1);
    f.start(reset ? 0 : 1);
    const auto calls = f.external->resident_calls;
    require(f.run(0) == 1 && f.external->resident_calls == calls, "Injection accepted reset or skipped history");
  }
  {
    Fixture f(n::Case::wrong_predecessor);
    f.history(); f.start(64); f.through(0, 48);
    require(f.run(49) == 1, "wrong pointer unexpectedly accepted");
    const auto copies = f.io.injection_copies;
    require(f.run(49) == 1 && f.io.injection_copies == copies && f.external->sparse_calls[64] == 0,
        "repeated negative consumer re-enqueued copies or native work");
    f.io.drain();
    require(!f.injection->finish_after_drain(true), "reused Injection qualified");
  }
}

void storage_never_aliases_live_model_ranges_or_the_current_producer() {
  for (unsigned mode = 0; mode < 4; ++mode) {
    Fixture f(n::Case::stale_buffer);
    const std::size_t node = mode == 0 ? 1 : mode == 1 ? 2 : mode == 2 ? 37 : 1;
    f.start(0); f.through(0, node - 1); f.io.drain();
    if (mode == 0) f.nodes[node]->input_ptrs[0] = f.storage->audit.data;
    if (mode == 1) f.nodes[node]->request.workspace = f.storage->audit.data; // exact valid 32768B allocation
    if (mode == 2) f.nodes[node]->output_ptrs[0] = f.storage->stale.data; // valid 8192B, forbidden alias
    if (mode == 3) f.nodes[node]->operand_ptrs[0] = f.storage->audit.data;
    const auto calls = f.external->resident_calls;
    require(f.run(node) == 1 && f.external->resident_calls == calls && f.io.queued == 0 &&
        !f.injection->evidence().probe_rejected, "audit/scratch alias reached any native or copy call");
  }
  {
    Fixture f(n::Case::wrong_predecessor);
    f.history(); f.start(64); f.through(0, 36); f.io.drain();
    f.nodes[37]->output_ptrs[0] = f.buffer("activation.layer.1.selected_positions").memory.data;
    const auto calls = f.external->resident_calls;
    require(f.run(37) == 1 && f.external->resident_calls == calls && !f.injection->evidence().probe_rejected,
        "current producer overwrote the supposedly retained wrong predecessor");
  }
}

template<class F> void invalid_argument(F&& fn) {
  bool rejected{};
  try { fn(); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "invalid owned storage/activation was accepted");
}
void owners_and_preallocated_extents_are_admitted_before_execution() {
  auto storage = std::make_shared<OwnedStorage>();
  const n::Storage good{storage->stale.data, storage->audit.span(), storage};
  const n::DeviceOps ops{&device_copy, &audit_copy};
  for (unsigned mode = 0; mode < 6; ++mode) {
    auto invalid = good;
    if (mode == 0) invalid.owner.reset();
    if (mode == 1) invalid.owner = std::shared_ptr<const void>(std::shared_ptr<const void>{}, storage.get());
    if (mode == 2) invalid.audit = invalid.audit.first(32764);
    if (mode == 3) invalid.stale_device = storage->audit.data + 8192; // both complete ranges really allocated
    if (mode == 4) invalid.stale_device = storage->stale.data + 1;
    if (mode == 5) invalid.stale_device = reinterpret_cast<void*>(std::numeric_limits<std::uintptr_t>::max() - 15);
    invalid_argument([&] { n::Injection rejected(n::Case::control, invalid, ops); });
  }
  invalid_argument([&] { n::Injection rejected(n::Case::control, good, {nullptr, &audit_copy}); });
  invalid_argument([&] { n::Injection rejected(n::Case::control, good, {&device_copy, nullptr}); });
  invalid_argument([&] { n::Injection rejected(static_cast<n::Case>(99), good, ops); });
  Memory host{p::frame_bytes}, second_host{p::frame_bytes};
  auto observer = std::make_shared<p::Probe>(host.span(), &probe_copy);
  auto other = std::make_shared<p::Probe>(second_host.span(), &probe_copy);
  auto external = std::make_shared<External>();
  auto injection = std::make_shared<n::Injection>(n::Case::control, good, ops);
  auto binding = n::inject(native, external, observer, injection);
  invalid_argument([&] { (void)n::inject(native, external, other, injection); });
  invalid_argument([&] { (void)n::inject(native,
      std::shared_ptr<const void>(std::shared_ptr<const void>{}, external.get()), observer, injection); });
  invalid_argument([&] { (void)n::inject(native, external,
      std::shared_ptr<p::Probe>(std::shared_ptr<p::Probe>{}, observer.get()), injection); });
  invalid_argument([&] { (void)n::inject(native, external, observer,
      std::shared_ptr<n::Injection>(std::shared_ptr<n::Injection>{}, injection.get())); });
  require(external->creates == 0, "failed admission entered native create");
  const char* reason{};
  forbid_heap = true;
  auto* failed = binding.plugin.create(binding.activation_input.get(), nullptr, 0, &reason);
  forbid_heap = false;
  require(!failed && reason && injection->evidence().failed && external->creates == 0,
      "outer create allocation failure reached native or was recoverable");
}

void pending_device_copies_keep_their_owners_until_the_caller_drains() {
  Fixture f(n::Case::stale_buffer);
  f.history(63); f.start(63); f.through(0, 37);
  require(f.io.queued > 0 && f.injection->evidence().stale_copied, "no actual deferred copy to test");
  std::weak_ptr<OwnedStorage> storage = f.storage;
  std::weak_ptr<n::Injection> injection = f.injection;
  std::weak_ptr<p::Probe> observer = f.probe;
  std::weak_ptr<External> external = f.external;
  auto destroy_resident = f.resident.plugin.destroy, destroy_routed = f.routed.plugin.destroy;
  f.resident = {}; f.routed = {}; f.storage.reset(); f.injection.reset(); f.probe.reset(); f.external.reset();
  require(!storage.expired() && !injection.expired() && !observer.expired() && !external.expired(),
      "dropping factory/caller handles retired owners while native instances were live");
  f.io.drain();
  require(storage.lock()->audit.data[0] == std::byte{63} && storage.lock()->stale.data[0] == std::byte{63},
      "retained storage was invalid while external commands drained");
  destroy_resident(f.resident_instance); f.resident_instance = nullptr;
  require(storage.expired() && injection.expired() && !observer.expired() && !external.expired() &&
      external.lock()->destroys == 1, "first drained instance leaked storage or retired the sibling delegate");
  destroy_routed(f.routed_instance); f.routed_instance = nullptr;
  require(observer.expired() && external.expired(), "drained native instances leaked shared owners");
}

void unrelated_consumer_contract_rejections_do_not_qualify_as_injection_detection() {
  for (unsigned mode = 0; mode < 8; ++mode) {
    Fixture f(n::Case::wrong_predecessor);
    f.history(); f.start(64); f.through(0, 48); f.io.drain();
    auto& node = *f.nodes[49];
    // Keep the actual Layer2 input pointer. Only the unrelated contract changes.
    if (mode == 0) node.request.workspace = f.workspace.data + 16; // complete allocation, wrong alignment
    if (mode == 1) node.descriptor.target_sm = "sm_120";
    if (mode == 2) node.descriptor.kernel_id = "unrelated.v1";
    if (mode == 3) node.inputs[2].shape[1] = 1024;
    if (mode == 4) node.inputs[2].element_strides[1] = 2;
    if (mode == 5) node.inputs[2].dtype = ScalarType::fp32;
    if (mode == 6) node.descriptor.workspace_bytes -= 256;
    if (mode == 7) node.inputs[2].buffer_id = "activation.layer.1.selected_positions";
    require(f.run(49) == 1 && !f.injection->evidence().probe_rejected &&
        !f.injection->evidence().submitted_to_probe && f.external->sparse_calls[64] == 0,
        "unrelated Probe contract failure was falsely attributed to the injected pointer");
    f.io.drain();
    require(!f.injection->finish_after_drain(true), "unrelated rejection completed the negative gate");
  }
}

void invalid_consumer_count_is_rejected_before_reading_borrowed_arrays() {
  Fixture f(n::Case::wrong_predecessor);
  f.history(); f.start(64); f.through(0, 48); f.io.drain();
  std::array<RuntimeTensorDescriptorV1, 3> views{};
  std::array<const void*, 3> pointers{};
  std::copy_n(f.nodes[49]->inputs.data(), 3, views.data());
  std::copy_n(f.nodes[49]->input_ptrs.data(), 3, pointers.data());
  f.nodes[49]->descriptor.inputs = views.data();
  f.nodes[49]->request.inputs = pointers.data();
  f.nodes[49]->descriptor.input_count = 4; // invalid frozen arity, not a four-element span
  require(f.run(49) == 1 && !f.injection->evidence().probe_rejected &&
      !f.injection->evidence().submitted_to_probe && f.external->sparse_calls[64] == 0,
      "invalid arity was not rejected before borrowing operand arrays");
}
}  // namespace

int main() {
  try {
    real_probe_rejects_wrong_predecessor_even_when_bytes_match();
    real_probe_rejects_a_retained_p63_device_buffer();
    premature_finish_is_a_sticky_failure();
    control_keeps_all_actual_calls_and_needs_no_launch_allocation();
    drain_failure_cannot_qualify_an_expected_rejection();
    failed_delegate_create_latches_and_does_not_destroy_uncreated_native();
    each_partial_device_copy_failure_stays_failed_until_cleanup();
    native_errors_are_not_reported_as_probe_rejections();
    each_audit_row_records_the_actual_launch_identity();
    late_create_failure_is_sticky_for_the_single_injection_lifetime();
    wrong_context_order_and_reuse_do_not_enqueue_new_work();
    storage_never_aliases_live_model_ranges_or_the_current_producer();
    owners_and_preallocated_extents_are_admitted_before_execution();
    pending_device_copies_keep_their_owners_until_the_caller_drains();
    unrelated_consumer_contract_rejections_do_not_qualify_as_injection_detection();
    invalid_consumer_count_is_rejected_before_reading_borrowed_arrays();
    std::cout << "16 prefix3 producer-negative host contract groups passed (no CUDA)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
