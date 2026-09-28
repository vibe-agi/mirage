#include "fixture.hpp"
#include "fake_driver.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <sys/wait.h>
#include <unistd.h>

std::atomic_bool forbid_heap{false};
void* operator new(std::size_t bytes) {
  if (forbid_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (auto* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* p{};
  if (::posix_memalign(&p, static_cast<std::size_t>(alignment), bytes ? bytes : 1) == 0) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) { return ::operator new(bytes, alignment); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {
void check(bool value, const char* reason) {
  if (!value) { std::fprintf(stderr, "FAIL: %s\n", reason); std::exit(1); }
}
void norm_and_token_descriptors() {
  using namespace qwen_basic_test;
  const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
  for (const auto kind : {Kind::embedding, Kind::initialize, Kind::input,
                          Kind::post_attention, Kind::final_norm, Kind::greedy}) {
    Node node(kind);
    const char* reason = "uncleared";
    check(plugin.validate(&node.value, &reason) && reason == nullptr,
          "frozen Qwen norm/token descriptor must be admitted");
    ++node.inputs[0].bytes;
    check(!plugin.validate(&node.value, &reason) && reason != nullptr,
          "incorrect input bytes must be rejected");
  }
  check(!plugin.validate(nullptr, nullptr), "null descriptor must be rejected");
}
void batch_descriptor_closure() {
  using namespace qwen_basic_test;
  const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
  for (const auto kind : {Kind::embedding, Kind::initialize, Kind::input,
                          Kind::post_attention, Kind::final_norm, Kind::router_gate, Kind::top8}) {
    Node node(kind, 1024);
    const char* reason = "uncleared";
    check(plugin.validate(&node.value, &reason) && !reason,
          "frozen C=1024 batch descriptor must be admitted");
    check(node.outputs[0].shape[0] == (kind == Kind::final_norm ? 1 : 1024),
          "final norm alone must publish a singleton hidden row");
    const auto expected_workspace = kind == Kind::embedding ? 256U :
        kind == Kind::router_gate ? 33554432U : 0U;
    check(node.value.workspace_bytes == expected_workspace, "batch workspace protocol differs");
    if (kind == Kind::final_norm) {
      node.inputs[1] = row("wrong.residual", 2048);
    } else {
      node.outputs[0].bytes /= 1024;
      node.outputs[0].shape[0] = 1;
    }
    check(!plugin.validate(&node.value, nullptr), "mixed capacity logical ports must be rejected");
    for (const std::int64_t unsupported : {0, 2, 512, 1023, 1025}) {
      Node wrong(kind, unsupported);
      check(!plugin.validate(&wrong.value, nullptr), "only legacy 1 and frozen 1024 capacity are admitted");
    }
  }
  for (const auto kind : {Kind::lm_head, Kind::greedy}) {
    Node node(kind, 1024);
    check(plugin.validate(&node.value, nullptr) && node.inputs[0].shape[0] == 1 &&
              node.outputs[0].shape[0] == 1, "head/greedy storage must stay singleton");
    node.inputs[0].shape[0] = 1024; node.inputs[0].bytes *= 1024;
    check(!plugin.validate(&node.value, nullptr), "head/greedy must not acquire batch storage");
  }
}
void batch_native_submission_and_instance_closure() {
  using namespace qwen_basic_test;
  using namespace qwen_basic_fake;
  const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
  for (const auto kind : {Kind::embedding, Kind::initialize, Kind::input,
                          Kind::post_attention, Kind::final_norm, Kind::router_gate, Kind::top8}) {
    reset();
    Node node(kind, 1024);
    const ResidentNodeDescriptorV1* nodes[]{&node.value};
    mirage::backends::qwen3_moe_resident::BasicActivationInput activation{state.current, std::make_shared<int>(1)};
    auto* instance = plugin.create(&activation, nodes, 1, nullptr);
    check(instance, "batch native instance must prepare successfully");
    if (kind == Kind::embedding)
      check(state.count(Api::function_load) == 3, "batch embedding must preload M1, validation and gather");
    if (kind == Kind::router_gate) {
      check(state.count(Api::gemm) == 1024 && state.count(Api::synchronize) == 1 &&
                !state.memory_live && !state.stream_live && !state.pending,
            "batch gate must warm and retire every admitted native BLAS shape");
      for (std::size_t tokens = 1; tokens <= 1024; ++tokens)
        check(state.warmed_gate_tokens[tokens], "an admitted gate T was not warmed before publication");
    }
    for (const std::size_t tokens : {1U, 2U, 17U, 1023U, 1024U}) {
      Request request(node); request.value.tokens = tokens;
      state.calls = {};
      forbid_heap.store(true);
      const auto status = plugin.launch(instance, &request.value);
      forbid_heap.store(false);
      check(status == 0 && !state.count(Api::allocate) && !state.count(Api::release) &&
                !state.count(Api::module_load) && !state.count(Api::function_load) &&
                !state.count(Api::handle_create) && !state.count(Api::synchronize),
            "batch launch failed or lazily prepared native resources");
      if (kind == Kind::router_gate) {
        check(state.count(Api::gemm) == 1 && state.gemm_width == 128 &&
                  state.gemm_tokens == static_cast<int>(tokens) && !state.bound_stream && !state.bound_workspace,
              "batch gate must submit one BF16 GEMM using active T, not C or a host row loop");
      } else if (kind == Kind::final_norm) {
        const auto offset = (tokens - 1) * 2048 * 2;
        check(state.blocks == 1 && state.mode == 2 &&
                  state.arguments[0] == reinterpret_cast<std::uintptr_t>(request.inputs[0]) + offset &&
                  state.arguments[1] == reinterpret_cast<std::uintptr_t>(request.inputs[1]) + offset &&
                  state.arguments[3] == reinterpret_cast<std::uintptr_t>(request.outputs[0]),
              "final norm must read T-1 rather than row zero/capacity tail and write singleton output");
      } else if (kind == Kind::embedding) {
        check(state.blocks == tokens && state.count(Api::launch) == (tokens == 1 ? 1U : 2U),
              "embedding must preserve M1 path or validate then gather active T rows");
        if (tokens > 1)
          check(state.validation_tokens == tokens &&
                    state.validation_input == reinterpret_cast<std::uintptr_t>(request.inputs[0]) &&
                    state.validation_workspace == reinterpret_cast<std::uintptr_t>(request.value.workspace) &&
                    state.arguments[3] == state.validation_workspace,
                "embedding validation and gather must share only caller workspace on the same stream");
      } else {
        check(state.count(Api::launch) == 1 && state.blocks == tokens,
              "norm/Top8 must submit exactly the active prefix rows");
      }
      check(cuStreamSynchronize(request.value.stream) == 0, "batch borrowed stream drain failed");
    }
    const auto submitted = state.count(Api::launch) + state.count(Api::gemm);
    for (const std::size_t tokens : {0U, 1025U}) {
      Request request(node); request.value.tokens = tokens;
      check(plugin.launch(instance, &request.value) == static_cast<int>(KernelStatusV1::invalid_launch),
            "zero/over-capacity batch tokens must fail before enqueue");
    }
    check(state.count(Api::launch) + state.count(Api::gemm) == submitted, "invalid T enqueued GPU work");
    Node legacy(kind); Request unselected(legacy);
    check(plugin.launch(instance, &unselected.value) == static_cast<int>(KernelStatusV1::incompatible_descriptor),
          "unselected C=1 descriptor bypassed per-instance capacity closure");
    plugin.destroy(instance);

    reset();
    const ResidentNodeDescriptorV1* legacy_nodes[]{&legacy.value};
    instance = plugin.create(&activation, legacy_nodes, 1, nullptr);
    check(instance, "legacy instance recreation failed");
    Request unprepared(node);
    check(plugin.launch(instance, &unprepared.value) == static_cast<int>(KernelStatusV1::incompatible_descriptor),
          "batch descriptor bypassed M1 activation-time preparation");
    plugin.destroy(instance);
  }

  reset();
  Node batch(Kind::initialize, 1024), head(Kind::lm_head), greedy(Kind::greedy);
  const ResidentNodeDescriptorV1* nodes[]{&batch.value, &head.value, &greedy.value};
  mirage::backends::qwen3_moe_resident::BasicActivationInput activation{state.current, std::make_shared<int>(1)};
  auto* instance = plugin.create(&activation, nodes, 3, nullptr);
  check(instance && state.count(Api::gemm) == 1, "mixed activation must keep head warmup singleton");
  for (const auto* node : {&head, &greedy}) {
    Request request(*node); request.value.tokens = 1024;
    forbid_heap.store(true);
    const auto status = plugin.launch(instance, &request.value);
    forbid_heap.store(false);
    check(status == 0 && (node == &head ? state.gemm_tokens == 1 : state.blocks == 1),
          "singleton readout must accept forward T from this instance but compute only one row");
    check(cuStreamSynchronize(request.value.stream) == 0, "readout completion failed");
  }
  plugin.destroy(instance);
}
void batch_partial_preparation_and_submission() {
  using namespace qwen_basic_test;
  using namespace qwen_basic_fake;
  const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
  reset();
  Node gate(Kind::router_gate, 1024);
  const ResidentNodeDescriptorV1* gate_nodes[]{&gate.value};
  mirage::backends::qwen3_moe_resident::BasicActivationInput activation{state.current, std::make_shared<int>(1)};
  state.fail = Api::gemm; state.fail_at = 17;
  check(!plugin.create(&activation, gate_nodes, 1, nullptr) && state.count(Api::gemm) == 17 &&
            state.count(Api::synchronize) == 1 && !state.memory_live && !state.stream_live &&
            !state.handle_live && !state.pending,
        "failure after earlier batch BLAS warmups must drain before all temporary/handle retirement");
  for (unsigned failed_launch : {1U, 2U}) {
    reset();
    Node embedding(Kind::embedding, 1024);
    const ResidentNodeDescriptorV1* nodes[]{&embedding.value};
    auto* instance = plugin.create(&activation, nodes, 1, nullptr);
    check(instance, "batch embedding failure fixture could not prepare");
    Request request(embedding); request.value.tokens = 17;
    state.fail = Api::launch; state.fail_at = failed_launch;
    check(plugin.launch(instance, &request.value) == static_cast<int>(KernelStatusV1::launch_failure) &&
              state.count(Api::launch) == failed_launch && state.pending == (failed_launch == 2),
          "batch embedding must propagate either API error without hiding prior asynchronous work");
    state.fail = Api::none;
    check(cuStreamSynchronize(request.value.stream) == 0, "caller must drain partially submitted batch embedding");
    plugin.destroy(instance);
    check(!state.module_live && !state.pending, "batch embedding module retired before caller completion");
  }
}
void prepared_context_lifetime() {
  using namespace qwen_basic_test;
  using namespace qwen_basic_fake;
  reset();
  const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
  check(plugin.create && plugin.destroy && plugin.launch, "native lifecycle callbacks must exist");
  Node node(Kind::initialize);
  const ResidentNodeDescriptorV1* selected[]{&node.value};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, owner};
  const char* reason = "uncleared";
  void* instance = plugin.create(&input, selected, 1, &reason);
  check(instance && !reason && state.module_live && state.count(Api::function_load) == 1,
        "create must preload selected AOT functions");
  input.context_owner.reset(); owner.reset();
  check(!weak.expired(), "Plugin must retain owned context");
  Request request(node);
  check(plugin.launch(instance, &request.value) == 0 && state.pending,
        "native norm must enqueue real borrowed bindings");
  check(state.arguments[0] == reinterpret_cast<std::uintptr_t>(request.inputs[0]) &&
            state.arguments[1] == reinterpret_cast<std::uintptr_t>(request.state[0]) &&
            state.arguments[2] == reinterpret_cast<std::uintptr_t>(request.weights[0]) &&
            state.arguments[3] == reinterpret_cast<std::uintptr_t>(request.outputs[0]) && state.mode == 0,
        "initialize norm native argument mapping differs");
  check(cuStreamSynchronize(request.value.stream) == 0, "caller completion failed");
  state.current = address(0x2000);
  plugin.destroy(instance);
  check(weak.expired() && !state.module_live && state.current == address(0x2000),
        "destroy must retire module before context owner and restore current context");
}
void blas_shapes_prepare_and_launch() {
  using namespace qwen_basic_test;
  using namespace qwen_basic_fake;
  const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
  for (const auto kind : {Kind::router_gate, Kind::lm_head}) {
    reset();
    Node node(kind);
    const ResidentNodeDescriptorV1* nodes[]{&node.value};
    mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, std::make_shared<int>(1)};
    const char* reason{};
    auto* instance = plugin.create(&input, nodes, 1, &reason);
    check(instance && !reason, "BF16 router/head must activate and warm the exact shape");
    check(state.count(Api::gemm) == 1 && state.count(Api::synchronize) == 1 &&
              state.count(Api::release) == 1 && !state.memory_live && !state.stream_live && !state.pending,
          "BLAS warmup must drain and retire its full temporary operands");
    Request request(node);
    state.calls = {};
    check(plugin.launch(instance, &request.value) == 0, "BF16 native linear launch failed");
    check(state.count(Api::gemm) == 1 && !state.count(Api::allocate) && !state.count(Api::release) &&
              !state.count(Api::synchronize) && !state.count(Api::handle_create) &&
              state.gemm_width == (kind == Kind::router_gate ? 128 : 151936) &&
              state.gemm_input == request.inputs[0] && state.gemm_weight == request.weights[0] &&
              state.gemm_output == request.outputs[0] && state.gemm_workspace == request.value.workspace &&
              !state.bound_stream && !state.bound_workspace,
          "linear must enqueue original BF16 operands and clear borrowed handle bindings without allocation");
    check(cuStreamSynchronize(request.value.stream) == 0, "linear caller drain failed");
    plugin.destroy(instance);
    check(!state.handle_live, "BLAS handle did not retire");
  }
}
void top8_ports_and_native_submission() {
  using namespace qwen_basic_test;
  using namespace qwen_basic_fake;
  reset();
  const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
  Node node(Kind::top8);
  const ResidentNodeDescriptorV1* nodes[]{&node.value};
  mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, std::make_shared<int>(1)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  check(instance, "softmax Top8 must preload its native specialization");
  Request request(node);
  check(plugin.launch(instance, &request.value) == 0 && state.threads == 32 &&
            state.arguments[0] == reinterpret_cast<std::uintptr_t>(request.inputs[0]) &&
            state.arguments[1] == reinterpret_cast<std::uintptr_t>(request.outputs[0]) &&
            state.arguments[2] == reinterpret_cast<std::uintptr_t>(request.outputs[1]),
        "Top8 must preserve ordered I32 IDs and F32 weights as separate outputs");
  check(cuStreamSynchronize(request.value.stream) == 0, "Top8 caller drain failed");
  plugin.destroy(instance);
}
void all_descriptor_and_range_guards() {
  using namespace qwen_basic_test;
  using namespace qwen_basic_fake;
  const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
  check(plugin.abi_version == 1 && plugin.kernel_count == ids.size(), "all nine frozen v1 IDs must be exported");
  for (std::size_t index = 0; index < ids.size(); ++index) {
    check(std::strcmp(plugin.kernel_ids[index], ids[index]) == 0, "public kernel ID differs");
    const auto kind = static_cast<Kind>(index);
    const auto metadata_rejected = [&](auto change) {
      reset();
      Node node(kind); change(node);
      const char* reason{};
      check(!plugin.validate(&node.value, &reason) && reason, "invalid logical descriptor accepted");
      const ResidentNodeDescriptorV1* nodes[]{&node.value};
      mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, std::make_shared<int>(1)};
      check(!plugin.create(&input, nodes, 1, nullptr) && !state.count(Api::init),
            "invalid descriptor reached native initialization");
    };
    metadata_rejected([](auto& n) { n.value.kernel_id = "glm_moe_dsa.final_rmsnorm.v1"; });
    metadata_rejected([](auto& n) { n.value.operation_id = ""; });
    metadata_rejected([](auto& n) { n.value.target_sm = "sm_120"; });
    metadata_rejected([](auto& n) { n.value.workspace_alignment = 1; });
    metadata_rejected([](auto& n) { ++n.value.workspace_bytes; });
    metadata_rejected([](auto& n) { n.value.inputs = nullptr; });
    metadata_rejected([](auto& n) { ++n.value.input_count; });
    metadata_rejected([](auto& n) { n.value.outputs = nullptr; });
    metadata_rejected([](auto& n) { ++n.value.output_count; });
    metadata_rejected([](auto& n) { ++n.value.mutable_state_count; });
    metadata_rejected([](auto& n) { ++n.value.resident_operand_count; });
    metadata_rejected([](auto& n) { n.inputs[0].dtype = ScalarType::fp16; });
    metadata_rejected([](auto& n) { n.inputs[0].shape[0] = 2; });
    metadata_rejected([](auto& n) { n.inputs[0].element_strides[3] = 1; });
    metadata_rejected([](auto& n) { --n.outputs[0].bytes; });
    metadata_rejected([](auto& n) { n.outputs[0].buffer_id = nullptr; });
    Node geometry(kind);
    if (geometry.value.resident_operand_count) {
      metadata_rejected([](auto& n) { n.weight.offset = 1; });
      metadata_rejected([](auto& n) { n.weight.offset = std::numeric_limits<std::size_t>::max() - 15; });
      metadata_rejected([](auto& n) { n.weight.dtype = ScalarType::fp32; });
      metadata_rejected([](auto& n) { ++n.weight.element_strides[0]; });
      metadata_rejected([](auto& n) { n.value.resident_operands = nullptr; });
    }
    reset();
    Node node(kind);
    const ResidentNodeDescriptorV1* nodes[]{&node.value};
    mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, std::make_shared<int>(1)};
    auto* instance = plugin.create(&input, nodes, 1, nullptr);
    check(instance, "range fixture activation failed");
    const auto launch_rejected = [&](auto change) {
      Request request(node); change(request);
      const auto launched = state.count(Api::launch) + state.count(Api::gemm);
      check(plugin.launch(instance, &request.value) == static_cast<int>(KernelStatusV1::invalid_launch) &&
                state.count(Api::launch) + state.count(Api::gemm) == launched,
            "bad launch range/shape submitted native work");
    };
    launch_rejected([](auto& q) { q.value.tokens = 2; });
    launch_rejected([](auto& q) { q.value.stream = nullptr; });
    launch_rejected([](auto& q) { q.value.stream = address(1); });
    launch_rejected([](auto& q) { q.value.stream = address(2); });
    launch_rejected([](auto& q) { q.value.inputs = nullptr; });
    launch_rejected([](auto& q) { q.value.outputs = nullptr; });
    launch_rejected([](auto& q) { q.inputs[0] = nullptr; });
    launch_rejected([](auto& q) { q.outputs[0] = nullptr; });
    launch_rejected([](auto& q) { q.inputs[0] = address(0x100001); });
    launch_rejected([](auto& q) { q.inputs[0] = address(std::numeric_limits<std::uintptr_t>::max() - 7); });
    launch_rejected([](auto& q) { q.outputs[0] = const_cast<void*>(q.inputs[0]); });
    if (node.value.resident_operand_count) {
      launch_rejected([](auto& q) { q.value.resident_operands = nullptr; });
      launch_rejected([](auto& q) { q.weights[0] = nullptr; });
      launch_rejected([](auto& q) { q.outputs[0] = const_cast<void*>(q.weights[0]); });
    }
    if (node.value.mutable_state_count) {
      launch_rejected([](auto& q) { q.value.mutable_state = nullptr; });
      launch_rejected([](auto& q) { q.state[0] = const_cast<void*>(q.inputs[0]); });
    }
    if (node.value.workspace_bytes) {
      launch_rejected([](auto& q) { q.value.workspace = nullptr; });
      launch_rejected([](auto& q) { q.value.workspace = q.outputs[0]; });
      launch_rejected([](auto& q) { q.value.workspace = address(0x200000001ULL); });
    }
    if (kind == Kind::top8) launch_rejected([](auto& q) { q.outputs[1] = q.outputs[0]; });
    Request request(node);
    state.calls = {};
    forbid_heap.store(true);
    const auto status = plugin.launch(instance, &request.value);
    forbid_heap.store(false);
    check(status == 0 && !state.count(Api::allocate) && !state.count(Api::release) &&
              !state.count(Api::module_load) && !state.count(Api::function_load) &&
              !state.count(Api::handle_create) && !state.count(Api::synchronize),
          "successful launch allocated, loaded, synchronized, or changed its status");
    if (kind == Kind::initialize || kind == Kind::input || kind == Kind::post_attention || kind == Kind::final_norm) {
      const auto expected_mode = kind == Kind::initialize ? 0U : kind == Kind::final_norm ? 2U : 1U;
      const auto residual = kind == Kind::final_norm ? request.inputs[1] : request.state[0];
      check(state.mode == expected_mode && state.arguments[1] == reinterpret_cast<std::uintptr_t>(residual),
            "norm variant changed residual mutability/initialize semantics");
    }
    check(cuStreamSynchronize(request.value.stream) == 0, "borrowed launch drain failed");
    state.current = address(0x2000);
    const auto launched = state.count(Api::launch) + state.count(Api::gemm);
    check(plugin.launch(instance, &request.value) == static_cast<int>(KernelStatusV1::launch_failure) &&
              state.count(Api::launch) + state.count(Api::gemm) == launched,
          "foreign-context launch must fail before native submission");
    plugin.destroy(instance);
  }
}
void partial_activation_and_native_errors() {
  using namespace qwen_basic_test;
  using namespace qwen_basic_fake;
  const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
  for (const auto api : {Api::init, Api::current, Api::device, Api::attribute,
                         Api::module_load, Api::function, Api::function_load}) {
    reset();
    Node node(Kind::initialize);
    const ResidentNodeDescriptorV1* nodes[]{&node.value};
    mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, std::make_shared<int>(1)};
    state.fail = api;
    const char* reason{};
    check(!plugin.create(&input, nodes, 1, &reason) && reason && !state.module_live && !state.pending,
          "partial AOT activation leaked or returned success");
  }
  for (const auto api : {Api::handle_create, Api::math_mode, Api::pointer_mode, Api::stream_create,
                         Api::allocate, Api::zero, Api::bind_stream, Api::bind_workspace, Api::gemm}) {
    reset();
    Node node(Kind::router_gate);
    const ResidentNodeDescriptorV1* nodes[]{&node.value};
    mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, std::make_shared<int>(1)};
    state.fail = api;
    const char* reason{};
    check(!plugin.create(&input, nodes, 1, &reason) && reason && !state.handle_live &&
              !state.pending && !state.memory_live && !state.stream_live,
          "partial BLAS activation did not drain and retire actual owners");
  }
  for (const auto kind : {Kind::initialize, Kind::router_gate}) {
    reset();
    Node node(kind);
    const ResidentNodeDescriptorV1* nodes[]{&node.value};
    mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, std::make_shared<int>(1)};
    auto* instance = plugin.create(&input, nodes, 1, nullptr);
    check(instance, "native-failure fixture could not activate");
    state.calls = {}; state.fail = kind == Kind::initialize ? Api::launch : Api::gemm;
    Request request(node);
    check(plugin.launch(instance, &request.value) == static_cast<int>(KernelStatusV1::launch_failure),
          "native enqueue failure was not contained at v1 callback");
    state.fail = Api::none;
    check(cuStreamSynchronize(request.value.stream) == 0, "failed enqueue caller drain failed");
    plugin.destroy(instance);
  }
  reset();
  Node node(Kind::initialize);
  const ResidentNodeDescriptorV1* nodes[]{&node.value};
  mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, {}};
  check(!plugin.create(&input, nodes, 1, nullptr), "unowned CUDA context was accepted");
  input.context_owner = std::make_shared<int>(1);
  state.major = 11;
  check(!plugin.create(&input, nodes, 1, nullptr) && !state.module_live,
        "unsupported native device must not load a module");
  state.major = 12;
  const char* allocation_reason{};
  forbid_heap.store(true);
  auto* missing_memory = plugin.create(&input, nodes, 1, &allocation_reason);
  forbid_heap.store(false);
  check(!missing_memory && allocation_reason && !state.module_live,
        "activation C++ allocation failure escaped its callback or leaked native state");
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  check(instance, "selected-operation fixture failed");
  Node other(Kind::post_attention); Request request(other);
  check(plugin.launch(instance, &request.value) == static_cast<int>(KernelStatusV1::incompatible_descriptor),
        "unselected operation bypassed activation-time preload");
  plugin.destroy(instance);
}
void uncertain_cleanup_is_terminal() {
  using namespace qwen_basic_test;
  using namespace qwen_basic_fake;
  for (const auto api : {Api::synchronize, Api::release, Api::stream_destroy,
                         Api::handle_destroy, Api::module_unload, Api::push, Api::pop}) {
    const auto pid = ::fork();
    check(pid >= 0, "fatal-cleanup test fork failed");
    if (pid == 0) {
      std::set_terminate([] { std::_Exit(77); });
      reset();
      const auto kind = api == Api::module_unload || api == Api::push || api == Api::pop ? Kind::initialize : Kind::router_gate;
      Node node(kind);
      const ResidentNodeDescriptorV1* nodes[]{&node.value};
      const auto& plugin = mirage::backends::qwen3_moe_resident::basic_plugin();
      mirage::backends::qwen3_moe_resident::BasicActivationInput input{state.current, std::make_shared<int>(1)};
      if (api == Api::synchronize || api == Api::release || api == Api::stream_destroy) state.fail = api;
      auto* instance = plugin.create(&input, nodes, 1, nullptr);
      if (instance) {
        state.calls = {}; state.fail = api;
        if (api == Api::push || api == Api::pop) state.current = address(0x2000);
        plugin.destroy(instance);
      }
      std::_Exit(78);
    }
    int status{};
    check(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 77,
          "uncertain native cleanup returned instead of terminating");
  }
}
} // namespace
int main() {
  norm_and_token_descriptors();
  batch_descriptor_closure();
  batch_native_submission_and_instance_closure();
  batch_partial_preparation_and_submission();
  prepared_context_lifetime();
  blas_shapes_prepare_and_launch();
  top8_ports_and_native_submission();
  all_descriptor_and_range_guards();
  partial_activation_and_native_errors();
  uncertain_cleanup_is_terminal();
  std::puts("qwen3 basic host contract: PASS (no CUDA numerical qualification)");
}
