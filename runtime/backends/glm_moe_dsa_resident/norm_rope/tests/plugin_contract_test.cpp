#include "mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp"

#include <cuda.h>

#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

std::atomic_bool forbid_norm_rope_heap{false};

void* operator new(std::size_t bytes) {
  if (forbid_norm_rope_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* value = std::malloc(bytes == 0 ? 1 : bytes)) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_norm_rope_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* value = nullptr;
  if (::posix_memalign(&value, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0)
    return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
  return ::operator new(bytes, alignment);
}
void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes, tag);
}
void* operator new(std::size_t bytes, std::align_val_t alignment, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes, alignment); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, std::align_val_t alignment, const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes, alignment, tag);
}
void operator delete(void* value) noexcept { std::free(value); }
void operator delete[](void* value) noexcept { std::free(value); }
void operator delete(void* value, std::size_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t) noexcept { std::free(value); }
void operator delete(void* value, std::align_val_t) noexcept { std::free(value); }
void operator delete[](void* value, std::align_val_t) noexcept { std::free(value); }
void operator delete(void* value, std::size_t, std::align_val_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t, std::align_val_t) noexcept { std::free(value); }
void operator delete(void* value, const std::nothrow_t&) noexcept { std::free(value); }
void operator delete[](void* value, const std::nothrow_t&) noexcept { std::free(value); }
void operator delete(void* value, std::align_val_t, const std::nothrow_t&) noexcept { std::free(value); }
void operator delete[](void* value, std::align_val_t, const std::nothrow_t&) noexcept { std::free(value); }

namespace {
using namespace mirage;
using mirage::backends::glm_moe_dsa_resident::NormRopeActivationInput;
using mirage::backends::glm_moe_dsa_resident::norm_rope_plugin;

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }

// Only the external CUDA Driver is replaced; every Plugin callback is real.
// Fixed storage also lets the launch tests prohibit heap allocation.
struct Driver final {
  CUcontext context{address(0xc000)}, previous{};
  int major{12}, minor{1}, sms{48};
  int preparation_calls{}, fail_preparation{};
  int loads{}, functions{}, preloads{}, unloads{}, pushes{}, pops{};
  bool fail_push{}, fail_pop{}, wrong_popped{}, fail_unload{}, fail_launch{};
  std::array<CUcontext, 8> module_contexts{};
  std::array<unsigned char, 8> module_images{};
  int launch_calls{};
  CUfunction function{};
  unsigned grid{}, grid_y{}, block{}, smem{};
  unsigned launched_image{};
  std::size_t argument_count{};
  CUstream stream{};
  std::array<std::uint64_t, 37> arguments{};
  CUresult prepare() {
    return ++preparation_calls == fail_preparation ? 1 : CUDA_SUCCESS;
  }
};
thread_local Driver driver;

struct Node final {
  RuntimeTensorDescriptorV1 inputs[5]{
      {"q", 4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}},
      {"kv", 1024, ScalarType::bf16, 2, {1, 512}, {512, 1}},
      {"kpe", 128, ScalarType::bf16, 2, {1, 64}, {64, 1}},
      {"positions", 8, ScalarType::int64, 1, {1}, {1}},
      {"index_k", 256, ScalarType::bf16, 2, {1, 128}, {128, 1}}};
  RuntimeTensorDescriptorV1 output{
      "normalized_q", 4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}};
  RuntimeTensorDescriptorV1 states[2]{
      {"mla_cache", 83968, ScalarType::uint8, 3, {2, 64, 656}, {41984, 656, 1}},
      {"index_cache", 16896, ScalarType::uint8, 3, {2, 64, 132}, {8448, 132, 1}}};
  ResidentOperandDescriptorV1 operands[5]{
      {"rope", 0, 16384, ScalarType::bf16, 2, {128, 64}, {64, 1}},
      {"q_gamma", 16384, 4096, ScalarType::bf16, 1, {2048}, {1}},
      {"kv_gamma", 20480, 1024, ScalarType::bf16, 1, {512}, {1}},
      {"k_weight", 21504, 512, ScalarType::fp32, 1, {128}, {1}},
      {"k_bias", 22016, 512, ScalarType::fp32, 1, {128}, {1}}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque_operation", "glm_moe_dsa.fused_norm_rope_cache.v1", "sm_121", 0, 256,
      inputs, 5, &output, 1, states, 2, operands, 5};
};

struct SharedNode final {
  RuntimeTensorDescriptorV1 inputs[4]{
      {"q", 4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}},
      {"kv", 1024, ScalarType::bf16, 2, {1, 512}, {512, 1}},
      {"kpe", 128, ScalarType::bf16, 2, {1, 64}, {64, 1}},
      {"positions", 8, ScalarType::int64, 1, {1}, {1}}};
  RuntimeTensorDescriptorV1 output{
      "normalized_q", 4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}};
  RuntimeTensorDescriptorV1 state{
      "mla_cache", 83968, ScalarType::uint8, 3, {2, 64, 656}, {41984, 656, 1}};
  ResidentOperandDescriptorV1 operands[3]{
      {"rope", 0, 16384, ScalarType::bf16, 2, {128, 64}, {64, 1}},
      {"q_gamma", 16384, 4096, ScalarType::bf16, 1, {2048}, {1}},
      {"kv_gamma", 20480, 1024, ScalarType::bf16, 1, {512}, {1}}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque_shared_operation", "glm_moe_dsa.fused_norm_rope_cache.v1", "sm_121", 0, 256,
      inputs, 4, &output, 1, &state, 1, operands, 3};
};

void capacity_two(Node& node) {
  constexpr std::size_t row_bytes[]{4096, 1024, 128, 8, 256};
  for (std::size_t index = 0; index < 5; ++index) {
    node.inputs[index].bytes = 2 * row_bytes[index];
    node.inputs[index].shape[0] = 2;
  }
  node.output.bytes = 8192;
  node.output.shape[0] = 2;
  node.states[0].bytes = 1385472;
  node.states[0].shape[0] = 33;
  node.states[1].bytes = 278784;
  node.states[1].shape[0] = 33;
  node.operands[0].bytes = 270336;
  node.operands[0].shape[0] = 2112;
}

void capacity_two(SharedNode& node) {
  constexpr std::size_t row_bytes[]{4096, 1024, 128, 8};
  for (std::size_t index = 0; index < 4; ++index) {
    node.inputs[index].bytes = 2 * row_bytes[index];
    node.inputs[index].shape[0] = 2;
  }
  node.output.bytes = 8192;
  node.output.shape[0] = 2;
  node.state.bytes = 1385472;
  node.state.shape[0] = 33;
  node.operands[0].bytes = 270336;
  node.operands[0].shape[0] = 2112;
}

struct Request final {
  const void* inputs[5]{address(0x100000), address(0x200000), address(0x300000),
                        address(0x400000), address(0x500000)};
  void* outputs[1]{address(0x600000)};
  void* states[2]{address(0x700000), address(0x800000)};
  const void* operands[5]{address(0x10000000), address(0x11000000), address(0x12000000),
                          address(0x13000000), address(0x14000000)};
  ResidentLaunchV1 request;
  explicit Request(const Node& node)
      : request{&node.descriptor, inputs, outputs, states, operands,
                nullptr, 1, 7, 0, address(0x50000000)} {}
};

struct SharedRequest final {
  const void* inputs[4]{address(0x100000), address(0x200000), address(0x300000),
                        address(0x400000)};
  void* outputs[1]{address(0x600000)};
  void* states[1]{address(0x700000)};
  const void* operands[3]{address(0x10000000), address(0x11000000), address(0x12000000)};
  ResidentLaunchV1 request;
  explicit SharedRequest(const SharedNode& node)
      : request{&node.descriptor, inputs, outputs, states, operands,
                nullptr, 1, 7, 0, address(0x50000000)} {}
};

void descriptor_admission() {
  const auto& plugin = norm_rope_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.fused_norm_rope_cache.v1") == 0,
          "Norm/RoPE must expose the existing v1 kernel ID");
  Node node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor, &reason) && reason == nullptr,
          "the exact full-indexer Plan descriptor must be admitted");
  node.descriptor.input_count = 4;
  require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
          "a full/shared hybrid must not be admitted");
  SharedNode shared;
  require(plugin.validate(&shared.descriptor, &reason) && reason == nullptr,
          "the exact shared-indexer Plan descriptor must be admitted by the same v1 Plugin");
  Node full_c2;
  capacity_two(full_c2);
  require(plugin.validate(&full_c2.descriptor, &reason) && reason == nullptr,
          "the exact full-indexer C2/2112 Plan descriptor must be admitted");
  SharedNode shared_c2;
  capacity_two(shared_c2);
  require(plugin.validate(&shared_c2.descriptor, &reason) && reason == nullptr,
          "the exact shared-indexer C2/2112 Plan descriptor must be admitted");

  {
    Node mixed;
    capacity_two(mixed);
    mixed.inputs[0].bytes = 4096;
    mixed.inputs[0].shape[0] = 1;
    require(!plugin.validate(&mixed.descriptor, &reason) && reason != nullptr,
            "mixed C1/C2 token-major bindings must be rejected");
  }
  {
    Node mixed;
    capacity_two(mixed);
    mixed.states[0].bytes = 83968;
    mixed.states[0].shape[0] = 2;
    require(!plugin.validate(&mixed.descriptor, &reason) && reason != nullptr,
            "a C2 Plan with the C1 MLA cache must be rejected");
  }
  {
    Node mixed;
    capacity_two(mixed);
    mixed.operands[0].bytes = 16384;
    mixed.operands[0].shape[0] = 128;
    require(!plugin.validate(&mixed.descriptor, &reason) && reason != nullptr,
            "a C2 Plan with the C1 RoPE table must be rejected");
  }
}

void owned_preloaded_activation() {
  driver = {};
  const auto& plugin = norm_rope_plugin();
  require(plugin.create != nullptr && plugin.destroy != nullptr,
          "Norm/RoPE must implement owned activation callbacks");
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<const void> weak = owner;
  NormRopeActivationInput input{driver.context, owner};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&input, nodes, 2, &reason);
  require(instance != nullptr && reason == nullptr && driver.loads == 1 &&
              driver.functions == 1 && driver.preloads == 1 && driver.launch_calls == 0,
          "one activation must preload one native function, not one per selected node");
  input.context_owner.reset();
  owner.reset();
  require(!weak.expired(), "the activation must retain the CUDA context owner");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(weak.expired() && driver.unloads == 1 && driver.pushes == 1 &&
              driver.pops == 1 && driver.context == address(0xd000),
          "destroy must unload in its owned context and restore the caller context");
  plugin.destroy(nullptr);
}

void selected_variants_preload_once() {
  const auto& plugin = norm_rope_plugin();
  Node full;
  SharedNode shared;
  auto owner = std::make_shared<int>(7);
  NormRopeActivationInput input{address(0xc000), owner};
  const ResidentNodeDescriptorV1* shared_only[]{&shared.descriptor, &shared.descriptor};
  const ResidentNodeDescriptorV1* full_first[]{&full.descriptor, &shared.descriptor,
                                             &full.descriptor, &shared.descriptor};
  const ResidentNodeDescriptorV1* shared_first[]{&shared.descriptor, &full.descriptor,
                                               &shared.descriptor, &full.descriptor};
  driver = {};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&input, shared_only, 2, &reason);
  require(instance != nullptr && reason == nullptr && driver.loads == 1 &&
              driver.functions == 1 && driver.preloads == 1 && driver.module_images[0] == 2,
          "shared-only selection must preload the actual shared cubin once");
  plugin.destroy(instance);
  for (const auto* selected : {full_first, shared_first}) {
    driver = {};
    instance = plugin.create(&input, selected, 4, &reason);
    require(instance != nullptr && reason == nullptr && driver.loads == 2 &&
                driver.functions == 2 && driver.preloads == 2 && driver.launch_calls == 0 &&
                ((driver.module_images[0] == 1 && driver.module_images[1] == 2) ||
                 (driver.module_images[0] == 2 && driver.module_images[1] == 1)),
            "mixed selection must preload both exact cubins once, independent of first node");
    driver.context = address(0xd000);
    plugin.destroy(instance);
    require(driver.unloads == 2 && driver.context == address(0xd000) && owner.use_count() == 2,
            "both native variants must retire in their owner context without leaking it");
  }
}

void exact_plan_driver_launch() {
  driver = {};
  const auto& plugin = norm_rope_plugin();
  require(plugin.launch != nullptr, "Norm/RoPE must implement the native launch callback");
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  NormRopeActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "launch test activation failed");
  // Frozen capture ABI, with ONLY the Plan's separate runtime strides and
  // norm-only 3-CTA grid. Epsilon bytes are IEEE-754 literals, not recomputed.
  constexpr std::array<std::uint64_t, 37> expected{
      0x400000, 0x100000, 2048, 0x11000000, 0x3727c5ac, 0x600000, 2048,
      0x200000, 512, 0x12000000, 0x3727c5ac, 0x300000, 64, 0x10000000, 64,
      0x500000, 128, 0x13000000, 0x14000000, 0x358637bd, 0x10000000, 64,
      0x400000, 0x800000, 0x800000, 64, 132, 0x700000, 41984, 656, 0,
      0x700000, 0x700000, 0, 2048, 0, 0};
  Request fixture(node);
  for (const std::uint64_t position : {0, 1, 63, 64, 127}) {
    driver.launch_calls = 0;
    fixture.request.position = position;
    // Runtime may pass its per-Session max workspace even to a zero-byte node.
    fixture.request.workspace = position == 0 ? nullptr : address(0x900000);
    require(plugin.launch(instance, &fixture.request) == 0 && driver.launch_calls == 1 &&
                driver.function == address(0x100) && driver.grid == 3 &&
                driver.grid_y == 1 && driver.block == 128 && driver.smem == 16 &&
                driver.stream == fixture.request.stream && driver.arguments == expected &&
                driver.loads == 1 && driver.functions == 1 && driver.preloads == 1,
            "Plan bindings must reach the exact 37-parameter Driver launch without repacking/loading");
  }
  // The fake addresses are deliberately not readable host memory. This checks
  // no CPU readback; it does NOT establish the caller's device-position value.
  plugin.destroy(instance);
}

void exact_shared_driver_launch() {
  driver = {};
  const auto& plugin = norm_rope_plugin();
  SharedNode shared;
  const ResidentNodeDescriptorV1* nodes[]{&shared.descriptor};
  NormRopeActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "shared launch activation failed");
  // Independent ABI literal from the bound HAS_INDEXER=False PTX, not the
  // full-indexer argument positions. Three final slots are outside this ABI.
  constexpr std::array<std::uint64_t, 37> expected{
      0x400000, 0x100000, 2048, 0x11000000, 0x3727c5ac, 0x600000, 2048,
      0x200000, 512, 0x12000000, 0x3727c5ac, 0x300000, 64, 0x10000000, 64,
      0, 0, 0, 0x358637bd, 0, 64, 0x400000, 0, 0, 0x700000, 41984, 656,
      0, 0x700000, 0x700000, 0, 2048, 0, 0};
  // Separate stack objects give ASan an independent redzone for each actual
  // short pointer array; adjacent members inside SharedRequest cannot do so.
  const void* short_inputs[4]{address(0x100000), address(0x200000), address(0x300000),
                              address(0x400000)};
  void* short_outputs[1]{address(0x600000)};
  void* short_states[1]{address(0x700000)};
  const void* short_operands[3]{address(0x10000000), address(0x11000000), address(0x12000000)};
  SharedRequest fixture(shared);
  fixture.request.inputs = short_inputs;
  fixture.request.outputs = short_outputs;
  fixture.request.mutable_state = short_states;
  fixture.request.resident_operands = short_operands;
  for (const std::uint64_t position : {0, 1, 63, 64, 127}) {
    fixture.request.position = position;
    fixture.request.workspace = position == 0 ? nullptr : address(0x900000);
    driver.launch_calls = 0;
    forbid_norm_rope_heap = true;
    const auto status = plugin.launch(instance, &fixture.request);
    forbid_norm_rope_heap = false;
    require(status == 0 && driver.launch_calls == 1 && driver.launched_image == 2 &&
                driver.argument_count == 34 && driver.arguments == expected &&
                driver.grid == 4 && driver.grid_y == 1 && driver.block == 128 && driver.smem == 16 &&
                driver.stream == fixture.request.stream && driver.loads == 1 &&
                driver.functions == 1 && driver.preloads == 1,
            "shared Plan must launch the actual false cubin with 34 parameters, four CTA and no allocation/load");
  }
  plugin.destroy(instance);
}

void capacity_two_launch_contracts() {
  driver = {};
  const auto& plugin = norm_rope_plugin();
  Node full;
  SharedNode shared;
  capacity_two(full);
  capacity_two(shared);
  const ResidentNodeDescriptorV1* nodes[]{&full.descriptor, &shared.descriptor};
  NormRopeActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 2, nullptr);
  require(instance != nullptr && driver.loads == 2 && driver.preloads == 2,
          "C2 full/shared activation must reuse both preloaded frozen cubins");

  Request full_request(full);
  // The 33-page MLA range extends beyond 0x800000, so the independent indexer
  // cache starts after it. This is an address contract fixture, not storage.
  full_request.states[1] = address(0x900000);
  full_request.request.tokens = 2;
  full_request.request.position = 2048;
  forbid_norm_rope_heap = true;
  auto status = plugin.launch(instance, &full_request.request);
  forbid_norm_rope_heap = false;
  require(status == 0 && driver.launch_calls == 1 && driver.launched_image == 1 &&
              driver.grid == 3 && driver.grid_y == 2 && driver.argument_count == 37 &&
              driver.arguments[0] == 0x400000 && driver.arguments[1] == 0x100000 &&
              driver.arguments[5] == 0x600000 && driver.arguments[23] == 0x900000 &&
              driver.arguments[24] == 0x900000 && driver.arguments[27] == 0x700000 &&
              driver.loads == 2 && driver.preloads == 2,
          "C2 full Plan must enqueue two rows through the unchanged 37-parameter ABI");

  SharedRequest shared_request(shared);
  shared_request.request.tokens = 2;
  shared_request.request.position = 2048;
  driver.launch_calls = 0;
  forbid_norm_rope_heap = true;
  status = plugin.launch(instance, &shared_request.request);
  forbid_norm_rope_heap = false;
  require(status == 0 && driver.launch_calls == 1 && driver.launched_image == 2 &&
              driver.grid == 4 && driver.grid_y == 2 && driver.argument_count == 34 &&
              driver.loads == 2 && driver.preloads == 2,
          "C2 shared Plan must enqueue two rows through the unchanged 34-parameter ABI");

  // The C2 descriptor remains reusable for a one-token decode. Both the token
  // capacity and the 2112-position cache/RoPE extent are independently bounded.
  full_request.request.tokens = 1;
  full_request.request.position = 2111;
  driver.launch_calls = 0;
  require(plugin.launch(instance, &full_request.request) == 0 &&
              driver.launch_calls == 1 && driver.grid_y == 1,
          "C2 Plan must admit its final single position");
  full_request.request.tokens = 2;
  full_request.request.position = 2110;
  driver.launch_calls = 0;
  require(plugin.launch(instance, &full_request.request) == 0 &&
              driver.launch_calls == 1 && driver.grid_y == 2,
          "C2 Plan must admit an exact position+tokens boundary");
  const auto rejects = [&](std::uint32_t tokens, std::uint64_t position) {
    full_request.request.tokens = tokens;
    full_request.request.position = position;
    driver.launch_calls = 0;
    require(plugin.launch(instance, &full_request.request) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch) &&
                driver.launch_calls == 0,
            "C2 token/position overflow must reject before CUDA submission");
  };
  rejects(0, 0);
  rejects(3, 0);
  rejects(2, 2111);
  rejects(1, 2112);
  rejects(1, std::numeric_limits<std::uint64_t>::max());

  // Range validation must use full C2 extents, including row 2 and all 33
  // cache pages, rather than the legacy C1 byte lengths.
  full_request.request.tokens = 2;
  full_request.request.position = 2048;
  full_request.outputs[0] = address(0x101000);
  driver.launch_calls = 0;
  require(plugin.launch(instance, &full_request.request) ==
              static_cast<std::int32_t>(KernelStatusV1::invalid_launch) &&
              driver.launch_calls == 0,
          "C2 second-row read/output overlap must be rejected");
  full_request.outputs[0] = address(0x600000);
  full_request.states[1] = address(0x700000 + 83968);
  require(plugin.launch(instance, &full_request.request) ==
              static_cast<std::int32_t>(KernelStatusV1::invalid_launch) &&
              driver.launch_calls == 0,
          "C2 cache validation must cover pages beyond the C1 extent");

  plugin.destroy(instance);
}

void selected_variants_control_launches() {
  const auto& plugin = norm_rope_plugin();
  Node full;
  SharedNode shared;
  const ResidentNodeDescriptorV1* full_only[]{&full.descriptor};
  const ResidentNodeDescriptorV1* shared_only[]{&shared.descriptor};
  const ResidentNodeDescriptorV1* mixed[]{&shared.descriptor, &full.descriptor};
  NormRopeActivationInput input{address(0xc000), std::make_shared<int>(7)};
  Request full_request(full);
  SharedRequest shared_request(shared);
  constexpr auto incompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  for (int selected = 0; selected < 2; ++selected) {
    driver = {};
    auto* instance = plugin.create(&input, selected == 0 ? full_only : shared_only, 1, nullptr);
    require(instance != nullptr, "single-variant activation failed");
    const auto* absent = selected == 0 ? &shared_request.request : &full_request.request;
    const int preparation = driver.preparation_calls;
    require(plugin.launch(instance, absent) == incompatible && driver.launch_calls == 0 &&
                driver.preparation_calls == preparation && driver.loads == 1 &&
                driver.functions == 1 && driver.preloads == 1,
            "an unselected variant must reject without Driver work or lazy module loading");
    plugin.destroy(instance);
  }
  driver = {};
  auto* instance = plugin.create(&input, mixed, 2, nullptr);
  require(instance != nullptr, "mixed launch activation failed");
  for (std::uint64_t index = 0; index < 128; ++index) {
    auto& request = index % 2 == 0 ? full_request.request : shared_request.request;
    request.position = index;
    request.session_id = index + 1;
    request.stream = index % 2 == 0 ? address(0x50000000) : address(0x60000000);
    full_request.inputs[0] = address(0x100000 + index * 0x1000);
    shared_request.inputs[0] = address(0x100000 + index * 0x1000);
    driver.launch_calls = 0;
    forbid_norm_rope_heap = true;
    const auto status = plugin.launch(instance, &request);
    forbid_norm_rope_heap = false;
    require(status == 0 && driver.launch_calls == 1 &&
                driver.launched_image == (index % 2 == 0 ? 1U : 2U) &&
                driver.argument_count == (index % 2 == 0 ? 37U : 34U) &&
                driver.grid == (index % 2 == 0 ? 3U : 4U) &&
                driver.grid_y == 1 &&
                driver.arguments[1] == 0x100000 + index * 0x1000 &&
                driver.stream == request.stream && driver.loads == 2 &&
                driver.functions == 2 && driver.preloads == 2,
            "mixed launches must select the preloaded function without retaining prior pointers or stream");
  }
  plugin.destroy(instance);
  require(driver.unloads == 2, "mixed launch activation must retire both native modules");
}

void shared_invalid_launch_never_submits() {
  driver = {};
  const auto& plugin = norm_rope_plugin();
  SharedNode node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  NormRopeActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "shared negative launch activation failed");
  constexpr auto incompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto rejects = [&](SharedRequest& fixture,
                           std::int32_t expected = static_cast<std::int32_t>(KernelStatusV1::invalid_launch)) {
    driver.launch_calls = 0;
    require(plugin.launch(instance, &fixture.request) == expected && driver.launch_calls == 0,
            "invalid shared request must reject before a CUDA launch");
  };
  using Mutation = void (*)(SharedRequest&);
  const Mutation mutations[]{
      [](SharedRequest& r) { r.request.tokens = 0; },
      [](SharedRequest& r) { r.request.tokens = 2; },
      [](SharedRequest& r) { r.request.position = 128; },
      [](SharedRequest& r) { r.request.position = std::numeric_limits<std::uint64_t>::max(); },
      [](SharedRequest& r) { r.request.descriptor = nullptr; },
      [](SharedRequest& r) { r.request.stream = nullptr; },
      [](SharedRequest& r) { r.request.inputs = nullptr; },
      [](SharedRequest& r) { r.request.outputs = nullptr; },
      [](SharedRequest& r) { r.request.mutable_state = nullptr; },
      [](SharedRequest& r) { r.request.resident_operands = nullptr; },
  };
  for (auto mutation : mutations) { SharedRequest fixture(node); mutation(fixture); rejects(fixture); }
  const auto set_pointer = [](SharedRequest& request, std::size_t index, void* pointer) {
    if (index < 4) request.inputs[index] = pointer;
    else if (index < 7) request.operands[index - 4] = pointer;
    else if (index == 7) request.outputs[0] = pointer;
    else request.states[0] = pointer;
  };
  constexpr std::uintptr_t bases[]{0x100000, 0x200000, 0x300000, 0x400000,
      0x10000000, 0x11000000, 0x12000000, 0x600000, 0x700000};
  constexpr std::size_t sizes[]{4096, 1024, 128, 8, 16384, 4096, 1024, 4096, 83968};
  for (std::size_t index = 0; index < 9; ++index) {
    for (auto bad : {std::uintptr_t{0}, bases[index] + 1}) {
      SharedRequest fixture(node); set_pointer(fixture, index, address(bad)); rejects(fixture);
    }
    if (sizes[index] > 16) {
      SharedRequest fixture(node);
      set_pointer(fixture, index, address(std::numeric_limits<std::uintptr_t>::max() - 15));
      rejects(fixture);
    }
  }
  for (std::size_t writable = 7; writable < 9; ++writable) {
    for (std::size_t other = 0; other < 9; ++other) {
      if (writable == other) continue;
      SharedRequest exact(node); set_pointer(exact, writable, address(bases[other])); rejects(exact);
      SharedRequest partial(node);
      set_pointer(partial, writable, address(bases[other] + (sizes[other] - 1) / 16 * 16));
      rejects(partial);
    }
  }
  SharedRequest shared_reads(node);
  shared_reads.inputs[0] = shared_reads.operands[1];
  require(plugin.launch(instance, &shared_reads.request) == 0,
          "shared read/read aliases remain valid");
  SharedRequest adjacent(node);
  adjacent.outputs[0] = address(0x700000 - 4096);
  adjacent.inputs[0] = address(0x700000 - 8192);
  require(plugin.launch(instance, &adjacent.request) == 0,
          "shared adjacent complete read/write ranges remain valid");
  SharedRequest valid(node);
  node.descriptor.workspace_bytes = 16;
  rejects(valid, incompatible);
  node.descriptor.workspace_bytes = 0;
  node.descriptor.input_count = 5;
  rejects(valid, incompatible);
  node.descriptor.input_count = 4;
  for (auto wrong : {static_cast<void*>(nullptr), address(0xd000)}) {
    driver.context = wrong;
    rejects(valid, failure);
  }
  driver.context = input.expected_context;
  driver.fail_preparation = driver.preparation_calls + 1;
  rejects(valid, failure);
  driver.fail_preparation = 0;
  driver.fail_launch = true;
  driver.launch_calls = 0;
  require(plugin.launch(instance, &valid.request) == failure && driver.launch_calls == 1 &&
              driver.launched_image == 2 && driver.unloads == 0 && driver.loads == 1,
          "failed shared submission must retain the instance and borrowed stream resources");
  driver.fail_launch = false;
  require(plugin.launch(instance, &valid.request) == 0 && driver.loads == 1 && driver.preloads == 1,
          "shared submission failure must not mutate/reload activation bindings");
  plugin.destroy(instance);
}

void invalid_launch_never_submits() {
  driver = {};
  const auto& plugin = norm_rope_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  NormRopeActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "negative launch test activation failed");
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto incompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  Request valid(node);
  require(plugin.launch(nullptr, &valid.request) == invalid &&
              plugin.launch(instance, nullptr) == invalid && driver.launch_calls == 0,
          "null request/instance must not submit work");
  const auto rejects = [&](Request& value,
                           std::int32_t expected = static_cast<std::int32_t>(KernelStatusV1::invalid_launch)) {
    driver.launch_calls = 0;
    require(plugin.launch(instance, &value.request) == expected && driver.launch_calls == 0,
            "invalid metadata/address/context must reject before the first kernel");
  };
  using Mutation = void (*)(Request&);
  const Mutation mutations[]{
      [](Request& r) { r.request.tokens = 0; },
      [](Request& r) { r.request.tokens = 2; },
      [](Request& r) { r.request.position = 128; },
      [](Request& r) { r.request.position = std::numeric_limits<std::uint64_t>::max(); },
      [](Request& r) { r.request.descriptor = nullptr; },
      [](Request& r) { r.request.stream = nullptr; },
      [](Request& r) { r.request.inputs = nullptr; },
      [](Request& r) { r.request.outputs = nullptr; },
      [](Request& r) { r.request.mutable_state = nullptr; },
      [](Request& r) { r.request.resident_operands = nullptr; },
  };
  for (auto mutation : mutations) { Request value(node); mutation(value); rejects(value); }
  const auto set_pointer = [](Request& value, std::size_t index, void* pointer) {
    if (index < 5) value.inputs[index] = pointer;
    else if (index < 10) value.operands[index - 5] = pointer;
    else if (index == 10) value.outputs[0] = pointer;
    else value.states[index - 11] = pointer;
  };
  constexpr std::uintptr_t bases[]{0x100000, 0x200000, 0x300000, 0x400000, 0x500000,
      0x10000000, 0x11000000, 0x12000000, 0x13000000, 0x14000000,
      0x600000, 0x700000, 0x800000};
  constexpr std::size_t sizes[]{4096, 1024, 128, 8, 256, 16384, 4096, 1024, 512, 512,
                                4096, 83968, 16896};
  for (std::size_t index = 0; index < 13; ++index) {
    for (auto bad : {std::uintptr_t{0}, bases[index] + 1}) {
      Request value(node); set_pointer(value, index, address(bad)); rejects(value);
    }
    if (sizes[index] > 16) {
      Request overflow(node);
      set_pointer(overflow, index, address(std::numeric_limits<std::uintptr_t>::max() - 15));
      rejects(overflow);
    }
  }
  // Every writable FULL range must exclude all reads and other writes, not
  // just the selected position's cache row. All read/read sharing is legal.
  for (std::size_t writable = 10; writable < 13; ++writable) {
    for (std::size_t other = 0; other < 13; ++other) {
      if (writable == other) continue;
      Request exact(node); set_pointer(exact, writable, address(bases[other])); rejects(exact);
      Request partial(node);
      set_pointer(partial, writable, address(bases[other] + (sizes[other] - 1) / 16 * 16));
      rejects(partial);
    }
  }
  Request shared_reads(node);
  shared_reads.inputs[0] = shared_reads.operands[1];
  shared_reads.operands[4] = shared_reads.operands[3];
  require(plugin.launch(instance, &shared_reads.request) == 0,
          "read-only inputs and operands may share storage");
  Request adjacent(node);
  adjacent.outputs[0] = address(0x700000 - 4096);
  adjacent.states[1] = address(0x700000 + 83968);
  require(plugin.launch(instance, &adjacent.request) == 0,
          "legal adjacent writable ranges must be accepted");
  adjacent.inputs[0] = address(0x700000 - 8192);
  require(plugin.launch(instance, &adjacent.request) == 0,
          "legal read/write adjacency must also be accepted");
  node.descriptor.workspace_bytes = 16;
  rejects(valid, incompatible);
  node.descriptor.workspace_bytes = 0;
  for (auto wrong : {static_cast<void*>(nullptr), address(0xd000)}) {
    driver.context = wrong;
    rejects(valid, failure);
  }
  driver.context = activation.expected_context;
  driver.fail_preparation = driver.preparation_calls + 1;
  rejects(valid, failure);
  driver.fail_preparation = 0;
  driver.fail_launch = true;
  driver.launch_calls = 0;
  require(plugin.launch(instance, &valid.request) == failure && driver.launch_calls == 1 &&
              driver.unloads == 0 && driver.loads == 1,
          "failed submission must report failure without releasing borrowed resources");
  // Runtime must observe/drain the stream before releasing buffers or destroy;
  // this host fake checks only submission ordering, not device completion.
  driver.fail_launch = false;
  require(plugin.launch(instance, &valid.request) == 0 && driver.loads == 1,
          "submission failure must not reload or mutate activation bindings");
  plugin.destroy(instance);
}

void physical_descriptor_rejections() {
  const auto& plugin = norm_rope_plugin();
  NormRopeActivationInput activation{address(0xc000), std::make_shared<int>(7)};
  const auto rejects = [&](const ResidentNodeDescriptorV1* descriptor) {
    driver = {};
    const char* reason = nullptr;
    const ResidentNodeDescriptorV1* nodes[]{descriptor};
    require(!plugin.validate(descriptor, &reason) && reason != nullptr &&
                plugin.create(&activation, nodes, 1, &reason) == nullptr &&
                reason != nullptr && driver.preparation_calls == 0,
            "non-admitted descriptors must fail before any CUDA preparation");
  };
  rejects(nullptr);
  using Mutation = void (*)(Node&);
  const Mutation mutations[]{
      [](Node& n) { n.descriptor.operation_id = nullptr; },
      [](Node& n) { n.descriptor.operation_id = ""; },
      [](Node& n) { n.descriptor.kernel_id = nullptr; },
      [](Node& n) { n.descriptor.kernel_id = "glm_moe_dsa.fused_q.v1"; },
      [](Node& n) { n.descriptor.target_sm = nullptr; },
      [](Node& n) { n.descriptor.target_sm = "sm_120"; },
      [](Node& n) { n.descriptor.target_sm = "sm_121a"; },
      [](Node& n) { n.descriptor.workspace_bytes = 16; },
      [](Node& n) { n.descriptor.workspace_alignment = 16; },
      [](Node& n) { n.descriptor.inputs = nullptr; },
      [](Node& n) { n.descriptor.input_count = 4; },
      [](Node& n) { n.descriptor.input_count = 6; },
      [](Node& n) { n.descriptor.outputs = nullptr; },
      [](Node& n) { n.descriptor.output_count = 0; },
      [](Node& n) { n.descriptor.output_count = 2; },
      [](Node& n) { n.descriptor.mutable_state = nullptr; },
      [](Node& n) { n.descriptor.mutable_state_count = 1; },
      [](Node& n) { n.descriptor.mutable_state_count = 3; },
      [](Node& n) { n.descriptor.resident_operands = nullptr; },
      [](Node& n) { n.descriptor.resident_operand_count = 4; },
      [](Node& n) { n.descriptor.resident_operand_count = 6; },
  };
  for (auto mutation : mutations) { Node node; mutation(node); rejects(&node.descriptor); }
  for (std::size_t index = 0; index < 8; ++index) {
    for (int field = 0; field < 13; ++field) {
      Node node;
      auto& view = index < 5 ? node.inputs[index] : index == 5 ? node.output : node.states[index - 6];
      if (field == 0) view.buffer_id = nullptr;
      else if (field == 1) view.buffer_id = "";
      else if (field == 2) ++view.bytes;
      else if (field == 3) view.dtype = ScalarType::unknown;
      else if (field == 4) ++view.rank;
      else if (field < 9) ++view.shape[field - 5];
      else ++view.element_strides[field - 9];
      rejects(&node.descriptor);
    }
  }
  for (std::size_t index = 0; index < 5; ++index) {
    for (int field = 0; field < 15; ++field) {
      Node node;
      auto& view = node.operands[index];
      if (field == 0) view.view_id = nullptr;
      else if (field == 1) view.view_id = "";
      else if (field == 2) ++view.bytes;
      else if (field == 3) view.dtype = ScalarType::unknown;
      else if (field == 4) ++view.rank;
      else if (field < 9) ++view.shape[field - 5];
      else if (field < 13) ++view.element_strides[field - 9];
      else if (field == 13) ++view.offset;
      else view.offset = std::numeric_limits<std::size_t>::max() - 15;
      rejects(&node.descriptor);
    }
  }
  Node shared;
  shared.operands[4].offset = shared.operands[3].offset;
  require(plugin.validate(&shared.descriptor, nullptr), "read/read Resident overlap is allowed");
}

void shared_physical_descriptor_rejections() {
  const auto& plugin = norm_rope_plugin();
  NormRopeActivationInput input{address(0xc000), std::make_shared<int>(7)};
  Node full;
  const auto rejects = [&](const ResidentNodeDescriptorV1* candidate) {
    driver = {};
    const char* reason = nullptr;
    const ResidentNodeDescriptorV1* selected[]{&full.descriptor, candidate};
    require(!plugin.validate(candidate, &reason) && reason != nullptr &&
                plugin.create(&input, selected, 2, &reason) == nullptr && reason != nullptr &&
                driver.preparation_calls == 0,
            "invalid shared bindings must reject the complete selection before any CUDA preparation");
  };
  using Mutation = void (*)(SharedNode&);
  const Mutation mutations[]{
      [](SharedNode& n) { n.descriptor.operation_id = nullptr; },
      [](SharedNode& n) { n.descriptor.operation_id = ""; },
      [](SharedNode& n) { n.descriptor.kernel_id = nullptr; },
      [](SharedNode& n) { n.descriptor.kernel_id = "glm_moe_dsa.fused_q.v1"; },
      [](SharedNode& n) { n.descriptor.target_sm = nullptr; },
      [](SharedNode& n) { n.descriptor.target_sm = "sm_120"; },
      [](SharedNode& n) { n.descriptor.target_sm = "sm_121a"; },
      [](SharedNode& n) { n.descriptor.workspace_bytes = 16; },
      [](SharedNode& n) { n.descriptor.workspace_alignment = 16; },
      [](SharedNode& n) { n.descriptor.inputs = nullptr; },
      [](SharedNode& n) { n.descriptor.input_count = 0; },
      [](SharedNode& n) { n.descriptor.input_count = 3; },
      [](SharedNode& n) { n.descriptor.input_count = 5; },
      [](SharedNode& n) { n.descriptor.outputs = nullptr; },
      [](SharedNode& n) { n.descriptor.output_count = 0; },
      [](SharedNode& n) { n.descriptor.output_count = 2; },
      [](SharedNode& n) { n.descriptor.mutable_state = nullptr; },
      [](SharedNode& n) { n.descriptor.mutable_state_count = 0; },
      [](SharedNode& n) { n.descriptor.mutable_state_count = 2; },
      [](SharedNode& n) { n.descriptor.resident_operands = nullptr; },
      [](SharedNode& n) { n.descriptor.resident_operand_count = 2; },
      [](SharedNode& n) { n.descriptor.resident_operand_count = 4; },
      [](SharedNode& n) { n.descriptor.resident_operand_count = 5; },
  };
  for (auto mutation : mutations) { SharedNode node; mutation(node); rejects(&node.descriptor); }
  // Check every full/shared count hybrid using backing arrays large enough for
  // both valid variants. Malformed memory extents are not a supported input.
  for (const auto inputs : {4U, 5U}) {
    for (const auto states : {1U, 2U}) {
      for (const auto operands : {3U, 5U}) {
        if ((inputs == 4 && states == 1 && operands == 3) ||
            (inputs == 5 && states == 2 && operands == 5)) continue;
        Node candidate;
        candidate.descriptor.input_count = inputs;
        candidate.descriptor.mutable_state_count = states;
        candidate.descriptor.resident_operand_count = operands;
        rejects(&candidate.descriptor);
      }
    }
  }
  for (std::size_t index = 0; index < 6; ++index) {
    for (int field = 0; field < 13; ++field) {
      SharedNode node;
      auto& view = index < 4 ? node.inputs[index] : index == 4 ? node.output : node.state;
      if (field == 0) view.buffer_id = nullptr;
      else if (field == 1) view.buffer_id = "";
      else if (field == 2) ++view.bytes;
      else if (field == 3) view.dtype = ScalarType::unknown;
      else if (field == 4) ++view.rank;
      else if (field < 9) ++view.shape[field - 5];
      else ++view.element_strides[field - 9];
      rejects(&node.descriptor);
    }
  }
  for (std::size_t index = 0; index < 3; ++index) {
    for (int field = 0; field < 15; ++field) {
      SharedNode node;
      auto& view = node.operands[index];
      if (field == 0) view.view_id = nullptr;
      else if (field == 1) view.view_id = "";
      else if (field == 2) ++view.bytes;
      else if (field == 3) view.dtype = ScalarType::unknown;
      else if (field == 4) ++view.rank;
      else if (field < 9) ++view.shape[field - 5];
      else if (field < 13) ++view.element_strides[field - 9];
      else if (field == 13) ++view.offset;
      else view.offset = std::numeric_limits<std::size_t>::max() - 15;
      rejects(&node.descriptor);
    }
  }
  SharedNode shared;
  shared.operands[2].offset = shared.operands[1].offset;
  require(plugin.validate(&shared.descriptor, nullptr), "shared read/read Resident offsets may overlap");
}

void mixed_activation_failures_unwind() {
  const auto& plugin = norm_rope_plugin();
  Node full;
  SharedNode shared;
  const ResidentNodeDescriptorV1* selected[]{&shared.descriptor, &full.descriptor};
  auto owner = std::make_shared<int>(7);
  NormRopeActivationInput input{address(0xc000), owner};
  driver = {};
  auto* instance = plugin.create(&input, selected, 2, nullptr);
  require(instance != nullptr && driver.loads == 2, "mixed failure baseline activation failed");
  const auto preparation_count = driver.preparation_calls;
  plugin.destroy(instance);
  bool failed_after_one_module = false, failed_after_both_modules = false;
  for (int fault = 1; fault <= preparation_count; ++fault) {
    driver = {};
    driver.fail_preparation = fault;
    const char* reason = nullptr;
    require(plugin.create(&input, selected, 2, &reason) == nullptr && reason != nullptr &&
                driver.loads == driver.unloads && owner.use_count() == 2 &&
                driver.context == input.expected_context,
            "every mixed preparation failure must release all loaded modules and its context owner");
    for (auto context : driver.module_contexts)
      require(context == nullptr, "failed mixed activation must leave no loaded external module");
    failed_after_one_module |= driver.loads == 1;
    failed_after_both_modules |= driver.loads == 2;
  }
  require(failed_after_one_module && failed_after_both_modules,
          "mixed fault coverage must include failures during and after second module loading");
  driver = {};
  const char* reason = nullptr;
  forbid_norm_rope_heap = true;
  instance = plugin.create(&input, selected, 2, &reason);
  forbid_norm_rope_heap = false;
  require(instance == nullptr && reason != nullptr && driver.loads == 0 && owner.use_count() == 2,
          "mixed allocation failure must not leak ownership or prepare native modules");
}

void activation_failures_and_cleanup() {
  const auto& plugin = norm_rope_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto owner = std::make_shared<int>(7);
  NormRopeActivationInput input{address(0xc000), owner};
  const auto rejects = [&](const NormRopeActivationInput* activation,
                           const ResidentNodeDescriptorV1* const* selected, std::size_t count) {
    driver = {};
    const char* reason = nullptr;
    require(plugin.create(activation, selected, count, &reason) == nullptr && reason != nullptr &&
                driver.preparation_calls == 0, "invalid activation must not reach the Driver");
  };
  rejects(nullptr, nodes, 1);
  rejects(&input, nullptr, 1);
  rejects(&input, nodes, 0);
  const ResidentNodeDescriptorV1* mixed[]{&node.descriptor, nullptr};
  rejects(&input, mixed, 2);
  input.expected_context = nullptr;
  rejects(&input, nodes, 1);
  input.expected_context = address(0xc000);
  input.context_owner.reset();
  rejects(&input, nodes, 1);
  std::shared_ptr<const void> empty;
  input.context_owner = std::shared_ptr<const void>(empty, address(0xc000));
  rejects(&input, nodes, 1);
  input.context_owner = owner;
  for (int field = 0; field < 5; ++field) {
    driver = {};
    if (field == 0) driver.context = nullptr;
    if (field == 1) driver.context = address(0xd000);
    if (field == 2) driver.major = 11;
    if (field == 3) driver.minor = 0;
    if (field == 4) driver.sms = 49;
    const char* reason = nullptr;
    require(plugin.create(&input, nodes, 1, &reason) == nullptr && reason != nullptr && driver.loads == 0,
            "wrong context or device must fail before native module loading");
  }
  driver = {};
  forbid_norm_rope_heap = true;
  const char* reason = nullptr;
  auto* failed = plugin.create(&input, nodes, 1, &reason);
  forbid_norm_rope_heap = false;
  require(failed == nullptr && reason != nullptr && driver.loads == 0,
          "activation allocation failure must return a stable reason without throwing");
  driver = {};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "baseline activation failed");
  const int preparation_count = driver.preparation_calls;
  plugin.destroy(instance);
  for (int fault = 1; fault <= preparation_count; ++fault) {
    driver = {};
    driver.fail_preparation = fault;
    reason = nullptr;
    require(plugin.create(&input, nodes, 1, &reason) == nullptr && reason != nullptr &&
                driver.loads == driver.unloads && owner.use_count() == 2,
            "every failed Driver preparation must unwind the real instance and owner");
  }
  // A shared_ptr owning alias may store nullptr; its control block, not get(),
  // establishes ownership. Conversely the non-owning alias above is rejected.
  input.context_owner = std::shared_ptr<const void>(owner, nullptr);
  driver = {};
  instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "owning null alias must retain its context");
  driver.fail_preparation = driver.preparation_calls + 1;
  plugin.destroy(instance);
  require(driver.pushes == 1 && driver.unloads == 1 && driver.pops == 1 &&
              driver.context == input.expected_context,
          "failed context query must establish the owned context before unload");
  for (int fault = 0; fault < 4; ++fault) {
    const auto child = ::fork();
    require(child >= 0, "fork failed for cleanup death test");
    if (child == 0) {
      std::set_terminate([] { ::_exit(86); });
      driver = {};
      auto* owned = plugin.create(&input, nodes, 1, nullptr);
      require(owned != nullptr, "cleanup death test activation failed");
      driver.context = address(0xd000);
      driver.fail_push = fault == 0;
      driver.fail_unload = fault == 1;
      driver.fail_pop = fault == 2;
      driver.wrong_popped = fault == 3;
      plugin.destroy(owned);
      ::_exit(0);
    }
    int status = 0;
    require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
            "unsafe noexcept cleanup must terminate, not lose handles/context and return");
  }
}

void independent_no_heap_launches() {
  driver = {};
  const auto& plugin = norm_rope_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  NormRopeActivationInput first_input{driver.context, std::make_shared<int>(7)};
  auto* first = plugin.create(&first_input, nodes, 1, nullptr);
  driver.context = address(0xd000);
  NormRopeActivationInput second_input{driver.context, std::make_shared<int>(8)};
  auto* second = plugin.create(&second_input, nodes, 1, nullptr);
  require(first != nullptr && second != nullptr && first != second && driver.loads == 2,
          "independent context activations must own separate modules");
  Request fixture(node);
  driver.launch_calls = 0;
  require(plugin.launch(first, &fixture.request) ==
              static_cast<std::int32_t>(KernelStatusV1::launch_failure) && driver.launch_calls == 0,
          "a second activation must not replace the first activation's context identity");
  std::atomic<int> ready{}, finished{};
  std::atomic_bool start{};
  const auto run = [&](std::uint64_t session, CUstream stream) {
    driver = {};
    Request request(node);
    request.request.session_id = session;
    request.request.stream = stream;
    request.inputs[0] = address(0x100000 + session * 0x10000);
    request.outputs[0] = address(0x600000 + session * 0x10000);
    ++ready;
    while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
    for (std::uint64_t iteration = 0; iteration < 256; ++iteration) {
      driver.context = iteration % 2 == 0 ? first_input.expected_context : second_input.expected_context;
      request.request.position = iteration % 128;
      driver.launch_calls = 0;
      require(plugin.launch(iteration % 2 == 0 ? first : second, &request.request) == 0 &&
                  driver.launch_calls == 1 && driver.loads == 0 && driver.preloads == 0 &&
                  driver.stream == stream && driver.arguments[1] == 0x100000 + session * 0x10000 &&
                  driver.arguments[5] == 0x600000 + session * 0x10000,
              "concurrent launches must not allocate/reload or retain another launch's pointers/stream");
    }
    ++finished;
  };
  std::thread left(run, 1, address(0x50000000));
  std::thread right(run, 2, address(0x60000000));
  while (ready.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  forbid_norm_rope_heap = true;
  start.store(true, std::memory_order_release);
  while (finished.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  forbid_norm_rope_heap = false;
  left.join(); right.join();
  plugin.destroy(first);
  plugin.destroy(second);
  require(driver.unloads == 2 && driver.context == second_input.expected_context,
          "both independent instances must unload while restoring the caller context");
}
}  // namespace

extern "C" CUresult cuInit(unsigned flags) {
  require(flags == 0, "unexpected cuInit flags");
  return driver.prepare();
}
extern "C" CUresult cuCtxGetCurrent(CUcontext* result) {
  *result = driver.context;
  return driver.prepare();
}
extern "C" CUresult cuCtxPushCurrent(CUcontext context) {
  ++driver.pushes;
  if (driver.fail_push) return 1;
  driver.previous = driver.context;
  driver.context = context;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuCtxPopCurrent(CUcontext* result) {
  ++driver.pops;
  if (driver.fail_pop) return 1;
  *result = driver.wrong_popped ? address(0xe000) : driver.context;
  driver.context = driver.previous;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuCtxGetDevice(CUdevice* result) {
  *result = 0;
  return driver.prepare();
}
extern "C" CUresult cuDeviceGetAttribute(int* result, CUdevice_attribute attribute,
                                        CUdevice device) {
  require(device == 0, "unexpected CUDA device");
  switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *result = driver.major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *result = driver.minor; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *result = driver.sms; break;
  }
  return driver.prepare();
}
extern "C" CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  require(image != nullptr && (*static_cast<const unsigned char*>(image) == 1 ||
                              *static_cast<const unsigned char*>(image) == 2),
          "load must use an embedded full or shared Norm/RoPE cubin");
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  require(driver.loads < 8, "unexpected repeated module load");
  driver.module_contexts[driver.loads] = driver.context;
  driver.module_images[driver.loads] = *static_cast<const unsigned char*>(image);
  *module = address(0x100 + static_cast<std::uintptr_t>(driver.loads++));
  return CUDA_SUCCESS;
}
extern "C" CUresult cuModuleUnload(CUmodule module) {
  const auto index = reinterpret_cast<std::uintptr_t>(module) - 0x100;
  require(index < static_cast<std::size_t>(driver.loads) &&
              driver.module_contexts[index] == driver.context,
          "module unload must use its activation context");
  driver.module_contexts[index] = nullptr;
  ++driver.unloads;
  return driver.fail_unload ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuModuleGetFunction(CUfunction* function, CUmodule module,
                                       const char* name) {
  require(std::strcmp(name, "_fused_norm_rope_kernel") == 0,
          "only the captured Norm/RoPE native entry is allowed");
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  const auto index = reinterpret_cast<std::uintptr_t>(module) - 0x100;
  require(index < static_cast<std::size_t>(driver.loads), "function must belong to a loaded module");
  ++driver.functions;
  // Encode the loaded image in the external function handle so cross-thread
  // launches do not depend on the launching thread's preparation counters.
  *function = address(reinterpret_cast<std::uintptr_t>(module) +
                      (driver.module_images[index] == 2 ? 0x1000 : 0));
  return CUDA_SUCCESS;
}
extern "C" CUresult cuFuncLoad(CUfunction) {
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  ++driver.preloads;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuLaunchKernel(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                                  unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                  CUstream stream, void** args, void** extra) {
  require((gy == 1 || gy == 2) && gz == 1 && by == 1 && bz == 1 &&
              args != nullptr && extra == nullptr,
          "launch must use the bounded 2D Driver grid and explicit kernel parameters");
  ++driver.launch_calls;
  driver.function = function;
  driver.grid = gx; driver.grid_y = gy; driver.block = bx; driver.smem = smem; driver.stream = stream;
  const auto handle = reinterpret_cast<std::uintptr_t>(function);
  const bool shared = handle >= 0x1100 && handle < 0x1108;
  require(shared || (handle >= 0x100 && handle < 0x108),
          "launch must use a function from a preloaded embedded image");
  driver.launched_image = shared ? 2 : 1;
  driver.argument_count = shared ? 34 : 37;
  driver.arguments = {};
  for (std::size_t index = 0; index < driver.argument_count; ++index) {
    require(args[index] != nullptr, "all captured ABI parameters must have stack storage");
    if (shared) {
      switch (index) {
        case 4: case 10: case 18:
          driver.arguments[index] = std::bit_cast<std::uint32_t>(*static_cast<float*>(args[index]));
          break;
        case 2: case 6: case 8: case 12: case 14: case 20: case 25: case 26: case 31:
          driver.arguments[index] = static_cast<std::uint32_t>(*static_cast<std::int32_t*>(args[index]));
          break;
        default: driver.arguments[index] = *static_cast<CUdeviceptr*>(args[index]); break;
      }
      continue;
    }
    switch (index) {
      case 4: case 10: case 19:
        driver.arguments[index] = std::bit_cast<std::uint32_t>(*static_cast<float*>(args[index]));
        break;
      case 2: case 6: case 8: case 12: case 14: case 16:
      case 21: case 25: case 26: case 28: case 29: case 34:
        driver.arguments[index] = static_cast<std::uint32_t>(*static_cast<std::int32_t*>(args[index]));
        break;
      default: driver.arguments[index] = *static_cast<CUdeviceptr*>(args[index]); break;
    }
  }
  return driver.fail_launch ? 1 : CUDA_SUCCESS;
}

int main() {
  descriptor_admission();
  owned_preloaded_activation();
  selected_variants_preload_once();
  exact_plan_driver_launch();
  exact_shared_driver_launch();
  capacity_two_launch_contracts();
  selected_variants_control_launches();
  shared_invalid_launch_never_submits();
  invalid_launch_never_submits();
  physical_descriptor_rejections();
  shared_physical_descriptor_rejections();
  mixed_activation_failures_unwind();
  activation_failures_and_cleanup();
  independent_no_heap_launches();
  std::cout << "Norm/RoPE Plugin host contracts passed\n";
}
