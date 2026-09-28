#include "fixture.hpp"
#include "fake_driver.hpp"
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

bool forbid_heap = false;
void* operator new(std::size_t bytes) {
  if (forbid_heap) throw std::bad_alloc();
  if (auto* value = std::malloc(bytes ? bytes : 1)) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* value) noexcept { std::free(value); }
void operator delete[](void* value) noexcept { std::free(value); }
void operator delete(void* value, std::size_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t) noexcept { std::free(value); }

namespace {
void check(bool value, const char* reason) {
  if (!value) { std::fprintf(stderr, "FAIL: %s\n", reason); std::exit(1); }
}
void descriptors() {
  using namespace qwen_qk_test;
  const auto& plugin = mirage::backends::qwen3_moe_resident::qk_rope_plugin();
  Node node;
  const char* why = "uncleared";
  check(plugin.validate(&node.value, &why) && !why, "frozen QK/RoPE ports must validate");
  node.value.workspace_bytes = 0;
  check(!plugin.validate(&node.value, nullptr), "device position requires its declared bounded scratch");
  node.value.workspace_bytes = 256;
  ++node.inputs[0].bytes;
  check(!plugin.validate(&node.value, &why) && why, "wrong QKV extent must fail");
  --node.inputs[0].bytes;
  node.weights[2].element_strides[0] = 127;
  check(!plugin.validate(&node.value, nullptr), "wrong RoPE layout must fail");
  node.weights[2].element_strides[0] = 128;
  node.value.mutable_state_count = 1;
  check(!plugin.validate(&node.value, nullptr), "QK/RoPE cannot gain mutable state");
  check(!plugin.validate(nullptr, nullptr), "null descriptor must fail");
}
void owned_native_lifetime_and_borrowed_launch() {
  using namespace qwen_qk_test;
  using namespace qwen_qk_fake;
  reset();
  const auto& plugin = mirage::backends::qwen3_moe_resident::qk_rope_plugin();
  check(plugin.create && plugin.destroy && plugin.launch, "real native lifecycle callbacks must exist");
  Node node;
  const ResidentNodeDescriptorV1* selected[]{&node.value};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  mirage::backends::qwen3_moe_resident::QkRopeActivationInput activation{state.current, owner};
  const char* why = "uncleared";
  auto* instance = plugin.create(&activation, selected, 1, &why);
  check(instance && !why && state.modules[0] && state.modules[1] && state.function_loads == 2,
        "activation must preload the exact normal cubin and bounded helper");
  owner.reset(); activation.context_owner.reset();
  check(!weak.expired(), "activation must retain context ownership");
  Request request(node);
  check(plugin.launch(instance, &request.value) == 0 && state.pending,
        "real Driver launch must borrow the frozen ports");
  check(state.prepare_arguments == std::array<std::uintptr_t, 3>{0x100000, 0x400000, 0x700000} &&
        state.arguments == std::array<std::uintptr_t, 7>{0x100000, 0x500000, 0x700000, 0x10000000,
                                                        0x600000, 0x200000, 0x300000} &&
        state.position == 63 && state.device_cursor == 0 && state.grid == 5 && state.threads == 256 && state.stream == request.value.stream &&
        state.q_rows == 32 && state.k_rows == 4 && state.global_scratch == 0 && state.profile_scratch == 0 &&
        state.launches == 2, "normal-cubin ABI or same-stream helper mapping differs");
  check(cuStreamSynchronize(request.value.stream) == 0, "caller must complete work before retirement");
  state.current = address(0x2000);
  plugin.destroy(instance);
  check(weak.expired() && !state.module_live && state.current == address(0x2000),
        "module/context retirement must preserve caller context");
}
void launch_ranges_and_position_bounds() {
  using namespace qwen_qk_test;
  using namespace qwen_qk_fake;
  reset();
  const auto& plugin = mirage::backends::qwen3_moe_resident::qk_rope_plugin();
  Node node;
  const ResidentNodeDescriptorV1* selected[]{&node.value};
  mirage::backends::qwen3_moe_resident::QkRopeActivationInput activation{state.current, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, selected, 1, nullptr);
  check(instance, "range fixture activation must succeed");
  auto invalid = [&](const Request& request) {
    const auto before = state.launches;
    check(plugin.launch(instance, &request.value) != 0 && state.launches == before && !state.pending,
          "invalid position/range must fail before native enqueue");
  };
  { Request r(node); r.value.position = 8192; invalid(r); }
  { Request r(node); r.value.stream = address(1); invalid(r); }
  { Request r(node); r.inputs[0] = nullptr; invalid(r); }
  { Request r(node); r.inputs[0] = address(0x100001); invalid(r); }
  { Request r(node); r.outputs[0] = address(0x100010); invalid(r); }
  { Request r(node); r.outputs[1] = address(0x200010); invalid(r); }
  { Request r(node); r.value.workspace = nullptr; invalid(r); }
  { Request r(node); r.value.workspace = address(0x700010); invalid(r); }
  { Request r(node); r.value.workspace = address(0x100000); invalid(r); }
  { Request r(node); r.weights[2] = address(std::numeric_limits<std::uintptr_t>::max() - 127); invalid(r); }
  { Request r(node); r.value.tokens = 2; invalid(r); }
  { Request r(node); state.current = address(0x2000); invalid(r); state.current = activation.expected_context; }
  Request valid(node);
  valid.value.position = 8191;
  valid.weights[1] = valid.weights[0]; // Read-only gamma aliases are permitted.
  forbid_heap = true;
  const auto status = plugin.launch(instance, &valid.value);
  forbid_heap = false;
  check(status == 0 && state.pending, "last valid position/read aliases must enqueue without C++ allocation");
  check(cuStreamSynchronize(valid.value.stream) == 0, "caller completion failed");
  plugin.destroy(instance);
}
void failure_paths_keep_retirement_order() {
  using namespace qwen_qk_test;
  using namespace qwen_qk_fake;
  const auto& plugin = mirage::backends::qwen3_moe_resident::qk_rope_plugin();
  Node node;
  const ResidentNodeDescriptorV1* selected[]{&node.value};
  for (const auto failure : {Api::module_load, Api::function_load}) {
    reset(); state.fail = failure; state.fail_at = 2;
    mirage::backends::qwen3_moe_resident::QkRopeActivationInput activation{state.current, std::make_shared<int>(7)};
    check(!plugin.create(&activation, selected, 1, nullptr) && !state.module_live && !state.pending &&
          state.unloads == (failure == Api::module_load ? 1U : 2U), "partial preload must retire every owned module");
  }
  reset();
  mirage::backends::qwen3_moe_resident::QkRopeActivationInput activation{state.current, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, selected, 1, nullptr);
  check(instance, "failure fixture activation failed");
  state.fail = Api::launch; state.fail_at = 2;
  Request request(node);
  check(plugin.launch(instance, &request.value) == static_cast<int>(KernelStatusV1::launch_failure) &&
        state.pending && state.launches == 1, "failed normal submission must not erase the enqueued helper obligation");
  check(cuStreamSynchronize(request.value.stream) == 0, "caller must drain partial submission");
  plugin.destroy(instance);
  check(!state.module_live && !state.pending, "partial submission retirement failed");
}
void true_batch_and_tail_keep_the_original_dynamic_cubin() {
  using namespace qwen_qk_test;
  using namespace qwen_qk_fake;
  reset();
  const auto& plugin = mirage::backends::qwen3_moe_resident::qk_rope_plugin();
  Node node(8192, 1024);
  check(plugin.validate(&node.value, nullptr), "capacity1024 QK descriptor must be admitted");
  const ResidentNodeDescriptorV1* selected[]{&node.value};
  mirage::backends::qwen3_moe_resident::QkRopeActivationInput activation{state.current, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, selected, 1, nullptr);
  check(instance, "batch QK activation must preload the original cubin once");
  Request request(node);
  request.inputs[0] = address(0x20000000);
  request.outputs = {address(0x30000000), address(0x40000000), address(0x50000000)};
  request.weights = {address(0x60000000), address(0x70000000), address(0x80000000)};
  request.value.workspace = address(0x90000000);
  for (const auto rows : {1024U, 3U, 1U}) {
    request.value.tokens = rows; request.value.position = 8192 - rows;
    const auto before = state.launches;
    forbid_heap = true;
    const auto status = plugin.launch(instance, &request.value);
    forbid_heap = false;
    check(status == 0 && state.launches == before + 2 && state.prepare_rows == rows &&
          state.q_rows == rows * 32 && state.k_rows == rows * 4 && state.device_cursor == 0,
          "one helper and one actual multirow QK launch must cover each batch");
    check(state.grid == (rows == 1024 ? 4608U : rows == 3 ? 14U : 5U), "original dynamic grid differs");
    check(cuStreamSynchronize(request.value.stream) == 0, "batch caller completion failed");
  }
  for (const auto rows : {0U, 1025U}) {
    request.value.tokens = rows;
    const auto before = state.launches;
    check(plugin.launch(instance, &request.value) != 0 && state.launches == before, "invalid actual row span must not enqueue");
  }
  request.value.tokens = 3; request.value.position = 8190;
  check(plugin.launch(instance, &request.value) != 0 && !state.pending, "position+T must fit the complete table");
  plugin.destroy(instance);
}
void caller_owned_device_position_keeps_the_original_qk_abi() {
  using namespace qwen_qk_test;
  using namespace qwen_qk_fake;
  const auto& plugin = mirage::backends::qwen3_moe_resident::qk_rope_plugin();
  check(plugin.supports_device_position, "QK must declare its caller-owned cursor capability");
  for (const std::int64_t capacity : {1, 1024}) {
    reset();
    Node node(8192, capacity);
    const ResidentNodeDescriptorV1* selected[]{&node.value};
    mirage::backends::qwen3_moe_resident::QkRopeActivationInput activation{state.current, std::make_shared<int>(7)};
    auto* instance = plugin.create(&activation, selected, 1, nullptr);
    check(instance, "cursor fixture activation failed");
    Request request(node);
    request.inputs[0] = address(0x20000000);
    request.outputs = {address(0x30000000), address(0x40000000), address(0x50000000)};
    request.weights = {address(0x60000000), address(0x70000000), address(0x80000000)};
    request.value.workspace = address(0x90000000);
    request.value.device_position = address(0xa0000008); // U64 alignment, not unnecessarily 16-byte alignment.
    request.value.position = 0;
    forbid_heap = true;
    const auto status = plugin.launch(instance, &request.value);
    forbid_heap = false;
    check(status == 0 && state.device_cursor == 0xa0000008 && state.position == 0 &&
          state.prepare_rows == 1 && state.q_rows == 32 && state.k_rows == 4 &&
          state.arguments[2] == 0x90000000 && state.launches == 2,
          "helper must borrow cursor while the original eleven-parameter QK still reads position scratch");
    check(cuStreamSynchronize(request.value.stream) == 0, "cursor caller completion failed");
    const auto invalid = [&](const void* cursor) {
      request.value.device_position = cursor;
      const auto attempts = state.launch_attempts;
      check(plugin.launch(instance, &request.value) == static_cast<int>(KernelStatusV1::invalid_launch) &&
            !state.pending && state.launch_attempts == attempts,
            "invalid cursor must fail before helper/QK submission");
    };
    invalid(address(0xa0000001));
    invalid(address(std::numeric_limits<std::uintptr_t>::max() - 7));
    invalid(request.value.workspace);
    invalid(address(0x90000000 + node.value.workspace_bytes - 8));
    for (std::size_t i = 0; i < request.outputs.size(); ++i) {
      invalid(request.outputs[i]);
      invalid(address(reinterpret_cast<std::uintptr_t>(request.outputs[i]) + node.outputs[i].bytes - 8));
    }
    if (capacity == 1024) {
      request.value.tokens = 2;
      invalid(address(0xa0000008));
      request.value.tokens = 1;
    }
    request.value.device_position = request.weights[0]; // All these ports are read-only for this Plugin.
    check(plugin.launch(instance, &request.value) == 0, "read/read cursor alias was unnecessarily rejected");
    check(cuStreamSynchronize(request.value.stream) == 0, "read/read cursor caller completion failed");
    plugin.destroy(instance);
  }
}
}
int main() { caller_owned_device_position_keeps_the_original_qk_abi();
  descriptors(); owned_native_lifetime_and_borrowed_launch(); launch_ranges_and_position_bounds();
  failure_paths_keep_retirement_order(); true_batch_and_tail_keep_the_original_dynamic_cubin();
  std::puts("QK/RoPE host contract checks passed; no CUDA math executed."); }
