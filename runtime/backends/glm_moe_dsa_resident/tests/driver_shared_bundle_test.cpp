#include "mirage/backends/glm_moe_dsa_resident/driver_shared_bundle.hpp"
#include "mirage/backends/glm_moe_dsa_resident/shared_plugin.hpp"
#include "driver_test_support.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

namespace b = mirage::backends::glm_moe_dsa_resident;
using mirage::KernelStatusV1;
using mirage::ScalarType;

namespace {

void require(bool value, const char* message) {
  if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }

struct Fixture final {
  mirage::RuntimeTensorDescriptorV1 inputs[2]{
      {"hidden", 12288, ScalarType::bf16, 2, {1,6144,0,0}, {6144,1,0,0}},
      {"routed", 12288, ScalarType::bf16, 2, {1,6144,0,0}, {6144,1,0,0}}};
  mirage::RuntimeTensorDescriptorV1 outputs[1]{
      {"output", 12288, ScalarType::bf16, 2, {1,6144,0,0}, {6144,1,0,0}}};
  mirage::ResidentOperandDescriptorV1 operands[4]{
      {"w13",0,25165824,ScalarType::fp8_e4m3,2,{4096,6144,0,0},{6144,1,0,0}},
      {"s13",0,196608,ScalarType::int32,2,{4096,12,0,0},{1,4096,0,0}},
      {"w2",0,12582912,ScalarType::fp8_e4m3,2,{6144,2048,0,0},{2048,1,0,0}},
      {"s2",0,98304,ScalarType::int32,2,{6144,4,0,0},{1,6144,0,0}}};
  mirage::ResidentNodeDescriptorV1 node{"shared", b::shared_expert_kernel_id,
      b::target_sm, 16896, 256, inputs, 2, outputs, 1, nullptr, 0, operands, 4};
  const void* in[2]{address(0x100000),address(0x200000)};
  void* out[1]{address(0x300000)};
  const void* weights[4]{address(0x10000000),address(0x20000000),
                        address(0x30000000),address(0x40000000)};
  mirage::ResidentLaunchV1 launch{&node,in,out,nullptr,weights,address(0x50000000),
                                 1,0,0,address(0x60000000)};
};

auto activate() { return b::DriverSharedExpertM1Bundle::activate({"/explicit/w13", "/explicit/w2"}); }

template <typename Callable>
void rejects(Callable callable, const char* message) {
  bool rejected = false;
  try { callable(); } catch (const std::exception&) { rejected = true; }
  require(rejected, message);
  require(shared_test::state().children == 0, "activation failure leaked a child");
  require(shared_test::state().loaded_modules == shared_test::state().unloaded_modules,
          "activation failure leaked glue module");
}

void test_activation_and_direct_operands() {
  shared_test::reset(); Fixture f;
  auto owner = activate(); auto& s = shared_test::state();
  require(s.children == 2 && s.loaded_modules == 1, "activation owns two projections and shared-only glue");
  require(s.activated_paths == std::vector<std::string>{"/explicit/w13","/explicit/w2"},
          "activation must use explicit child paths");
  const int reads = s.file_reads; const int loads = s.load_attempts;
  require(owner->launch(f.launch) == KernelStatusV1::success, "valid launch failed");
  require(s.launches.size() == 5 && s.projections.size() == 2, "expected five ordered primitives");
  const char* order[]{"quantize", "w13", "swiglu", "w2", "add"};
  for (std::size_t i=0; i<5; ++i) {
    require(s.launches[i].role == order[i], "primitive order differs");
    require(s.launches[i].stream == f.launch.stream, "hidden default stream");
  }
  require(s.launches[0].blocks == 3 && s.launches[2].blocks == 1 && s.launches[4].blocks == 24,
          "shared fixed launch geometry differs");
  require(s.projections[0].weight_fp8 == 0x10000000 && s.projections[0].weight_scale_i32 == 0x20000000 &&
          s.projections[1].weight_fp8 == 0x30000000 && s.projections[1].weight_scale_i32 == 0x40000000,
          "projection must not synthesize an Expert Block");
  require(s.projections[0].input_scale_i32_bytes == 192 && s.projections[1].input_scale_i32_bytes == 64,
          "TMA scale padding must be retained");
  require(s.file_reads == reads && s.load_attempts == loads, "launch performed setup or file access");
  owner.reset();
  require(s.children == 0 && s.loaded_modules == s.unloaded_modules, "destruction leaked activation");
}

void test_activation_failures() {
  shared_test::reset();
  rejects([] { static_cast<void>(b::DriverSharedExpertM1Bundle::activate({})); }, "empty roots accepted");
  require(shared_test::state().init_calls == 0, "bad paths touched CUDA");
  shared_test::reset(); shared_test::state().bad_child = true;
  rejects([] { static_cast<void>(activate()); }, "swapped projection accepted");
  require(shared_test::state().init_calls == 0, "bad child preflight touched CUDA");
  shared_test::reset(); shared_test::state().context = nullptr;
  rejects([] { static_cast<void>(activate()); }, "missing current context accepted");
  shared_test::reset(); shared_test::state().minor = 0;
  rejects([] { static_cast<void>(activate()); }, "wrong device accepted");
  shared_test::reset(); shared_test::state().driver = 12090;
  rejects([] { static_cast<void>(activate()); }, "old driver accepted");
  shared_test::reset(); shared_test::state().fail_second_child = true;
  rejects([] { static_cast<void>(activate()); }, "second child failure ignored");
  shared_test::reset(); shared_test::state().fail_load_at = 1;
  rejects([] { static_cast<void>(activate()); }, "glue load failure ignored");
  for (int function=1; function<=3; ++function) {
    shared_test::reset(); shared_test::state().fail_function_at = function;
    rejects([] { static_cast<void>(activate()); }, "symbol lookup failure ignored");
  }
}

void test_each_failure_stops_downstream() {
  for (int stage=1; stage<=5; ++stage) {
    shared_test::reset(); Fixture f; auto owner = activate();
    shared_test::state().fail_launch_at = stage;
    require(owner->launch(f.launch) == KernelStatusV1::launch_failure, "launch failure did not propagate");
    require(shared_test::state().launches.size() == static_cast<std::size_t>(stage),
            "downstream launch continued after failure");
  }
}

void test_invalid_requests_and_context_isolation() {
  shared_test::reset(); Fixture f; auto first = activate(); auto& s = shared_test::state();
  f.out[0] = address(0x300002);
  require(first->launch(f.launch) == KernelStatusV1::invalid_launch, "TMA output alignment not enforced");
  f.out[0] = address(0x300000);
  auto q = b::QuantizeRequest{0x100000,12288,0x200000,6144,0x300000,191,f.launch.stream};
  require(first->quantize_hidden(q) == KernelStatusV1::invalid_launch, "logical-only scales accepted");
  q.output_scale_i32_bytes=192; q.output_fp8=q.input;
  require(first->quantize_hidden(q) == KernelStatusV1::invalid_launch, "quantizer alias accepted");
  q.output_fp8=0x200000; q.input=std::numeric_limits<std::uintptr_t>::max()-15;
  require(first->quantize_hidden(q) == KernelStatusV1::invalid_launch, "address overflow accepted");
  const auto swiglu = b::QuantizeRequest{0x100000,8192,0x200000,2048,0x300000,64,f.launch.stream};
  require(first->swiglu_quantize_capture(swiglu,0,4096) == KernelStatusV1::invalid_launch,
          "null diagnostic with nonzero capacity accepted");
  require(first->swiglu_quantize_capture(swiglu,0x400000,4095) == KernelStatusV1::invalid_launch,
          "short diagnostic accepted");
  require(first->swiglu_quantize_capture(swiglu,0x100000,4096) == KernelStatusV1::invalid_launch,
          "diagnostic alias accepted");
  require(first->swiglu_quantize_capture(swiglu,0x400001,4096) == KernelStatusV1::invalid_launch,
          "misaligned diagnostic accepted");
  require(first->swiglu_quantize_capture(swiglu,std::numeric_limits<std::uintptr_t>::max()-1,4096) ==
              KernelStatusV1::invalid_launch, "diagnostic address overflow accepted");
  require(s.launches.empty(), "invalid launch crossed CUDA seam");
  s.context=address(0x7000); auto second=activate();
  require(first->launch(f.launch) == KernelStatusV1::launch_failure, "foreign context accepted");
  require(s.launches.empty(), "foreign context enqueued work");
  require(second->launch(f.launch) == KernelStatusV1::success, "independent activation failed");
  first.reset();
  require(s.context == address(0x7000), "destructor changed caller context");
}

void test_failed_context_entry_does_not_unload_in_foreign_context() {
  shared_test::reset();
  auto owner = activate();
  auto& s = shared_test::state();
  s.context = address(0x7000);
  s.fail_context_push = true;
  owner.reset();
  require(s.unloaded_modules == 0 && s.context == address(0x7000),
          "failed context entry must defer native cleanup to context teardown");
  require(s.children == 0, "failed context entry retained child host owners");
}

void test_shared_plugin_owns_one_driver_and_context_for_selected_nodes() {
  shared_test::reset(); Fixture f;
  auto context_owner = std::make_shared<int>(1);
  std::weak_ptr<int> retained_context = context_owner;
  b::SharedExpertActivationInput input{
      {"/explicit/w13", "/explicit/w2"}, address(0x1000),
      std::shared_ptr<const void>(context_owner, nullptr)};
  const mirage::ResidentNodeDescriptorV1* selected[]{&f.node, &f.node};
  const auto& plugin = b::shared_expert_plugin();
  const char* reason = "stale reason";
  require(plugin.kernel_count == 1 &&
              std::string(plugin.kernel_ids[0]) == b::shared_expert_kernel_id &&
              plugin.validate(&f.node, &reason),
          "Shared Plugin must advertise and validate only its native operation");
  auto& s = shared_test::state();
  for (const auto& unowned : {
           std::shared_ptr<const void>{},
           std::shared_ptr<const void>(std::shared_ptr<const void>{}, address(0x1000))}) {
    const b::SharedExpertActivationInput invalid{
        input.bundle_paths, input.expected_context, unowned};
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> rejected(
        plugin.create(&invalid, selected, 2, &reason), plugin.destroy);
    require(rejected == nullptr && reason != nullptr && s.file_reads == 0 &&
                s.init_calls == 0 && s.loaded_modules == 0,
            "Shared context owner must retain a control block before native activation");
  }
  s.context = address(0x7000);
  require(plugin.create(&input, selected, 2, &reason) == nullptr &&
              reason != nullptr && s.file_reads == 0 && s.loaded_modules == 0,
          "Shared Plugin must reject a foreign context before native activation");
  s.context = input.expected_context;
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
      plugin.create(&input, selected, 2, &reason), plugin.destroy);
  require(instance != nullptr && reason == nullptr && s.children == 2 &&
              s.loaded_modules == 1,
          "Shared Plugin must load one Driver for all selected nodes");
  context_owner.reset(); input.context_owner.reset();
  require(!retained_context.expired(), "Shared Plugin borrowed its context owner");
  const auto reads = s.file_reads; const auto loads = s.load_attempts;
  s.context = address(0x7000);
  require(plugin.launch(instance.get(), &f.launch) ==
              static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
              s.launches.empty() && s.context == address(0x7000),
          "Shared Plugin must not submit or migrate a foreign-context launch");
  s.context = input.expected_context;
  require(plugin.launch(instance.get(), &f.launch) ==
              static_cast<std::int32_t>(KernelStatusV1::success),
          "Shared Plugin did not execute through the native Driver");
  require(s.context == input.expected_context, "Shared Plugin changed the caller context");
  require(s.file_reads == reads && s.load_attempts == loads,
          "Shared Plugin launch loaded modules or read files");
  s.context = address(0x7000);
  instance.reset();
  require(retained_context.expired() && s.children == 0 &&
              s.loaded_modules == s.unloaded_modules && s.context == address(0x7000),
          "Shared Plugin did not release native resources and context owner");
}

struct SharedObservation final {
  bool accept{true};
  mutable std::size_t calls{};
  mutable bool actual_w2_result{};
};

bool observe_shared(const void* opaque, const void* shared, const std::size_t bytes,
                    void* stream) noexcept {
  const auto& observation = *static_cast<const SharedObservation*>(opaque);
  ++observation.calls;
  const auto& submitted = shared_test::state().launches;
  observation.actual_w2_result = shared == address(0x300000) && bytes == 12288 &&
      stream == address(0x60000000) && submitted.size() == 4 &&
      submitted.back().role == "w2";
  return observation.accept;
}

void test_shared_plugin_taps_the_actual_w2_result_before_add() {
  for (const bool accept : {true, false}) {
    shared_test::reset(); Fixture f;
    auto observer_owner = std::make_shared<std::pair<int, SharedObservation>>();
    auto observer = std::shared_ptr<SharedObservation>(
        observer_owner, &observer_owner->second);
    observer_owner.reset();
    observer->accept = accept;
    const auto* observation = observer.get();
    std::weak_ptr<SharedObservation> retained_observer = observer;
    b::SharedExpertActivationInput input{
        {"/explicit/w13", "/explicit/w2"}, address(0x1000), std::make_shared<int>(1),
        &observe_shared, observer};
    const mirage::ResidentNodeDescriptorV1* selected[]{&f.node};
    const auto& plugin = b::shared_expert_plugin();
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
        plugin.create(&input, selected, 1, nullptr), plugin.destroy);
    require(instance != nullptr, "Shared observation activation failed");
    observer.reset(); input.observer_owner.reset();
    require(!retained_observer.expired(), "Shared observation owner was borrowed");
    const auto status = plugin.launch(instance.get(), &f.launch);
    require(observation->calls == 1 && observation->actual_w2_result,
            "Shared observation must see the actual w2 pointer before addition");
    require(status == static_cast<std::int32_t>(
                accept ? KernelStatusV1::success : KernelStatusV1::launch_failure) &&
                shared_test::state().launches.size() == (accept ? 5U : 4U),
            "failed Shared observation must prevent downstream addition");
    instance.reset();
    require(retained_observer.expired(), "Shared observation owner leaked");
  }
}

void test_shared_plugin_rejects_incomplete_observer_ownership() {
  auto observer = std::make_shared<SharedObservation>();
  const std::shared_ptr<const void> borrowed_only(
      std::shared_ptr<const void>{}, observer.get());
  const std::shared_ptr<const void> missing_state(observer, nullptr);
  const std::pair<bool, std::shared_ptr<const void>> cases[]{
      {true, {}}, {false, observer},
      {true, borrowed_only}, {false, borrowed_only},
      {true, missing_state}, {false, missing_state}};
  for (const auto& [has_callback, observer_owner] : cases) {
    shared_test::reset(); Fixture f;
    b::SharedExpertActivationInput input{
        {"/explicit/w13", "/explicit/w2"}, address(0x1000), std::make_shared<int>(1),
        has_callback ? &observe_shared : nullptr, observer_owner};
    const mirage::ResidentNodeDescriptorV1* selected[]{&f.node};
    const auto& plugin = b::shared_expert_plugin();
    const char* reason = nullptr;
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
        plugin.create(&input, selected, 1, &reason), plugin.destroy);
    const auto& s = shared_test::state();
    require(instance == nullptr && reason != nullptr && s.file_reads == 0 &&
                s.init_calls == 0 && s.loaded_modules == 0,
            "incomplete Shared observer ownership must fail before native activation");
  }
}

void test_shared_plugin_observer_does_not_hide_native_failures() {
  for (int stage = 1; stage <= 5; ++stage) {
    shared_test::reset(); Fixture f;
    auto observer = std::make_shared<SharedObservation>();
    b::SharedExpertActivationInput input{
        {"/explicit/w13", "/explicit/w2"}, address(0x1000), std::make_shared<int>(1),
        &observe_shared, observer};
    const mirage::ResidentNodeDescriptorV1* selected[]{&f.node};
    const auto& plugin = b::shared_expert_plugin();
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
        plugin.create(&input, selected, 1, nullptr), plugin.destroy);
    require(instance != nullptr, "Shared observation failure fixture did not activate");
    auto& s = shared_test::state();
    s.fail_launch_at = stage;
    require(plugin.launch(instance.get(), &f.launch) ==
                static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
                s.launches.size() == static_cast<std::size_t>(stage),
            "Shared observation hid a native failure or allowed downstream work");
    require(observer->calls == (stage == 5 ? 1U : 0U),
            "Shared observation must run only after a successful w2 enqueue");
  }
}

void test_shared_plugin_observer_context_and_destruction_order() {
  shared_test::reset(); Fixture f;
  auto& s = shared_test::state();
  bool observer_destroyed = false;
  bool context_destroyed = false;
  auto context_owner = std::shared_ptr<int>(new int(1), [&](int* value) {
    require(observer_destroyed, "context owner retired before observer owner");
    context_destroyed = true;
    delete value;
  });
  auto observer = std::shared_ptr<SharedObservation>(new SharedObservation,
      [&](SharedObservation* value) {
        require(s.children == 0 && s.loaded_modules == s.unloaded_modules &&
                    !context_destroyed,
                "observer owner retired before native resources or after context");
        observer_destroyed = true;
        delete value;
      });
  const auto* observation = observer.get();
  b::SharedExpertActivationInput input{
      {"/explicit/w13", "/explicit/w2"}, address(0x1000),
      std::shared_ptr<const void>(context_owner, address(0x1000)),
      &observe_shared, observer};
  const mirage::ResidentNodeDescriptorV1* selected[]{&f.node};
  const auto& plugin = b::shared_expert_plugin();
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
      plugin.create(&input, selected, 1, nullptr), plugin.destroy);
  require(instance != nullptr, "Shared observation lifecycle fixture did not activate");
  observer.reset(); input.observer_owner.reset();
  context_owner.reset(); input.context_owner.reset();
  s.context = address(0x7000);
  require(plugin.launch(instance.get(), &f.launch) ==
              static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
              s.launches.empty() && observation->calls == 0 &&
              s.context == address(0x7000),
          "foreign context must not submit, observe, or migrate a Shared launch");
  instance.reset();
  require(observer_destroyed && context_destroyed && s.context == address(0x7000),
          "Shared observation owners leaked or destroy changed the caller context");
  plugin.destroy(nullptr);
}

void test_shared_plugin_failed_activation_releases_observer_owner() {
  shared_test::reset(); Fixture f;
  auto observer = std::make_shared<SharedObservation>();
  auto context_owner = std::make_shared<int>(1);
  std::weak_ptr<SharedObservation> retained_observer = observer;
  std::weak_ptr<int> retained_context = context_owner;
  b::SharedExpertActivationInput input{
      {"/explicit/w13", "/explicit/w2"}, address(0x1000), context_owner,
      &observe_shared, observer};
  const mirage::ResidentNodeDescriptorV1* selected[]{&f.node};
  const auto& plugin = b::shared_expert_plugin();
  auto& s = shared_test::state();
  s.fail_function_at = 3;
  const char* reason = nullptr;
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
      plugin.create(&input, selected, 1, &reason), plugin.destroy);
  require(instance == nullptr && reason != nullptr && s.children == 0 &&
              s.loaded_modules == s.unloaded_modules && observer->calls == 0,
          "Shared activation failure leaked native resources or invoked observation");
  observer.reset(); input.observer_owner.reset();
  context_owner.reset(); input.context_owner.reset();
  require(retained_observer.expired() && retained_context.expired(),
          "Shared activation failure retained observation or context ownership");
}

}  // namespace

int main() {
  test_activation_and_direct_operands(); test_activation_failures();
  test_each_failure_stops_downstream(); test_invalid_requests_and_context_isolation();
  test_failed_context_entry_does_not_unload_in_foreign_context();
  test_shared_plugin_owns_one_driver_and_context_for_selected_nodes();
  test_shared_plugin_taps_the_actual_w2_result_before_add();
  test_shared_plugin_rejects_incomplete_observer_ownership();
  test_shared_plugin_observer_does_not_hide_native_failures();
  test_shared_plugin_observer_context_and_destruction_order();
  test_shared_plugin_failed_activation_releases_observer_owner();
  std::cout << "shared Driver host/failure tests passed (no CUDA execution)\n";
}
