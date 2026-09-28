#include "mirage/kernel_plugin.hpp"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

bool validate(const mirage::PackageKernelDescriptor*, const char**) {
  return true;
}

std::int32_t launch_expert(const mirage::ExpertLaunch*) { return 0; }
std::int32_t launch_router(const mirage::RouterLaunch*) { return 0; }

bool validate_resident(const mirage::ResidentNodeDescriptorV1* descriptor,
                       const char** reason) {
  if (descriptor == nullptr || descriptor->kernel_id == nullptr ||
      descriptor->target_sm == nullptr || descriptor->workspace_alignment == 0) {
    if (reason != nullptr) *reason = "invalid resident descriptor";
    return false;
  }
  return true;
}

void* create_resident(const void* input,
                      const mirage::ResidentNodeDescriptorV1* const*,
                      std::size_t, const char**) {
  return new int(input == nullptr ? 0 : *static_cast<const int*>(input));
}

void destroy_resident(void* input) { delete static_cast<int*>(input); }

std::int32_t launch_resident(void*, const mirage::ResidentLaunchV1* launch) {
  return launch == nullptr
             ? static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch)
             : static_cast<std::int32_t>(mirage::KernelStatusV1::success);
}

bool validate_routed_package(const mirage::PackageKernelDescriptor*,
                             const char**) {
  return true;
}

void* create_routed(const void*, const mirage::PackageKernelDescriptor*, const char**) {
  static int context = 0;
  return &context;
}

void destroy_routed(void*) {}

bool validate_routed_node(void*, const mirage::ResidentNodeDescriptorV1*,
                          const mirage::RoutedDomainDescriptorV1*,
                          const char**) {
  return true;
}

std::int32_t launch_routed(void*, const mirage::RoutedExpertLaunchV1* launch) {
  return launch == nullptr
             ? static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch)
             : static_cast<std::int32_t>(mirage::KernelStatusV1::success);
}

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void require_throws(Function&& function, const char* message) {
  try {
    function();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(message);
}

void test_owned_activation_input() {
  std::weak_ptr<const void> observed;
  std::shared_ptr<const void> retained;
  {
    mirage::KernelRegistry registry;
    auto input = std::make_shared<const int>(17);
    observed = input;
    const std::array<const char*, 1> ids{"fixture.bound.resident"};
    const mirage::ResidentKernelPluginV1 plugin{
        mirage::kernel_plugin_abi_v1, "fixture.bound", ids.data(), ids.size(),
        validate_resident, create_resident, destroy_resident, launch_resident};
    registry.register_resident_plugin(plugin, input);
    input.reset();
    const auto* binding = registry.find_resident(ids[0]);
    require(binding != nullptr && !observed.expired(),
            "Registry dropped immutable native activation input");
    retained = binding->activation_input;
  }
  require(!observed.expired() && *static_cast<const int*>(retained.get()) == 17,
          "Selected activation input cannot outlive Registry");
  retained.reset();
  require(observed.expired(), "Activation input leaked after its last owner");
}

void test_rejects_unowned_activation_input() {
  mirage::KernelRegistry registry;
  int value = 17;
  const std::shared_ptr<const void> borrowed(std::shared_ptr<const void>{}, &value);
  const std::array<const char*, 1> resident_ids{"fixture.borrowed.resident"};
  const mirage::ResidentKernelPluginV1 resident{
      mirage::kernel_plugin_abi_v1, "fixture.borrowed", resident_ids.data(), 1,
      validate_resident, create_resident, destroy_resident, launch_resident};
  const std::array<const char*, 1> routed_ids{"fixture.borrowed.routed"};
  const mirage::RoutedExpertKernelPluginV1 routed{
      mirage::kernel_plugin_abi_v1, "fixture.borrowed.expert", routed_ids.data(), 1,
      validate_routed_package, create_routed, destroy_routed,
      validate_routed_node, launch_routed};
  require_throws([&] { registry.register_resident_plugin(resident, borrowed); },
                 "Resident activation accepted an alias without ownership");
  require_throws([&] { registry.register_routed_expert_plugin(routed, borrowed); },
                 "Routed activation accepted an alias without ownership");
  require(registry.resident_size() == 0 && registry.routed_expert_size() == 0,
          "Rejected activation input published a partial Registry binding");
  registry.register_resident_plugin(resident);
  registry.register_routed_expert_plugin(routed);
}

}  // namespace

int main() {
  try {
    test_owned_activation_input();
    test_rejects_unowned_activation_input();
    const mirage::KernelPluginV1 first{
        mirage::kernel_plugin_abi_v1, "synthetic-fp8-adapter",
        "fixture.expert.fp8", "fixture.kernel.router", validate, validate,
        launch_expert, launch_router};
    const mirage::KernelPluginV1 second{
        mirage::kernel_plugin_abi_v1, "synthetic-bf16-adapter",
        "fixture.expert.bf16", nullptr, validate, nullptr, launch_expert,
        nullptr};
    mirage::KernelRegistry registry;
    registry.register_plugin(first);
    registry.register_plugin(second);
    require(registry.size() == 2, "Registry lost a plugin");
    const auto* found_expert = registry.find_expert("fixture.expert.fp8");
    require(found_expert != nullptr && found_expert != &first &&
                found_expert->launch_expert == launch_expert,
            "Expert kernel lookup or ownership failed");
    const auto* found_router = registry.find_router("fixture.kernel.router");
    require(found_router != nullptr && found_router != &second &&
                found_router->launch_router == launch_router,
            "Router kernel lookup or ownership failed");
    require(registry.find_expert("missing") == nullptr,
            "Unknown Expert kernel did not fail closed");

    const auto* found_bf16 = registry.find_expert("fixture.expert.bf16");
    require(found_bf16 != nullptr && found_bf16 != found_expert,
            "Opaque FP8/BF16 Expert IDs selected the same plugin");

    std::string resident_plugin_id = "fixture-synthetic-resident";
    std::string resident_first_id = "fixture.kernel.embed";
    std::string resident_second_id = "fixture.kernel.norm";
    std::string resident_third_id = "fixture.kernel.logits_node";
    std::string resident_fourth_id = "fixture.kernel.argmax";
    const std::array<const char*, 4> resident_ids{
        resident_first_id.c_str(), resident_second_id.c_str(),
        resident_third_id.c_str(), resident_fourth_id.c_str()};
    const mirage::ResidentKernelPluginV1 resident{
        mirage::kernel_plugin_abi_v1,
        resident_plugin_id.c_str(),
        resident_ids.data(),
        resident_ids.size(),
        validate_resident,
        create_resident,
        destroy_resident,
        launch_resident,
    };
    registry.register_resident_plugin(resident);
    resident_plugin_id.assign("destroyed-plugin-name");
    resident_first_id.assign("destroyed-first-kernel");
    resident_second_id.assign("destroyed-second-kernel");
    resident_third_id.assign("destroyed-third-kernel");
    resident_fourth_id.assign("destroyed-fourth-kernel");
    require(registry.resident_size() == 1,
            "Registry lost a Resident plugin");
    const auto* found_resident = registry.find_resident("fixture.kernel.embed");
    require(found_resident != nullptr && &found_resident->plugin != &resident &&
                found_resident->plugin.launch == launch_resident &&
                std::string_view(found_resident->plugin.plugin_id) ==
                    "fixture-synthetic-resident",
            "Resident kernel lookup or ownership failed");
    require(registry.find_resident("fixture.kernel.norm") == found_resident,
            "Multi-kernel Resident plugin lookup failed");
    require(registry.find_resident("missing") == nullptr,
            "Unknown Resident kernel did not fail closed");

    std::string routed_plugin_id = "fixture-synthetic-routed";
    std::string routed_kernel_id = "fixture.kernel.routed";
    const std::array<const char*, 1> routed_ids{routed_kernel_id.c_str()};
    const mirage::RoutedExpertKernelPluginV1 routed{
        mirage::kernel_plugin_abi_v1,
        routed_plugin_id.c_str(),
        routed_ids.data(),
        routed_ids.size(),
        validate_routed_package,
        create_routed,
        destroy_routed,
        validate_routed_node,
        launch_routed,
    };
    registry.register_routed_expert_plugin(routed);
    routed_plugin_id.assign("destroyed-routed-plugin");
    routed_kernel_id.assign("destroyed-routed-kernel");
    const auto* found_routed =
        registry.find_routed_expert("fixture.kernel.routed");
    require(registry.routed_expert_size() == 1 && found_routed != nullptr &&
                &found_routed->plugin != &routed &&
                std::string_view(found_routed->plugin.plugin_id) ==
                    "fixture-synthetic-routed" &&
                found_routed->plugin.launch == launch_routed,
            "Routed Expert registry ownership/lookup failed");
    require(registry.find_routed_expert("missing") == nullptr,
            "Unknown Routed Expert kernel did not fail closed");
    const mirage::ResidentNodeDescriptorV1 node{
        "fixture.norm",
        "fixture.kernel.norm",
        "sm_121",
        64,
        64,
        nullptr,
        0,
        nullptr,
        0,
        nullptr,
        0,
        nullptr,
        0,
    };
    const char* reason = nullptr;
    require(found_resident->plugin.validate(&node, &reason),
            "Resident descriptor validation failed");
    require(found_resident->plugin.launch(nullptr, nullptr) ==
                static_cast<std::int32_t>(
                    mirage::KernelStatusV1::invalid_launch),
            "Resident launch error code contract differs");

    const mirage::KernelPluginV1 duplicate{
        mirage::kernel_plugin_abi_v1, "duplicate", "fixture.expert.fp8", nullptr,
        validate, nullptr, launch_expert, nullptr};
    require_throws([&] { registry.register_plugin(duplicate); },
                   "Duplicate kernel ID was accepted");
    const std::array<const char*, 1> duplicate_resident_ids{
        "fixture.kernel.norm"};
    const mirage::ResidentKernelPluginV1 duplicate_resident{
        mirage::kernel_plugin_abi_v1,
        "other-resident-plugin",
        duplicate_resident_ids.data(),
        duplicate_resident_ids.size(),
        validate_resident,
        create_resident,
        destroy_resident,
        launch_resident,
    };
    require_throws(
        [&] { registry.register_resident_plugin(duplicate_resident); },
        "Duplicate Resident kernel ID was accepted");
    const mirage::ResidentKernelPluginV1 empty_resident{
        mirage::kernel_plugin_abi_v1, "empty", nullptr, 0,
        validate_resident, create_resident, destroy_resident, launch_resident};
    require_throws([&] { registry.register_resident_plugin(empty_resident); },
                   "Empty Resident plugin was accepted");
    const std::array<const char*, 1> conflicting_routed_ids{
        "fixture.expert.fp8"};
    const mirage::RoutedExpertKernelPluginV1 conflicting_routed{
        mirage::kernel_plugin_abi_v1,
        "conflicting-routed",
        conflicting_routed_ids.data(),
        conflicting_routed_ids.size(),
        validate_routed_package,
        create_routed,
        destroy_routed,
        validate_routed_node,
        launch_routed,
    };
    require_throws(
        [&] { registry.register_routed_expert_plugin(conflicting_routed); },
        "Routed and legacy Expert kernel IDs were allowed to collide");
    std::cout << "mirage_kernel_plugin_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_kernel_plugin_test: FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
