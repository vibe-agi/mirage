#include "mirage/kernel_plugin.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace mirage {
namespace {

bool present(const char* value) { return value != nullptr && value[0] != '\0'; }

}  // namespace

void KernelRegistry::register_plugin(const KernelPluginV1& plugin) {
  if (plugin.abi_version != kernel_plugin_abi_v1) {
    throw std::invalid_argument("Kernel plugin ABI version is unsupported");
  }
  if (!present(plugin.plugin_id)) {
    throw std::invalid_argument("Kernel plugin ID must not be empty");
  }
  const auto has_expert = present(plugin.expert_kernel_id);
  const auto has_router = present(plugin.router_kernel_id);
  if (!has_expert && !has_router) {
    throw std::invalid_argument("Kernel plugin exposes no kernels");
  }
  if (has_expert != (plugin.validate_expert != nullptr &&
                     plugin.launch_expert != nullptr)) {
    throw std::invalid_argument("Expert kernel functions are incomplete");
  }
  if (has_router !=
      (plugin.validate_router != nullptr && plugin.launch_router != nullptr)) {
    throw std::invalid_argument("Router kernel functions are incomplete");
  }
  for (const auto& owned : plugins_) {
    const auto& existing = owned->descriptor;
    if (std::string_view(existing.plugin_id) == plugin.plugin_id) {
      throw std::invalid_argument("Kernel plugin ID is already registered");
    }
    if (has_expert && present(existing.expert_kernel_id) &&
        std::string_view(existing.expert_kernel_id) == plugin.expert_kernel_id) {
      throw std::invalid_argument("Expert kernel ID is already registered");
    }
    if (has_router && present(existing.router_kernel_id) &&
        std::string_view(existing.router_kernel_id) == plugin.router_kernel_id) {
      throw std::invalid_argument("Router kernel ID is already registered");
    }
  }
  for (const auto& owned : resident_plugins_) {
    if (owned->plugin_id == plugin.plugin_id) {
      throw std::invalid_argument("Kernel plugin ID is already registered");
    }
  }
  for (const auto& owned : routed_expert_plugins_) {
    if (owned->plugin_id == plugin.plugin_id) {
      throw std::invalid_argument("Kernel plugin ID is already registered");
    }
    if (has_expert) {
      for (const auto& identifier : owned->kernel_ids) {
        if (identifier == plugin.expert_kernel_id) {
          throw std::invalid_argument("Expert kernel ID is already registered");
        }
      }
    }
  }
  auto owned = std::make_unique<OwnedPlugin>();
  owned->plugin_id = plugin.plugin_id;
  if (has_expert) owned->expert_kernel_id = plugin.expert_kernel_id;
  if (has_router) owned->router_kernel_id = plugin.router_kernel_id;
  owned->descriptor = plugin;
  owned->descriptor.plugin_id = owned->plugin_id.c_str();
  owned->descriptor.expert_kernel_id =
      has_expert ? owned->expert_kernel_id.c_str() : nullptr;
  owned->descriptor.router_kernel_id =
      has_router ? owned->router_kernel_id.c_str() : nullptr;
  plugins_.push_back(std::move(owned));
}

void KernelRegistry::register_resident_plugin(
    const ResidentKernelPluginV1& plugin,
    std::shared_ptr<const void> activation_input) {
  if (activation_input != nullptr && activation_input.use_count() == 0) {
    throw std::invalid_argument("Resident activation input has no retained owner");
  }
  if (plugin.abi_version != kernel_plugin_abi_v1) {
    throw std::invalid_argument("Resident kernel plugin ABI is unsupported");
  }
  if (!present(plugin.plugin_id)) {
    throw std::invalid_argument("Resident kernel plugin ID must not be empty");
  }
  if (plugin.kernel_ids == nullptr || plugin.kernel_count == 0) {
    throw std::invalid_argument("Resident kernel plugin exposes no kernels");
  }
  if (plugin.validate == nullptr || plugin.create == nullptr ||
      plugin.destroy == nullptr || plugin.launch == nullptr) {
    throw std::invalid_argument("Resident kernel plugin functions are incomplete");
  }
  for (const auto& existing : resident_plugins_) {
    if (existing->plugin_id == plugin.plugin_id) {
      throw std::invalid_argument(
          "Resident kernel plugin ID is already registered");
    }
  }
  for (const auto& existing : plugins_) {
    if (existing->plugin_id == plugin.plugin_id) {
      throw std::invalid_argument(
          "Resident kernel plugin ID is already registered");
    }
  }
  for (const auto& existing : routed_expert_plugins_) {
    if (existing->plugin_id == plugin.plugin_id) {
      throw std::invalid_argument(
          "Resident kernel plugin ID is already registered");
    }
  }

  auto owned = std::make_unique<OwnedResidentPlugin>();
  owned->plugin_id = plugin.plugin_id;
  owned->kernel_ids.reserve(plugin.kernel_count);
  for (std::size_t index = 0; index < plugin.kernel_count; ++index) {
    if (!present(plugin.kernel_ids[index])) {
      throw std::invalid_argument("Resident kernel ID must not be empty");
    }
    const std::string_view candidate(plugin.kernel_ids[index]);
    for (const auto& identifier : owned->kernel_ids) {
      if (identifier == candidate) {
        throw std::invalid_argument(
            "Resident kernel ID is repeated within a plugin");
      }
    }
    for (const auto& existing : resident_plugins_) {
      for (const auto& identifier : existing->kernel_ids) {
        if (identifier == candidate) {
          throw std::invalid_argument(
              "Resident kernel ID is already registered");
        }
      }
    }
    owned->kernel_ids.emplace_back(candidate);
  }
  owned->kernel_id_views.reserve(owned->kernel_ids.size());
  for (const auto& identifier : owned->kernel_ids) {
    owned->kernel_id_views.push_back(identifier.c_str());
  }
  owned->binding.plugin = plugin;
  owned->binding.plugin.plugin_id = owned->plugin_id.c_str();
  owned->binding.plugin.kernel_ids = owned->kernel_id_views.data();
  owned->binding.activation_input = std::move(activation_input);
  resident_plugins_.push_back(std::move(owned));
}

void KernelRegistry::register_routed_expert_plugin(
    const RoutedExpertKernelPluginV1& plugin,
    std::shared_ptr<const void> activation_input) {
  if (activation_input != nullptr && activation_input.use_count() == 0) {
    throw std::invalid_argument("Routed activation input has no retained owner");
  }
  if (plugin.abi_version != kernel_plugin_abi_v1) {
    throw std::invalid_argument("Routed Expert plugin ABI is unsupported");
  }
  if (!present(plugin.plugin_id)) {
    throw std::invalid_argument("Routed Expert plugin ID must not be empty");
  }
  if (plugin.kernel_ids == nullptr || plugin.kernel_count == 0) {
    throw std::invalid_argument("Routed Expert plugin exposes no kernels");
  }
  if (plugin.validate_package == nullptr || plugin.create == nullptr ||
      plugin.destroy == nullptr || plugin.validate_node == nullptr ||
      plugin.launch == nullptr) {
    throw std::invalid_argument(
        "Routed Expert plugin functions are incomplete");
  }
  const auto& resident = plugin.resident;
  const bool any_resident = resident.allocation_bound || resident.create || resident.destroy || resident.launch;
  if (any_resident && (!resident.allocation_bound || !resident.create || !resident.destroy || !resident.launch)) {
    throw std::invalid_argument("Resident routed extension is incomplete");
  }
  for (const auto& existing : plugins_) {
    if (existing->plugin_id == plugin.plugin_id) {
      throw std::invalid_argument(
          "Routed Expert plugin ID is already registered");
    }
  }
  for (const auto& existing : resident_plugins_) {
    if (existing->plugin_id == plugin.plugin_id) {
      throw std::invalid_argument(
          "Routed Expert plugin ID is already registered");
    }
  }
  for (const auto& existing : routed_expert_plugins_) {
    if (existing->plugin_id == plugin.plugin_id) {
      throw std::invalid_argument(
          "Routed Expert plugin ID is already registered");
    }
  }

  auto owned = std::make_unique<OwnedRoutedExpertPlugin>();
  owned->plugin_id = plugin.plugin_id;
  owned->kernel_ids.reserve(plugin.kernel_count);
  for (std::size_t index = 0; index < plugin.kernel_count; ++index) {
    if (!present(plugin.kernel_ids[index])) {
      throw std::invalid_argument("Routed Expert kernel ID must not be empty");
    }
    const std::string_view candidate(plugin.kernel_ids[index]);
    for (const auto& identifier : owned->kernel_ids) {
      if (identifier == candidate) {
        throw std::invalid_argument(
            "Routed Expert kernel ID is repeated within a plugin");
      }
    }
    for (const auto& existing : plugins_) {
      if (present(existing->descriptor.expert_kernel_id) &&
          candidate == existing->descriptor.expert_kernel_id) {
        throw std::invalid_argument("Expert kernel ID is already registered");
      }
    }
    for (const auto& existing : routed_expert_plugins_) {
      for (const auto& identifier : existing->kernel_ids) {
        if (identifier == candidate) {
          throw std::invalid_argument(
              "Routed Expert kernel ID is already registered");
        }
      }
    }
    owned->kernel_ids.emplace_back(candidate);
  }
  owned->kernel_id_views.reserve(owned->kernel_ids.size());
  for (const auto& identifier : owned->kernel_ids) {
    owned->kernel_id_views.push_back(identifier.c_str());
  }
  owned->binding.plugin = plugin;
  owned->binding.plugin.plugin_id = owned->plugin_id.c_str();
  owned->binding.plugin.kernel_ids = owned->kernel_id_views.data();
  owned->binding.activation_input = std::move(activation_input);
  routed_expert_plugins_.push_back(std::move(owned));
}

const KernelPluginV1* KernelRegistry::find_expert(
    const std::string_view kernel_id) const {
  for (const auto& owned : plugins_) {
    const auto& plugin = owned->descriptor;
    if (present(plugin.expert_kernel_id) &&
        plugin.expert_kernel_id == kernel_id) {
      return &plugin;
    }
  }
  return nullptr;
}

const KernelPluginV1* KernelRegistry::find_router(
    const std::string_view kernel_id) const {
  for (const auto& owned : plugins_) {
    const auto& plugin = owned->descriptor;
    if (present(plugin.router_kernel_id) &&
        plugin.router_kernel_id == kernel_id) {
      return &plugin;
    }
  }
  return nullptr;
}

const ResidentKernelBinding* KernelRegistry::find_resident(
    const std::string_view kernel_id) const {
  for (const auto& owned : resident_plugins_) {
    for (const auto& identifier : owned->kernel_ids) {
      if (identifier == kernel_id) return &owned->binding;
    }
  }
  return nullptr;
}

const RoutedExpertKernelBinding* KernelRegistry::find_routed_expert(
    const std::string_view kernel_id) const {
  for (const auto& owned : routed_expert_plugins_) {
    for (const auto& identifier : owned->kernel_ids) {
      if (identifier == kernel_id) return &owned->binding;
    }
  }
  return nullptr;
}

}  // namespace mirage
