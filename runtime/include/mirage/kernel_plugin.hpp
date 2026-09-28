#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace mirage {

inline constexpr std::uint32_t kernel_plugin_abi_v1 = 1;

enum class ScalarType : std::uint8_t {
  unknown,
  fp32,
  bf16,
  fp16,
  fp8_e4m3,
  fp8_e5m2,
  int8,
  uint8,
  int4_packed,
  nvfp4_packed,
  int32,
  int64,
};

enum class KernelStatusV1 : std::int32_t {
  success = 0,
  invalid_launch = 1,
  incompatible_descriptor = 2,
  launch_failure = 3,
};

struct TensorViewDescriptor {
  const char* role;
  std::size_t offset;
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::int64_t shape[4];
  std::int64_t element_strides[4];
};

struct PackageKernelDescriptor {
  const char* kernel_id;
  const char* target_sm;
  const char* quantization_id;
  std::size_t slot_bytes;
  std::size_t workspace_bytes_per_token;
  const TensorViewDescriptor* views;
  std::size_t view_count;
  std::size_t block_alignment;
  std::size_t workspace_max_tokens;
};

struct ExpertLaunch {
  const void* page_table;
  std::size_t page_index;
  std::uint64_t expected_generation;
  const void* input;
  void* output;
  void* workspace;
  std::size_t tokens;
  void* stream;
};

struct RouterLaunch {
  const void* resident_image;
  const void* input;
  void* route_ids;
  void* route_weights;
  void* workspace;
  std::size_t tokens;
  void* stream;
};

using ValidateKernel = bool (*)(const PackageKernelDescriptor*, const char**);
using LaunchExpert = std::int32_t (*)(const ExpertLaunch*);
using LaunchRouter = std::int32_t (*)(const RouterLaunch*);

struct KernelPluginV1 {
  std::uint32_t abi_version;
  const char* plugin_id;
  const char* expert_kernel_id;
  const char* router_kernel_id;
  ValidateKernel validate_expert;
  ValidateKernel validate_router;
  LaunchExpert launch_expert;
  LaunchRouter launch_router;
};

struct RuntimeTensorDescriptorV1 {
  const char* buffer_id;
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::int64_t shape[4];
  std::int64_t element_strides[4];
};

struct ResidentOperandDescriptorV1 {
  const char* view_id;
  std::size_t offset;
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::int64_t shape[4];
  std::int64_t element_strides[4];
};

struct ResidentNodeDescriptorV1 {
  const char* operation_id;
  const char* kernel_id;
  const char* target_sm;
  std::size_t workspace_bytes;
  std::size_t workspace_alignment;
  const RuntimeTensorDescriptorV1* inputs;
  std::size_t input_count;
  const RuntimeTensorDescriptorV1* outputs;
  std::size_t output_count;
  const RuntimeTensorDescriptorV1* mutable_state;
  std::size_t mutable_state_count;
  const ResidentOperandDescriptorV1* resident_operands;
  std::size_t resident_operand_count;
};

struct ResidentLaunchV1 {
  const ResidentNodeDescriptorV1* descriptor;
  const void* const* inputs;
  void* const* outputs;
  void* const* mutable_state;
  const void* const* resident_operands;
  void* workspace;
  std::size_t tokens;
  std::uint64_t session_id;
  std::uint64_t position;
  void* stream;
  // Optional stable, caller-owned device-readable U64 cursor for prepared
  // T1 replay. Runtime validates its value before each replay; kernels never
  // write it. nullptr retains the ordinary by-value position contract.
  const void* device_position{nullptr};
};

using ValidateResidentKernelV1 = bool (*)(const ResidentNodeDescriptorV1*,
                                          const char**);
using CreateResidentKernelV1 = void* (*)(
    const void*, const ResidentNodeDescriptorV1* const*, std::size_t,
    const char**);
using DestroyResidentKernelV1 = void (*)(void*);
using LaunchResidentV1 = std::int32_t (*)(void*, const ResidentLaunchV1*);

// Runtime owns every buffer, operand, workspace, stream, and completion event.
// A Plugin only enqueues work on launch.stream. All launch pointers remain valid
// until Runtime records and observes its completion event on that stream.
// create receives immutable Plugin-private activation input and all selected
// node descriptors (borrowed only for that call). One instance is shared by
// all selected nodes/sessions; it must not retain per-launch mutable state.
// All native loading/setup is completed by create. No callback may throw;
// destroy runs only after every submitted operation has been drained.
struct ResidentKernelPluginV1 {
  std::uint32_t abi_version;
  const char* plugin_id;
  const char* const* kernel_ids;
  std::size_t kernel_count;
  ValidateResidentKernelV1 validate;
  CreateResidentKernelV1 create;
  DestroyResidentKernelV1 destroy;
  LaunchResidentV1 launch;
  bool supports_device_position{false};
};

struct RoutedDomainDescriptorV1 {
  std::uint32_t layer_id;
  std::uint32_t expert_id_start;
  std::uint32_t expert_count;
  std::size_t top_k;
};

// One generation-bearing capability for one route position. `routes` in a
// launch preserves row-major [tokens, top_k] order and may therefore repeat an
// Expert across tokens. Runtime acquires only the stable-unique Expert set and
// keeps every referenced page pinned until stream completion.
struct RoutedExpertBindingV1 {
  std::uint32_t layer_id;
  std::uint32_t expert_id;
  std::size_t page_index;
  std::uint64_t expected_generation;
  const void* device_block;
  std::size_t block_bytes;
};

struct RoutedExpertLaunchV1 {
  const ResidentNodeDescriptorV1* descriptor;
  const RoutedDomainDescriptorV1* domain;
  const RoutedExpertBindingV1* routes;
  std::size_t route_count;
  const void* const* inputs;
  void* const* outputs;
  void* const* mutable_state;
  const void* const* resident_operands;
  void* workspace;
  std::size_t workspace_bytes;
  std::size_t tokens;
  std::uint64_t session_id;
  std::uint64_t position;
  void* stream;
};

using ValidateRoutedPackageV1 = bool (*)(const PackageKernelDescriptor*,
                                         const char**);
using CreateRoutedKernelV1 = void* (*)(const void*, const PackageKernelDescriptor*,
                                       const char**);
using DestroyRoutedKernelV1 = void (*)(void*);
using ValidateRoutedNodeV1 = bool (*)(void*, const ResidentNodeDescriptorV1*,
                                      const RoutedDomainDescriptorV1*,
                                      const char**);
using LaunchRoutedExpertV1 = std::int32_t (*)(void*,
                                              const RoutedExpertLaunchV1*);

// Optional activation-only device-routing extension. Bindings are the complete
// domain in increasing Expert ID order, verified and pinned by PackageRuntime.
// create may allocate/encode/upload immutable descriptor tables within the
// declared bound. Host request/node/domain/bindings metadata is borrowed only
// for create; copy needed values. Copied device Block and Page Table addresses
// remain valid for the Window lifetime because Runtime retains their Lease.
struct ResidentRoutedWindowV1 {
  const ResidentNodeDescriptorV1* node;
  const RoutedDomainDescriptorV1* domain;
  const RoutedExpertBindingV1* bindings;
  std::size_t binding_count;
  const void* device_page_table;
  std::size_t page_count;
  std::size_t allocation_limit_bytes;
};

// device_status addresses a caller-owned aligned uint32, initially zero for
// the entire step. A Plugin may only add failure bits, never clear it. Invalid
// device routes must not access absent/stale weights; report a nonzero status
// without poisoning the CUDA context. Caller checks after stream completion,
// before publishing the step. No host route readback, allocation or JIT here.
struct ResidentRoutedLaunchV1 {
  const ResidentLaunchV1* arguments;
  void* device_status;
};

struct ResidentRoutedKernelV1 {
  std::size_t (*allocation_bound)(void*, const ResidentNodeDescriptorV1*,
                                  const RoutedDomainDescriptorV1*){nullptr};
  void* (*create)(void*, const ResidentRoutedWindowV1*, const char**){nullptr};
  void (*destroy)(void*){nullptr};
  std::int32_t (*launch)(void*, const ResidentRoutedLaunchV1*){nullptr};
  bool supports_device_position{false};
};

// create/destroy define one activation-scoped native kernel instance. It owns
// loaded AOT cubins and immutable launch recipes; launch itself must neither
// allocate nor JIT.
struct RoutedExpertKernelPluginV1 {
  std::uint32_t abi_version;
  const char* plugin_id;
  const char* const* kernel_ids;
  std::size_t kernel_count;
  ValidateRoutedPackageV1 validate_package;
  CreateRoutedKernelV1 create;
  DestroyRoutedKernelV1 destroy;
  ValidateRoutedNodeV1 validate_node;
  LaunchRoutedExpertV1 launch;
  // Optional, all four callbacks or none. Kept by value by the Registry.
  // Window destruction follows stream drain and precedes releasing its Lease.
  ResidentRoutedKernelV1 resident{};
};

// C++ Registry ownership, not additional wire/Plugin ABI. The Runtime copies
// the owner with the selected callbacks and never interprets its contents.
struct ResidentKernelBinding {
  ResidentKernelPluginV1 plugin{};
  std::shared_ptr<const void> activation_input;
};

struct RoutedExpertKernelBinding {
  RoutedExpertKernelPluginV1 plugin{};
  std::shared_ptr<const void> activation_input;
};

class KernelRegistry {
 public:
  KernelRegistry() = default;
  KernelRegistry(const KernelRegistry&) = delete;
  KernelRegistry& operator=(const KernelRegistry&) = delete;
  KernelRegistry(KernelRegistry&&) noexcept = default;
  KernelRegistry& operator=(KernelRegistry&&) noexcept = default;

  void register_plugin(const KernelPluginV1& plugin);
  void register_resident_plugin(
      const ResidentKernelPluginV1& plugin,
      std::shared_ptr<const void> activation_input = {});
  void register_routed_expert_plugin(
      const RoutedExpertKernelPluginV1& plugin,
      std::shared_ptr<const void> activation_input = {});
  [[nodiscard]] const KernelPluginV1* find_expert(
      std::string_view kernel_id) const;
  [[nodiscard]] const KernelPluginV1* find_router(
      std::string_view kernel_id) const;
  [[nodiscard]] const ResidentKernelBinding* find_resident(
      std::string_view kernel_id) const;
  [[nodiscard]] const RoutedExpertKernelBinding* find_routed_expert(
      std::string_view kernel_id) const;
  [[nodiscard]] std::size_t size() const noexcept { return plugins_.size(); }
  [[nodiscard]] std::size_t resident_size() const noexcept {
    return resident_plugins_.size();
  }
  [[nodiscard]] std::size_t routed_expert_size() const noexcept {
    return routed_expert_plugins_.size();
  }

 private:
  struct OwnedPlugin {
    std::string plugin_id;
    std::string expert_kernel_id;
    std::string router_kernel_id;
    KernelPluginV1 descriptor{};
  };

  struct OwnedResidentPlugin {
    std::string plugin_id;
    std::vector<std::string> kernel_ids;
    std::vector<const char*> kernel_id_views;
    ResidentKernelBinding binding;
  };

  struct OwnedRoutedExpertPlugin {
    std::string plugin_id;
    std::vector<std::string> kernel_ids;
    std::vector<const char*> kernel_id_views;
    RoutedExpertKernelBinding binding;
  };

  std::vector<std::unique_ptr<OwnedPlugin>> plugins_;
  std::vector<std::unique_ptr<OwnedResidentPlugin>> resident_plugins_;
  std::vector<std::unique_ptr<OwnedRoutedExpertPlugin>>
      routed_expert_plugins_;
};

}  // namespace mirage
