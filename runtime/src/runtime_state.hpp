#pragma once

#include "mirage/device_page_table.hpp"
#include "mirage/package_runtime.hpp"
#include "expert_store.hpp"
#include "package_catalog.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mirage::detail {

struct OwnedRuntimeTensorDescriptorV1 {
  std::string buffer_id;
  std::size_t bytes{0};
  ScalarType dtype{ScalarType::unknown};
  std::uint32_t rank{0};
  std::array<std::int64_t, 4> shape{};
  std::array<std::int64_t, 4> element_strides{};
};

struct OwnedResidentOperandDescriptorV1 {
  std::string view_id;
  std::size_t offset{0};
  std::size_t bytes{0};
  ScalarType dtype{ScalarType::unknown};
  std::uint32_t rank{0};
  std::array<std::int64_t, 4> shape{};
  std::array<std::int64_t, 4> element_strides{};
};

// This is the activation-time receipt for one Plugin node validation.  The
// Runtime owns a deep copy so launch never calls a potentially allocating/JIT
// validator and a caller cannot mutate a previously accepted descriptor.
struct ValidatedRoutedNodeV1 {
  std::string operation_id;
  std::string kernel_id;
  std::string target_sm;
  std::size_t workspace_bytes{0};
  std::size_t workspace_alignment{0};
  std::vector<OwnedRuntimeTensorDescriptorV1> inputs;
  std::vector<OwnedRuntimeTensorDescriptorV1> outputs;
  std::vector<OwnedRuntimeTensorDescriptorV1> mutable_state;
  std::vector<OwnedResidentOperandDescriptorV1> resident_operands;
  RoutedDomainDescriptorV1 domain{};
};

// CUDA side of one PackageRuntime: the pinned, device-mapped host Arena and its
// device alias, the device Page Table, legacy per-demand workspaces and the
// routed Plugin context. The Expert store owns all residency, I/O and pins.
struct RuntimeState {
  explicit RuntimeState(PackageCatalog input_catalog);
  ~RuntimeState();

  RuntimeState(const RuntimeState&) = delete;
  RuntimeState& operator=(const RuntimeState&) = delete;

  [[nodiscard]] std::size_t slots() const noexcept {
    return catalog.settings.arena_slots + catalog.settings.stream_slots;
  }
  void release_arena() noexcept;

  PackageCatalog catalog;
  void* arena{nullptr};             // slot 0; aligned to the Package's block alignment
  void* arena_allocation{nullptr};  // write-combined Arena: its cudaHostAlloc base
  void* device_arena{nullptr};
  void* device_arena_allocation{nullptr};
  DevicePageEntry* device_pages{nullptr};
  void* workspaces{nullptr};
  void* routed_kernel_context{nullptr};
  std::unique_ptr<ExpertStore> store;
  std::vector<ValidatedRoutedNodeV1> validated_routed_nodes;
  bool routed_validation_sealed{false};
  mutable std::mutex routed_validation_mutex;
  bool arena_registered{false};  // cached Arena: posix_memalign + cudaHostRegister
  bool fixed_files{false};
  bool fixed_buffers{false};
};

}  // namespace mirage::detail
