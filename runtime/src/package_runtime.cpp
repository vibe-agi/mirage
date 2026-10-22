#include "mirage/package_runtime.hpp"

#include "runtime_state.hpp"

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace mirage {
namespace {

void cuda_require(const cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       std::string(operation) + ": " +
                           cudaGetErrorString(result));
  }
}

std::size_t checked_product(const std::size_t left, const std::size_t right,
                            const char* label) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       std::string(label) + " byte size overflows");
  }
  return left * right;
}

void invalidate_device_page(DevicePageEntry& page) noexcept {
  std::atomic_ref(page.ready).store(0, std::memory_order_release);
  page.address = 0;
  page.generation = 0;
}

void stage_device_page(DevicePageEntry& page, const std::uintptr_t address,
                       const std::uint64_t generation) noexcept {
  std::atomic_ref(page.ready).store(0, std::memory_order_release);
  page.address = address;
  page.generation = generation;
}

void publish_device_page(DevicePageEntry& page) noexcept {
  std::atomic_ref(page.ready).store(1, std::memory_order_release);
}

PackageKernelDescriptor package_descriptor(
    const detail::KernelContract& kernel,
    std::vector<TensorViewDescriptor>& views) {
  views.clear();
  views.reserve(kernel.views.size());
  for (const auto& view : kernel.views) {
    TensorViewDescriptor raw{};
    raw.role = view.role.c_str();
    raw.offset = view.offset;
    raw.bytes = view.bytes;
    raw.dtype = view.dtype;
    raw.rank = static_cast<std::uint32_t>(view.shape.size());
    std::copy(view.shape.begin(), view.shape.end(), raw.shape);
    std::copy(view.element_strides.begin(), view.element_strides.end(),
              raw.element_strides);
    views.push_back(raw);
  }
  return PackageKernelDescriptor{
      kernel.kernel_id.c_str(),
      kernel.target_sm.c_str(),
      kernel.quantization_id.c_str(),
      kernel.slot_bytes,
      kernel.workspace_bytes_per_token,
      views.data(),
      views.size(),
      kernel.alignment,
      kernel.max_tokens,
  };
}

detail::OwnedRuntimeTensorDescriptorV1 copy_runtime_tensor(
    const RuntimeTensorDescriptorV1& source, const char* label) {
  if (source.buffer_id == nullptr || source.rank == 0 || source.rank > 4 ||
      source.dtype == ScalarType::unknown) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       std::string(label) + " descriptor is incomplete");
  }
  detail::OwnedRuntimeTensorDescriptorV1 result;
  result.buffer_id = source.buffer_id;
  result.bytes = source.bytes;
  result.dtype = source.dtype;
  result.rank = source.rank;
  std::copy(std::begin(source.shape), std::end(source.shape),
            result.shape.begin());
  std::copy(std::begin(source.element_strides),
            std::end(source.element_strides),
            result.element_strides.begin());
  for (std::size_t index = 0; index < source.rank; ++index) {
    if (source.shape[index] <= 0 || source.element_strides[index] <= 0) {
      throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                         std::string(label) +
                             " descriptor has non-positive geometry");
    }
  }
  return result;
}

detail::OwnedResidentOperandDescriptorV1 copy_resident_operand(
    const ResidentOperandDescriptorV1& source) {
  if (source.view_id == nullptr || source.rank == 0 || source.rank > 4 ||
      source.dtype == ScalarType::unknown || source.bytes == 0 ||
      source.offset > std::numeric_limits<std::size_t>::max() - source.bytes) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Resident operand descriptor is incomplete");
  }
  detail::OwnedResidentOperandDescriptorV1 result;
  result.view_id = source.view_id;
  result.offset = source.offset;
  result.bytes = source.bytes;
  result.dtype = source.dtype;
  result.rank = source.rank;
  std::copy(std::begin(source.shape), std::end(source.shape),
            result.shape.begin());
  std::copy(std::begin(source.element_strides),
            std::end(source.element_strides),
            result.element_strides.begin());
  for (std::size_t index = 0; index < source.rank; ++index) {
    if (source.shape[index] <= 0 || source.element_strides[index] <= 0) {
      throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                         "Resident operand has non-positive geometry");
    }
  }
  return result;
}

detail::ValidatedRoutedNodeV1 copy_validated_routed_node(
    const ResidentNodeDescriptorV1& node,
    const RoutedDomainDescriptorV1& domain) {
  if (node.operation_id == nullptr || node.kernel_id == nullptr ||
      node.target_sm == nullptr || domain.expert_count == 0 ||
      domain.top_k == 0 ||
      (node.input_count != 0 && node.inputs == nullptr) ||
      (node.output_count != 0 && node.outputs == nullptr) ||
      (node.mutable_state_count != 0 && node.mutable_state == nullptr) ||
      (node.resident_operand_count != 0 && node.resident_operands == nullptr)) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Routed Expert node descriptor is incomplete");
  }
  detail::ValidatedRoutedNodeV1 result;
  result.operation_id = node.operation_id;
  result.kernel_id = node.kernel_id;
  result.target_sm = node.target_sm;
  result.workspace_bytes = node.workspace_bytes;
  result.workspace_alignment = node.workspace_alignment;
  result.domain = domain;
  result.inputs.reserve(node.input_count);
  result.outputs.reserve(node.output_count);
  result.mutable_state.reserve(node.mutable_state_count);
  result.resident_operands.reserve(node.resident_operand_count);
  for (std::size_t index = 0; index < node.input_count; ++index) {
    result.inputs.push_back(copy_runtime_tensor(node.inputs[index], "input"));
  }
  for (std::size_t index = 0; index < node.output_count; ++index) {
    result.outputs.push_back(
        copy_runtime_tensor(node.outputs[index], "output"));
  }
  for (std::size_t index = 0; index < node.mutable_state_count; ++index) {
    result.mutable_state.push_back(
        copy_runtime_tensor(node.mutable_state[index], "mutable-state"));
  }
  for (std::size_t index = 0; index < node.resident_operand_count; ++index) {
    result.resident_operands.push_back(
        copy_resident_operand(node.resident_operands[index]));
  }
  return result;
}

bool matches(const detail::OwnedRuntimeTensorDescriptorV1& expected,
             const RuntimeTensorDescriptorV1& actual) noexcept {
  return actual.buffer_id != nullptr && expected.buffer_id == actual.buffer_id &&
         expected.bytes == actual.bytes && expected.dtype == actual.dtype &&
         expected.rank == actual.rank &&
         std::equal(expected.shape.begin(), expected.shape.end(), actual.shape) &&
         std::equal(expected.element_strides.begin(),
                    expected.element_strides.end(), actual.element_strides);
}

bool matches(const detail::OwnedResidentOperandDescriptorV1& expected,
             const ResidentOperandDescriptorV1& actual) noexcept {
  return actual.view_id != nullptr && expected.view_id == actual.view_id &&
         expected.offset == actual.offset && expected.bytes == actual.bytes &&
         expected.dtype == actual.dtype && expected.rank == actual.rank &&
         std::equal(expected.shape.begin(), expected.shape.end(), actual.shape) &&
         std::equal(expected.element_strides.begin(),
                    expected.element_strides.end(), actual.element_strides);
}

template <typename Owned, typename Raw, typename Matcher>
bool matches_array(const std::vector<Owned>& expected, const Raw* actual,
                   const std::size_t count, Matcher matcher) noexcept {
  if (expected.size() != count || (count != 0 && actual == nullptr)) return false;
  for (std::size_t index = 0; index < count; ++index) {
    if (!matcher(expected[index], actual[index])) return false;
  }
  return true;
}

bool matches(const detail::ValidatedRoutedNodeV1& expected,
             const ResidentNodeDescriptorV1& node,
             const RoutedDomainDescriptorV1& domain) noexcept {
  return node.operation_id != nullptr && node.kernel_id != nullptr &&
         node.target_sm != nullptr && expected.operation_id == node.operation_id &&
         expected.kernel_id == node.kernel_id &&
         expected.target_sm == node.target_sm &&
         expected.workspace_bytes == node.workspace_bytes &&
         expected.workspace_alignment == node.workspace_alignment &&
         expected.domain.layer_id == domain.layer_id &&
         expected.domain.expert_id_start == domain.expert_id_start &&
         expected.domain.expert_count == domain.expert_count &&
         expected.domain.top_k == domain.top_k &&
         matches_array(expected.inputs, node.inputs, node.input_count,
                       [](const auto& left, const auto& right) {
                         return matches(left, right);
                       }) &&
         matches_array(expected.outputs, node.outputs, node.output_count,
                       [](const auto& left, const auto& right) {
                         return matches(left, right);
                       }) &&
         matches_array(expected.mutable_state, node.mutable_state,
                       node.mutable_state_count,
                       [](const auto& left, const auto& right) {
                         return matches(left, right);
                       }) &&
         matches_array(expected.resident_operands, node.resident_operands,
                       node.resident_operand_count,
                       [](const auto& left, const auto& right) {
                         return matches(left, right);
                       });
}

template <typename Function>
class ScopeExit {
 public:
  explicit ScopeExit(Function function) noexcept
      : function_(std::move(function)) {}
  ~ScopeExit() noexcept {
    if (active_) function_();
  }

  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;
  void dismiss() noexcept { active_ = false; }

 private:
  Function function_;
  bool active_{true};
};

class NvtxRange {
 public:
  explicit NvtxRange(const char* name) noexcept { nvtxRangePushA(name); }
  ~NvtxRange() noexcept { nvtxRangePop(); }

  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};

}  // namespace

namespace detail {

namespace {

void publish_page(void* context, const std::size_t page, const std::uintptr_t address,
                  const std::uint64_t generation) noexcept {
  auto& entry = static_cast<RuntimeState*>(context)->device_pages[page];
  stage_device_page(entry, address, generation);
  publish_device_page(entry);
}

void invalidate_page(void* context, const std::size_t page) noexcept {
  invalidate_device_page(static_cast<RuntimeState*>(context)->device_pages[page]);
}

// Prewarm order: the Activation's popularity profile (keys this pool does not
// admit are skipped), else key order; at most prewarm_blocks pages.
std::vector<std::size_t> prewarm_pages(const PackageCatalog& catalog) {
  std::vector<std::size_t> pages;
  const auto limit = catalog.settings.prewarm_blocks;
  pages.reserve(limit);
  if (catalog.prewarm_order.empty()) {
    for (std::size_t page = 0; page < limit && page < catalog.experts.size(); ++page) {
      pages.push_back(page);
    }
    return pages;
  }
  for (const auto key : catalog.prewarm_order) {
    if (pages.size() == limit) break;
    const auto found = std::lower_bound(
        catalog.experts.begin(), catalog.experts.end(), key,
        [](const ExpertRecord& record, const ExpertKey expected) { return record.key < expected; });
    if (found != catalog.experts.end() && found->key == key) pages.push_back(found->page_index);
  }
  return pages;
}

// The Arena is write-combined when the CPU never reads its bytes: retained-fd
// faults never hash a Block, and a streaming pool can never take the verified
// device copy (which compares the whole Arena on the CPU). The GPU then reads
// Blocks without snooping CPU caches (V3 on GB10: one FP4 routed layer over
// O_DIRECT-read Blocks 357 -> 319 us; O_DIRECT pread and io_uring reads land at
// unchanged NVMe throughput). Otherwise it is cached memory registered for the
// device.
bool write_combined_arena(const ActivationSettings& settings) noexcept {
  return settings.fault_integrity == FaultIntegrity::retained_fd && settings.stream_slots != 0;
}

}  // namespace

RuntimeState::RuntimeState(PackageCatalog input_catalog)
    : catalog(std::move(input_catalog)) {
  const auto arena_bytes = checked_product(slots(), catalog.kernel.slot_bytes, "Arena");
  const auto workspace_bytes =
      catalog.kernel.launch_expert == nullptr
          ? 0
          : checked_product(
                checked_product(catalog.settings.demand_slots, slots(),
                                "Demand workspace slots"),
                checked_product(catalog.kernel.workspace_bytes_per_token,
                                catalog.kernel.max_tokens,
                                "per-launch workspace"),
                "workspace");
  const auto page_table_bytes = checked_product(
      catalog.experts.size(), sizeof(DevicePageEntry), "Page Table");
  const bool write_combined = write_combined_arena(catalog.settings);
  const auto padding = catalog.kernel.alignment - 1;
  if (write_combined && padding > std::numeric_limits<std::size_t>::max() - arena_bytes) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted, "Arena byte size overflows");
  }
  try {
    if (!write_combined) {
      if (::posix_memalign(&arena, catalog.kernel.alignment, arena_bytes) != 0) {
        throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                           "Arena allocation failed");
      }
      std::memset(arena, 0, arena_bytes);
    }
    cuda_require(cudaSetDevice(0), "cudaSetDevice");
    cuda_require(cudaFree(nullptr), "CUDA context initialization");
    if (catalog.kernel.create_routed != nullptr) {
      std::vector<TensorViewDescriptor> raw_views;
      const auto descriptor = package_descriptor(catalog.kernel, raw_views);
      const char* reason = nullptr;
      routed_kernel_context =
          catalog.kernel.create_routed(catalog.kernel.activation_input.get(),
                                        &descriptor, &reason);
      if (routed_kernel_context == nullptr) {
        throw RuntimeError(
            RuntimeErrorCode::unsupported_kernel,
            "Routed Expert Plugin activation failed: " +
                std::string(reason == nullptr ? "unspecified reason" : reason));
      }
    }
    if (write_combined) {
      // No memset: a slot is read only after its Block landed in it.
      cuda_require(cudaHostAlloc(&arena_allocation, arena_bytes + padding,
                                 cudaHostAllocMapped | cudaHostAllocWriteCombined),
                   "cudaHostAlloc write-combined Arena");
      const auto base = reinterpret_cast<std::uintptr_t>(arena_allocation);
      const auto aligned = (base + padding) & ~static_cast<std::uintptr_t>(padding);
      arena = reinterpret_cast<void*>(aligned);
      void* device_base = nullptr;
      cuda_require(cudaHostGetDevicePointer(&device_base, arena_allocation, 0),
                   "cudaHostGetDevicePointer Arena");
      device_arena = static_cast<std::byte*>(device_base) + (aligned - base);
    } else {
      cuda_require(cudaHostRegister(arena, arena_bytes, cudaHostRegisterMapped),
                   "cudaHostRegister Arena");
      arena_registered = true;
      cuda_require(cudaHostGetDevicePointer(&device_arena, arena, 0),
                   "cudaHostGetDevicePointer Arena");
    }
    cuda_require(cudaMallocManaged(&device_pages, page_table_bytes),
                 "cudaMallocManaged Page Table");
    std::memset(device_pages, 0, page_table_bytes);
    if (workspace_bytes != 0) {
      cuda_require(cudaMalloc(&workspaces, workspace_bytes),
                   "cudaMalloc demand workspaces");
    }
    auto engine = create_io_engine(catalog.settings, catalog.packages, arena,
                                   arena_bytes, slots());
    fixed_files = engine->fixed_files();
    fixed_buffers = engine->fixed_buffers();
    store = std::make_unique<ExpertStore>(
        catalog, static_cast<std::byte*>(arena),
        reinterpret_cast<std::uintptr_t>(device_arena),
        PagePublisher{this, &publish_page, &invalidate_page}, std::move(engine),
        prewarm_pages(catalog));
  } catch (...) {
    store.reset();
    if (routed_kernel_context != nullptr &&
        catalog.kernel.destroy_routed != nullptr) {
      catalog.kernel.destroy_routed(routed_kernel_context);
    }
    routed_kernel_context = nullptr;
    if (workspaces != nullptr) cudaFree(workspaces);
    if (device_pages != nullptr) cudaFree(device_pages);
    release_arena();
    workspaces = nullptr;
    device_pages = nullptr;
    throw;
  }
}

// Unregisters and frees the cached Arena, or frees the write-combined one.
void RuntimeState::release_arena() noexcept {
  if (arena_registered) cudaHostUnregister(arena);
  if (arena_allocation != nullptr) {
    cudaFreeHost(arena_allocation);
  } else {
    std::free(arena);
  }
  arena = nullptr;
  arena_allocation = nullptr;
  device_arena = nullptr;
  arena_registered = false;
}

RuntimeState::~RuntimeState() {
  // The store drains every read into the Arena before it is released.
  store.reset();
  if (routed_kernel_context != nullptr &&
      catalog.kernel.destroy_routed != nullptr) {
    catalog.kernel.destroy_routed(routed_kernel_context);
  }
  routed_kernel_context = nullptr;
  if (device_arena_allocation != nullptr &&
      cudaFree(device_arena_allocation) != cudaSuccess) std::terminate();
  if (workspaces != nullptr) cudaFree(workspaces);
  if (device_pages != nullptr) cudaFree(device_pages);
  release_arena();
}

struct ResidentWindowState {
  std::shared_ptr<RuntimeState> runtime;
  ExpertLeaseSet lease;
  RoutedDomainDescriptorV1 domain{};
  std::size_t validation_index{};
  void* instance{};
  ~ResidentWindowState() {
    // Native descriptor storage goes first, then the private Lease releases
    // pins, then the retained parent Runtime/Kernel may finally be destroyed.
    if (instance) runtime->catalog.kernel.resident_routed.destroy(instance);
  }
};

}  // namespace detail

ResidentExpertWindow::ResidentExpertWindow() noexcept = default;
ResidentExpertWindow::~ResidentExpertWindow() = default;
ResidentExpertWindow::ResidentExpertWindow(ResidentExpertWindow&&) noexcept = default;
ResidentExpertWindow& ResidentExpertWindow::operator=(ResidentExpertWindow&&) noexcept = default;
ResidentExpertWindow::ResidentExpertWindow(std::unique_ptr<detail::ResidentWindowState> state) noexcept
    : state_(std::move(state)) {}
bool ResidentExpertWindow::empty() const noexcept { return !state_; }
// The launch carries an admitted node of the Window's domain: the node the
// Window was prepared with, or another validated node of that domain (the
// verify span's w-row node over the decode's Window: same domain, same pinned
// blocks, its own buffers and workspace). The token bound is the package's
// max_tokens or that node's row capacity (inputs[0].shape[0]), whichever is
// larger: a Window runs from the node's workspace, not the pool's.
void ResidentExpertWindow::launch(const ResidentLaunchV1& launch, void* device_status) const {
  if (!state_ || !launch.descriptor || !device_status ||
      (launch.device_position && !state_->runtime->catalog.kernel.resident_routed.supports_device_position) ||
      reinterpret_cast<std::uintptr_t>(device_status) % alignof(std::uint32_t) != 0 ||
      reinterpret_cast<std::uintptr_t>(device_status) > UINTPTR_MAX - sizeof(std::uint32_t) ||
      !launch.tokens || !launch.stream) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Resident Window launch differs from its admitted contract");
  }
  const auto& descriptor = *launch.descriptor;
  std::size_t capacity = 0;
  if (descriptor.input_count != 0 && descriptor.inputs != nullptr && descriptor.inputs[0].rank >= 1 &&
      descriptor.inputs[0].shape[0] > 0)
    capacity = static_cast<std::size_t>(descriptor.inputs[0].shape[0]);
  bool admitted = false;
  {
    std::lock_guard validation_lock(state_->runtime->routed_validation_mutex);
    const auto& nodes = state_->runtime->validated_routed_nodes;
    admitted = (state_->validation_index < nodes.size() &&
                matches(nodes[state_->validation_index], descriptor, state_->domain)) ||
               std::any_of(nodes.begin(), nodes.end(), [&](const auto& accepted) {
                 return matches(accepted, descriptor, state_->domain);
               });
  }
  if (!admitted || launch.tokens > std::max(state_->runtime->catalog.kernel.max_tokens, capacity)) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Resident Window launch differs from its admitted contract");
  }
  const ResidentRoutedLaunchV1 request{&launch, device_status};
  const auto result = state_->runtime->catalog.kernel.resident_routed.launch(state_->instance, &request);
  if (result == static_cast<std::int32_t>(KernelStatusV1::success)) return;
  throw RuntimeError(result == static_cast<std::int32_t>(KernelStatusV1::launch_failure)
                         ? RuntimeErrorCode::kernel_launch_failure : RuntimeErrorCode::unsupported_kernel,
                     "Resident Window Plugin rejected the launch");
}

// ------------------------------------------------------------ Lease Set --

ExpertLeaseSet::ExpertLeaseSet(std::shared_ptr<detail::RuntimeState> state,
                               const std::size_t demand_slot) noexcept
    : state_(std::move(state)), demand_slot_(demand_slot) {}

ExpertLeaseSet::~ExpertLeaseSet() noexcept {
  if (state_ != nullptr) {
    try {
      release();
    } catch (...) {
      std::terminate();
    }
  }
}

ExpertLeaseSet::ExpertLeaseSet(ExpertLeaseSet&& other) noexcept
    : state_(std::move(other.state_)), demand_slot_(other.demand_slot_) {}

ExpertLeaseSet& ExpertLeaseSet::operator=(ExpertLeaseSet&& other) noexcept {
  if (this != &other) {
    if (state_ != nullptr) {
      try {
        release();
      } catch (...) {
        std::terminate();
      }
    }
    state_ = std::move(other.state_);
    demand_slot_ = other.demand_slot_;
  }
  return *this;
}

std::span<const LeasedExpert> ExpertLeaseSet::experts() const noexcept {
  if (state_ == nullptr) return {};
  const auto& demand = state_->store->demand(demand_slot_);
  return {demand.entries.data(), demand.count};
}

const void* ExpertLeaseSet::device_page_table() const noexcept {
  return state_ == nullptr ? nullptr : state_->device_pages;
}

void ExpertLeaseSet::launch_routed(const RoutedExpertLaunchV1& launch) const {
  if (state_ == nullptr || launch.descriptor == nullptr ||
      launch.domain == nullptr || launch.routes == nullptr ||
      launch.route_count == 0 || launch.tokens == 0 ||
      launch.tokens > state_->catalog.kernel.max_tokens ||
      launch.domain->top_k == 0 ||
      launch.tokens >
          std::numeric_limits<std::size_t>::max() / launch.domain->top_k ||
      launch.route_count != launch.tokens * launch.domain->top_k ||
      state_->catalog.kernel.launch_routed == nullptr ||
      state_->routed_kernel_context == nullptr) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Routed Expert launch arguments violate v1 bounds");
  }
  const auto& kernel = state_->catalog.kernel;
  const auto* descriptor = launch.descriptor;
  const auto* domain = launch.domain;
  const auto after_expert =
      static_cast<std::uint64_t>(domain->expert_id_start) +
      static_cast<std::uint64_t>(domain->expert_count);
  if (descriptor->kernel_id == nullptr || descriptor->target_sm == nullptr ||
      std::string_view(descriptor->kernel_id) != kernel.kernel_id ||
      std::string_view(descriptor->target_sm) != kernel.target_sm ||
      domain->expert_count == 0 ||
      after_expert >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::uint32_t>::max()) +
              1ULL ||
      launch.workspace_bytes < descriptor->workspace_bytes ||
      (descriptor->workspace_bytes != 0 &&
       (launch.workspace == nullptr || descriptor->workspace_alignment == 0 ||
        (descriptor->workspace_alignment &
         (descriptor->workspace_alignment - 1)) != 0 ||
        reinterpret_cast<std::uintptr_t>(launch.workspace) %
                descriptor->workspace_alignment !=
            0))) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Routed Expert launch differs from package/node bounds");
  }
  {
    std::lock_guard validation_lock(state_->routed_validation_mutex);
    if (std::none_of(state_->validated_routed_nodes.begin(),
                     state_->validated_routed_nodes.end(),
                     [descriptor, domain](const auto& accepted) {
                       return matches(accepted, *descriptor, *domain);
                     })) {
      throw RuntimeError(
          RuntimeErrorCode::unsupported_kernel,
          "Routed Expert node has no activation-time validation receipt");
    }
  }
  auto& context = state_->store->demand(demand_slot_);
  std::uint64_t row_epoch = 0;
  for (std::size_t route_index = 0; route_index < launch.route_count;
       ++route_index) {
    const auto& route = launch.routes[route_index];
    if (route.layer_id != domain->layer_id ||
        route.expert_id < domain->expert_id_start ||
        static_cast<std::uint64_t>(route.expert_id) >= after_expert) {
      throw RuntimeError(RuntimeErrorCode::unavailable_expert,
                         "Routed Expert binding is outside its domain");
    }
    if (route.page_index >= context.entry_by_page.size()) {
      throw RuntimeError(
          RuntimeErrorCode::stale_completion,
          "Routed Expert binding is absent or has a stale generation");
    }
    const auto entry_index = context.entry_by_page[route.page_index];
    if (entry_index == detail::no_index || entry_index >= context.count) {
      throw RuntimeError(
          RuntimeErrorCode::stale_completion,
          "Routed Expert binding is absent or has a stale generation");
    }
    const auto& leased = context.entries[entry_index];
    if (leased.key.layer_id != route.layer_id ||
        leased.key.expert_id != route.expert_id ||
        leased.page_index != route.page_index ||
        leased.generation != route.expected_generation ||
        leased.device_block != route.device_block ||
        leased.block_bytes != route.block_bytes) {
      throw RuntimeError(
          RuntimeErrorCode::stale_completion,
          "Routed Expert binding is absent or has a stale generation");
    }
    if (route_index % domain->top_k == 0) {
      ++context.route_epoch;
      if (context.route_epoch == 0) {
        std::fill(context.route_seen_epoch.begin(),
                  context.route_seen_epoch.end(), 0);
        ++context.route_epoch;
      }
      row_epoch = context.route_epoch;
    }
    if (context.route_seen_epoch[route.page_index] == row_epoch) {
      throw RuntimeError(
          RuntimeErrorCode::unavailable_expert,
          "Routed Expert launch repeats an Expert within one token");
    }
    context.route_seen_epoch[route.page_index] = row_epoch;
  }
  const auto status = kernel.launch_routed(state_->routed_kernel_context,
                                            &launch);
  if (status == static_cast<std::int32_t>(KernelStatusV1::success)) return;
  if (status == static_cast<std::int32_t>(KernelStatusV1::invalid_launch) ||
      status == static_cast<std::int32_t>(
                    KernelStatusV1::incompatible_descriptor)) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Routed Expert Plugin rejected the launch contract");
  }
  if (status == static_cast<std::int32_t>(KernelStatusV1::launch_failure)) {
    throw RuntimeError(RuntimeErrorCode::kernel_launch_failure,
                       "Routed Expert Plugin launch failed");
  }
  throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                     "Routed Expert Plugin returned an unknown status");
}

void ExpertLeaseSet::launch(const std::size_t demand_index, const void* input,
                            void* output, const std::size_t tokens,
                            void* stream) const {
  if (state_ == nullptr || demand_index >= state_->store->demand(demand_slot_).count ||
      input == nullptr || output == nullptr || tokens == 0 ||
      tokens > state_->catalog.kernel.max_tokens ||
      state_->catalog.kernel.launch_expert == nullptr) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Expert Lease launch arguments violate package bounds");
  }
  const auto& leased = state_->store->demand(demand_slot_).entries[demand_index];
  if (leased.device_block == nullptr) {
    throw RuntimeError(RuntimeErrorCode::unavailable_expert,
                       "Expert Lease entry is absent (resident-only key not resident)");
  }
  const auto workspace_stride = checked_product(
      state_->catalog.kernel.workspace_bytes_per_token,
      state_->catalog.kernel.max_tokens, "per-launch workspace");
  auto* workspace =
      workspace_stride == 0
          ? nullptr
          : static_cast<std::byte*>(state_->workspaces) +
                (demand_slot_ * state_->slots() + demand_index) * workspace_stride;
  const ExpertLaunch launch{
      state_->device_pages,
      leased.page_index,
      leased.generation,
      input,
      output,
      workspace,
      tokens,
      stream};
  if (state_->catalog.kernel.launch_expert(&launch) != 0) {
    throw RuntimeError(RuntimeErrorCode::kernel_launch_failure,
                       "Kernel Plugin Expert launch failed");
  }
}

DemandMetrics ExpertLeaseSet::metrics() const noexcept {
  if (state_ == nullptr) return DemandMetrics{};
  const auto& demand = state_->store->demand(demand_slot_);
  return DemandMetrics{demand.read_count, demand.read_bytes, demand.io_elapsed_ns};
}

std::span<const FaultReadMetric> ExpertLeaseSet::read_metrics() const noexcept {
  if (state_ == nullptr) return {};
  const auto& demand = state_->store->demand(demand_slot_);
  return {demand.read_metrics.data(), demand.read_count};
}

bool ExpertLeaseSet::empty() const noexcept {
  return state_ == nullptr || state_->store->demand(demand_slot_).count == 0;
}

void ExpertLeaseSet::release() {
  if (state_ == nullptr) return;
  state_->store->release(demand_slot_);
  state_.reset();
}

// ------------------------------------------------------------- Prefetch --

ExpertPrefetch::ExpertPrefetch(std::shared_ptr<detail::RuntimeState> state,
                               const std::uint32_t index,
                               const std::uint32_t generation) noexcept
    : state_(std::move(state)), index_(index), generation_(generation) {}

ExpertPrefetch::~ExpertPrefetch() noexcept {
  if (state_ != nullptr) state_->store->drop_prefetch({index_, generation_});
}

ExpertPrefetch::ExpertPrefetch(ExpertPrefetch&& other) noexcept
    : state_(std::move(other.state_)), index_(other.index_), generation_(other.generation_) {}

ExpertPrefetch& ExpertPrefetch::operator=(ExpertPrefetch&& other) noexcept {
  if (this != &other) {
    if (state_ != nullptr) state_->store->drop_prefetch({index_, generation_});
    state_ = std::move(other.state_);
    index_ = other.index_;
    generation_ = other.generation_;
  }
  return *this;
}

PrefetchStatus ExpertPrefetch::status() const {
  if (state_ == nullptr) return PrefetchStatus{0, 0, 0, 0, 0, 0, 0, true};
  return state_->store->prefetch_status({index_, generation_});
}

PrefetchStatus ExpertPrefetch::wait() {
  if (state_ == nullptr) return PrefetchStatus{0, 0, 0, 0, 0, 0, 0, true};
  NvtxRange range("expert_prefetch_wait");
  return state_->store->wait_prefetch({index_, generation_});
}

// ---------------------------------------------------------- activation --

std::unique_ptr<PackageRuntime> PackageRuntime::activate(
    const std::filesystem::path& activation_manifest,
    KernelRegistry& kernels) {
  return detail::PackageRuntimeActivation::activate(
      detail::load_package_catalog(activation_manifest, kernels));
}

std::uint64_t detail::PackageRuntimeActivation::known_allocation_bytes(const PackageCatalog& catalog) {
  const auto multiply = [](std::uint64_t count, std::uint64_t bytes) {
    if (count != 0 && bytes > UINT64_MAX / count) {
      throw RuntimeError(RuntimeErrorCode::resource_exhausted, "PackageRuntime allocation size overflows");
    }
    return count * bytes;
  };
  std::uint64_t total = sizeof(RuntimeState) + sizeof(ExpertStore);
  const auto add = [&](std::uint64_t bytes) {
    if (bytes > UINT64_MAX - total) {
      throw RuntimeError(RuntimeErrorCode::resource_exhausted, "PackageRuntime allocation sum overflows");
    }
    total += bytes;
  };
  const std::uint64_t slots = catalog.settings.arena_slots + catalog.settings.stream_slots;
  add(multiply(slots, catalog.kernel.slot_bytes));
  add(catalog.kernel.alignment - 1);
  add(multiply(catalog.experts.size(), sizeof(DevicePageEntry)));
  add(StoreLedger::bytes(catalog.settings, catalog.experts.size()));
  // Native routed kernels use ModelRuntime's node workspace, not a second
  // per-demand/per-slot workspace. This is a lower-bound payload preflight,
  // not a full allocator/CUDA-context/Plugin memory ledger.
  if (catalog.kernel.launch_expert != nullptr) {
    add(multiply(multiply(catalog.settings.demand_slots, slots),
                 multiply(catalog.kernel.workspace_bytes_per_token, catalog.kernel.max_tokens)));
  }
  return total;
}

std::unique_ptr<PackageRuntime> detail::PackageRuntimeActivation::activate(PackageCatalog catalog) {
  auto state = std::make_shared<RuntimeState>(std::move(catalog));
  return std::unique_ptr<PackageRuntime>(new PackageRuntime(std::move(state)));
}

PackageRuntime::PackageRuntime(
    std::shared_ptr<detail::RuntimeState> state) noexcept
    : state_(std::move(state)) {}

PackageRuntime::~PackageRuntime() { shutdown(); }

// --------------------------------------------------------------- demand --

ExpertLeaseSet PackageRuntime::acquire_set(const std::span<const ExpertKey> keys,
                                           const ExpertAdmission admission) {
  auto state = state_;
  {
    std::lock_guard validation_lock(state->routed_validation_mutex);
    state->routed_validation_sealed = true;
  }
  NvtxRange range("expert_acquire_set");
  const auto context = state->store->acquire(keys, admission, true);
  return ExpertLeaseSet(std::move(state), context);
}

ExpertLeaseSet PackageRuntime::acquire_set(const std::span<const ExpertKey> keys,
                                           const std::size_t required,
                                           const ExpertAdmission admission) {
  auto state = state_;
  {
    std::lock_guard validation_lock(state->routed_validation_mutex);
    state->routed_validation_sealed = true;
  }
  NvtxRange range("expert_acquire_set");
  const auto context = state->store->acquire(keys, admission, true, required);
  return ExpertLeaseSet(std::move(state), context);
}

ExpertLeaseSet PackageRuntime::acquire_resident(const std::span<const ExpertKey> keys) noexcept {
  auto state = state_;
  {
    std::lock_guard validation_lock(state->routed_validation_mutex);
    state->routed_validation_sealed = true;
  }
  const auto context = state->store->acquire_resident(keys);
  if (context == detail::no_index) return {};
  return ExpertLeaseSet(std::move(state), context);
}

ExpertPrefetch PackageRuntime::prefetch(const std::span<const ExpertKey> keys,
                                        const ExpertAdmission admission) {
  const auto id = state_->store->prefetch(keys, admission);
  return ExpertPrefetch(state_, id.index, id.generation);
}

LeasedExpert PackageRuntime::acquire_stream(const ExpertKey key) {
  {
    std::lock_guard validation_lock(state_->routed_validation_mutex);
    state_->routed_validation_sealed = true;
  }
  NvtxRange range("expert_acquire_stream");
  return state_->store->acquire_stream(key);
}

bool PackageRuntime::try_acquire_stream(const ExpertKey key, LeasedExpert& out) {
  {
    std::lock_guard validation_lock(state_->routed_validation_mutex);
    state_->routed_validation_sealed = true;
  }
  return state_->store->try_acquire_stream(key, out);
}

std::size_t PackageRuntime::acquire_stream_any(const std::span<const ExpertKey> pending,
                                               LeasedExpert& out) {
  {
    std::lock_guard validation_lock(state_->routed_validation_mutex);
    state_->routed_validation_sealed = true;
  }
  NvtxRange range("expert_acquire_stream_any");
  return state_->store->acquire_stream_any(pending, out);
}

void PackageRuntime::release_stream_layer(const std::uint32_t layer_id) noexcept {
  state_->store->release_stream_layer(layer_id);
}

void PackageRuntime::start_prewarm() { state_->store->start_prewarm(); }

void PackageRuntime::wait_prewarm() {
  NvtxRange range("expert_prewarm_wait");
  state_->store->wait_prewarm();
}

void PackageRuntime::set_stream_read_limit(const std::size_t max_in_flight) noexcept {
  state_->store->set_stream_read_limit(max_in_flight);
}

std::size_t PackageRuntime::speculate(const std::span<const ExpertKey> candidates,
                                      const std::size_t cap) {
  return state_->store->speculate(candidates, cap);
}

std::size_t PackageRuntime::speculate_prefill(const std::span<const ExpertKey> candidates,
                                              const std::size_t cap) {
  return state_->store->speculate(candidates, cap, true);
}

void PackageRuntime::set_speculation_chunks(const std::size_t chunks) {
  state_->store->set_speculation_chunks(chunks);
}

void PackageRuntime::set_prefill_lfu(const double score) { state_->store->set_prefill_lfu(score); }

void PackageRuntime::set_eviction(const ExpertEviction policy, const double half_life_tokens) {
  state_->store->set_eviction(
      policy == ExpertEviction::lfu ? detail::EvictionPolicy::lfu : detail::EvictionPolicy::lru,
      half_life_tokens);
}

// ------------------------------------------------------ resident windows --

ResidentExpertWindow PackageRuntime::prepare_resident_window(
    const ResidentNodeDescriptorV1& node, const RoutedDomainDescriptorV1& domain,
    const std::size_t max_additional_bytes) {
  auto state = state_;
  if (state->store->shutting_down()) {
    throw RuntimeError(RuntimeErrorCode::shutting_down, "Resident Window preparation after shutdown");
  }
  const auto& extension = state->catalog.kernel.resident_routed;
  const auto end = static_cast<std::uint64_t>(domain.expert_id_start) + domain.expert_count;
  if (!extension.allocation_bound || !extension.create || !extension.destroy || !extension.launch ||
      !domain.expert_count || !domain.top_k || domain.top_k > domain.expert_count || end > (1ULL << 32) ||
      domain.expert_count > state->catalog.settings.arena_slots) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Resident Window requires a supported complete bounded domain");
  }
  // Node validation is a separate activation phase. Requiring its existing
  // receipt keeps this additional-allocation bound independent of descriptor
  // strings/copies, and lets callers admit every node before the first Lease.
  {
    std::lock_guard lock(state->routed_validation_mutex);
    if (std::none_of(state->validated_routed_nodes.begin(), state->validated_routed_nodes.end(),
                    [&](const auto& accepted) { return matches(accepted, node, domain); })) {
      throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                         "validate the node before preparing its Resident Window");
    }
  }
  const auto native_bytes = extension.allocation_bound(state->routed_kernel_context, &node, &domain);
  const auto arrays = checked_product(domain.expert_count,
      sizeof(ExpertKey) + sizeof(RoutedExpertBindingV1), "Resident Window preparation");
  constexpr auto owner_bytes = sizeof(detail::ResidentWindowState);
  if (!native_bytes || max_additional_bytes < owner_bytes ||
      arrays > max_additional_bytes - owner_bytes ||
      native_bytes > max_additional_bytes - owner_bytes - arrays) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       "Resident Window exceeds its reserved preparation budget");
  }
  std::vector<ExpertKey> keys(domain.expert_count);
  std::vector<RoutedExpertBindingV1> bindings(domain.expert_count);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    keys[i] = {domain.layer_id, static_cast<std::uint32_t>(domain.expert_id_start + i)};
  }
  {
    std::lock_guard validation_lock(state->routed_validation_mutex);
    state->routed_validation_sealed = true;
  }
  auto window = std::make_unique<detail::ResidentWindowState>();
  window->runtime = state;
  window->domain = domain;
  // Preparation, not online demand: every Expert must already be ready. The
  // store pins them atomically or fails without any read.
  try {
    window->lease = ExpertLeaseSet(state, state->store->acquire(keys, ExpertAdmission::cache, false));
  } catch (const RuntimeError& error) {
    if (error.code() != RuntimeErrorCode::unavailable_expert) throw;
    throw RuntimeError(RuntimeErrorCode::unavailable_expert,
                       "Resident Window domain is not already completely ready");
  }
  const auto leased = window->lease.experts();
  if (leased.size() != keys.size() || window->lease.metrics().filesystem_reads != 0) {
    throw RuntimeError(RuntimeErrorCode::stale_completion, "Resident Window Lease is incomplete");
  }
  for (std::size_t i = 0; i < leased.size(); ++i) {
    const auto& expert = leased[i];
    const auto& page = state->device_pages[expert.page_index];
    if (expert.key != keys[i] || page.ready != 1 || page.generation != expert.generation ||
        page.address != reinterpret_cast<std::uintptr_t>(expert.device_block)) {
      throw RuntimeError(RuntimeErrorCode::stale_completion, "Resident Window binding is stale");
    }
    bindings[i] = {expert.key.layer_id, expert.key.expert_id, expert.page_index,
                   expert.generation, expert.device_block, expert.block_bytes};
  }
  {
    std::lock_guard lock(state->routed_validation_mutex);
    const auto found = std::find_if(state->validated_routed_nodes.begin(), state->validated_routed_nodes.end(),
        [&](const auto& accepted) { return matches(accepted, node, domain); });
    if (found == state->validated_routed_nodes.end()) {
      throw RuntimeError(RuntimeErrorCode::unsupported_kernel, "Resident Window node was not admitted");
    }
    window->validation_index = static_cast<std::size_t>(found - state->validated_routed_nodes.begin());
  }
  const ResidentRoutedWindowV1 request{&node, &domain, bindings.data(), bindings.size(),
      state->device_pages, state->catalog.experts.size(), native_bytes};
  const char* reason = nullptr;
  window->instance = extension.create(state->routed_kernel_context, &request, &reason);
  if (!window->instance) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
        "Resident Window Plugin preparation failed: " + std::string(reason ? reason : "unspecified"));
  }
  if (state->store->shutting_down()) {
    throw RuntimeError(RuntimeErrorCode::shutting_down, "Resident Window stopped during preparation");
  }
  return ResidentExpertWindow(std::move(window));
}

DeviceArenaCopyReceipt PackageRuntime::copy_resident_arena_to_device(
    const std::size_t max_additional_bytes) {
  auto state = state_;
  // Block a first acquire sealing the validated nodes while placing.
  std::lock_guard validation_lock(state->routed_validation_mutex);
  if (state->store->shutting_down()) {
    throw RuntimeError(RuntimeErrorCode::shutting_down,
                       "device Arena placement after shutdown");
  }
  const auto counters = state->store->counters();
  const auto& arena = counters.arena;
  if (state->device_arena_allocation || state->routed_validation_sealed ||
      counters.acquisitions != 0 || !state->store->idle() ||
      state->catalog.settings.stream_slots != 0 || arena.ready != arena.pages ||
      arena.pages == 0 || arena.slots < arena.pages) {
    throw RuntimeError(RuntimeErrorCode::incompatible_package,
                       "device Arena placement requires an unused fully resident pool");
  }
  constexpr std::size_t verification_bytes = 65536;
  const auto bytes = checked_product(arena.slots, arena.slot_bytes, "device Arena");
  const auto padding = state->catalog.kernel.alignment - 1;
  if (max_additional_bytes < verification_bytes ||
      padding > max_additional_bytes - verification_bytes ||
      bytes > max_additional_bytes - verification_bytes - padding) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       "device Arena copy exceeds reserved activation budget");
  }
  const auto allocation_bytes = bytes + padding;
  const auto old_base = state->store->device_base();
  for (std::size_t i = 0; i < arena.pages; ++i) {
    const auto page = state->store->page(i);
    const auto& device = state->device_pages[i];
    if (page.state != PageState::ready || page.slot >= arena.slots ||
        device.ready != 1 || device.generation != page.generation ||
        device.address != old_base + page.slot * arena.slot_bytes) {
      throw RuntimeError(RuntimeErrorCode::stale_completion,
                         "device Arena placement found inconsistent Page Table");
    }
  }
  void* allocation = nullptr;
  ScopeExit cleanup([&]() noexcept {
    if (allocation && cudaFree(allocation) != cudaSuccess) std::terminate();
  });
  cuda_require(cudaMalloc(&allocation, allocation_bytes), "cudaMalloc device Arena copy");
  const auto raw = reinterpret_cast<std::uintptr_t>(allocation);
  if (!raw || raw > std::numeric_limits<std::uintptr_t>::max() - allocation_bytes) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       "invalid device Arena allocation span");
  }
  const auto address = (raw + padding) & ~static_cast<std::uintptr_t>(padding);
  auto* device = reinterpret_cast<void*>(address);
  cuda_require(cudaMemcpy(device, state->arena, bytes, cudaMemcpyHostToDevice),
               "upload verified device Arena");
  std::array<std::byte, verification_bytes> observed{};
  for (std::size_t offset = 0; offset < bytes; offset += observed.size()) {
    const auto count = std::min(observed.size(), bytes - offset);
    cuda_require(cudaMemcpy(observed.data(), reinterpret_cast<void*>(address + offset),
                            count, cudaMemcpyDeviceToHost), "verify device Arena copy");
    if (std::memcmp(observed.data(), static_cast<const std::byte*>(state->arena) + offset, count) != 0) {
      throw RuntimeError(RuntimeErrorCode::io_failure, "device Arena copy differs");
    }
  }
  // No throwing operations or allocation after this point. All pages remain
  // ready forever in this fully resident mode; acquire cannot cause eviction.
  for (std::size_t i = 0; i < arena.pages; ++i) {
    auto& page = state->device_pages[i];
    stage_device_page(page, address + (page.address - old_base), page.generation);
    publish_device_page(page);
  }
  state->store->rebase_device(address);
  state->device_arena = device;
  state->device_arena_allocation = allocation;
  cleanup.dismiss();
  return {bytes, allocation_bytes, true};
}

ExpertPoolRuntimeContractV1 PackageRuntime::contract() const noexcept {
  const auto& kernel = state_->catalog.kernel;
  return ExpertPoolRuntimeContractV1{
      kernel.kernel_id,
      kernel.target_sm,
      kernel.quantization_id,
      kernel.alignment,
      kernel.slot_bytes,
      kernel.workspace_bytes_per_token,
      kernel.max_tokens,
      kernel.launch_routed != nullptr,
  };
}

void PackageRuntime::validate_routed_node(
    const ResidentNodeDescriptorV1& node,
    const RoutedDomainDescriptorV1& domain) const {
  const auto& kernel = state_->catalog.kernel;
  if (kernel.validate_routed_node == nullptr ||
      state_->routed_kernel_context == nullptr || node.kernel_id == nullptr ||
      node.target_sm == nullptr ||
      std::string_view(node.kernel_id) != kernel.kernel_id ||
      std::string_view(node.target_sm) != kernel.target_sm ||
      domain.expert_count == 0 ||
      domain.top_k == 0) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Routed Expert node differs from package contract");
  }
  std::lock_guard validation_lock(state_->routed_validation_mutex);
  if (std::any_of(state_->validated_routed_nodes.begin(),
                  state_->validated_routed_nodes.end(),
                  [&node, &domain](const auto& accepted) {
                    return matches(accepted, node, domain);
                  })) {
    return;
  }
  if (state_->routed_validation_sealed) {
    throw RuntimeError(
        RuntimeErrorCode::unsupported_kernel,
        "Routed Expert node validation is closed after online use begins");
  }
  auto receipt = copy_validated_routed_node(node, domain);
  const char* reason = nullptr;
  if (!kernel.validate_routed_node(state_->routed_kernel_context, &node,
                                   &domain, &reason)) {
    throw RuntimeError(
        RuntimeErrorCode::unsupported_kernel,
        "Routed Expert Plugin rejected node descriptor: " +
            std::string(reason == nullptr ? "unspecified reason" : reason));
  }
  state_->validated_routed_nodes.push_back(std::move(receipt));
}

void PackageRuntime::shutdown() noexcept {
  if (state_ == nullptr) return;
  state_->store->shutdown();
}

RuntimeSnapshot PackageRuntime::snapshot() const {
  const auto store = state_->store->counters();
  const auto& arena = store.arena;
  const auto& settings = state_->catalog.settings;
  std::string_view io_mode;
  switch (settings.io_mode) {
    case detail::IoMode::direct_pread:
      io_mode = "direct-pread";
      break;
    case detail::IoMode::io_uring_direct:
      io_mode = "io-uring-direct";
      break;
  }
  RuntimeSnapshot result{};
  result.packages = state_->catalog.packages.size();
  result.expert_pages = state_->catalog.experts.size();
  result.open_files = state_->catalog.packages.size();
  result.arena_slots = state_->slots();
  result.arena_slot_bytes = state_->catalog.kernel.slot_bytes;
  result.demand_slots = settings.demand_slots;
  result.queue_depth = settings.queue_depth;
  result.activation_prewarm_reads = store.prewarm_completed;
  result.activation_prewarm_ns = store.prewarm_done ? store.prewarm_ns : 0;
  result.ready_pages = arena.ready;
  result.pinned_pages = arena.pinned;
  result.loading_pages = arena.loading;
  result.acquisitions = store.acquisitions;
  result.faults = arena.faults;
  result.coalesced_faults = store.coalesced;
  result.filesystem_reads = store.reads_completed;
  result.filesystem_bytes = store.bytes_read;
  result.last_io_elapsed_ns = store.last_stall_ns;
  result.io_mode = io_mode;
  result.fixed_files = state_->fixed_files;
  result.fixed_buffers = state_->fixed_buffers;
  result.arena_write_combined = state_->arena_allocation != nullptr;
  result.cache_slots = arena.cache_slots;
  result.ring_slots = arena.ring_slots;
  result.queued_pages = arena.queued;
  result.cache_hits = store.cache_hits;
  result.ring_hits = store.ring_hits;
  result.cache_misses = store.cache_misses;
  result.stream_misses = store.stream_misses;
  result.stall_ns = store.stall_ns;
  result.read_failures = store.read_failures;
  result.promotions = arena.promotions;
  result.cache_evictions = arena.evictions;
  result.ring_recycles = arena.recycles;
  result.ring_steals = arena.steals;
  result.prefetch_requested = store.prefetch_requested;
  result.prefetch_present = store.prefetch_present;
  result.prefetch_in_flight = store.prefetch_in_flight;
  result.prefetch_rejected = store.prefetch_rejected;
  result.prefetch_issued = store.prefetch_issued;
  result.prefetch_completed = store.prefetch_completed;
  result.prefetch_failed = store.prefetch_failed;
  result.prewarm_planned = store.prewarm_planned;
  result.prewarm_done = store.prewarm_done;
  result.bulk_in_flight = store.bulk_in_flight;
  result.stream_read_limit = store.stream_read_limit;
  result.counters = store.stats;
  return result;
}

}  // namespace mirage
