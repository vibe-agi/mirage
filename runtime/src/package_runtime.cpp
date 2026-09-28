#include "mirage/package_runtime.hpp"

#include "runtime_state.hpp"
#include "sha256.hpp"

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace mirage {
namespace {

constexpr std::size_t no_index = std::numeric_limits<std::size_t>::max();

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

const detail::ExpertRecord* find_expert(
    const detail::PackageCatalog& catalog, const ExpertKey key) {
  const auto iterator = std::lower_bound(
      catalog.experts.begin(), catalog.experts.end(), key,
      [](const detail::ExpertRecord& record, const ExpertKey expected) {
        return record.key < expected;
      });
  return iterator == catalog.experts.end() || iterator->key != key
             ? nullptr
             : &*iterator;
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

bool digest_matches(const std::span<const std::byte> payload,
                    const std::string_view expected) {
  detail::Sha256 digest;
  digest.update(payload.data(), payload.size());
  const auto bytes = digest.finish();
  constexpr char digits[] = "0123456789abcdef";
  if (expected.size() != bytes.size() * 2) return false;
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    const auto value = std::to_integer<unsigned char>(bytes[index]);
    if (expected[index * 2] != digits[value >> 4U] ||
        expected[index * 2 + 1] != digits[value & 0x0fU]) {
      return false;
    }
  }
  return true;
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

RuntimeError::RuntimeError(const RuntimeErrorCode code, std::string message)
    : std::runtime_error(std::move(message)), code_(code) {}

namespace detail {

RuntimeState::RuntimeState(PackageCatalog input_catalog)
    : catalog(std::move(input_catalog)) {
  const auto arena_bytes =
      checked_product(catalog.settings.arena_slots, catalog.kernel.slot_bytes,
                      "Arena");
  const auto workspace_bytes =
      catalog.kernel.launch_expert == nullptr
          ? 0
          : checked_product(
                checked_product(catalog.settings.demand_slots,
                                catalog.settings.arena_slots,
                                "Demand workspace slots"),
                checked_product(catalog.kernel.workspace_bytes_per_token,
                                catalog.kernel.max_tokens,
                                "per-launch workspace"),
                "workspace");
  const auto page_table_bytes = checked_product(
      catalog.experts.size(), sizeof(DevicePageEntry), "Page Table");
  try {
    if (::posix_memalign(&arena, catalog.kernel.alignment, arena_bytes) != 0) {
      throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                         "Arena allocation failed");
    }
    std::memset(arena, 0, arena_bytes);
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
    cuda_require(cudaHostRegister(arena, arena_bytes, cudaHostRegisterMapped),
                 "cudaHostRegister Arena");
    arena_registered = true;
    cuda_require(cudaHostGetDevicePointer(&device_arena, arena, 0),
                 "cudaHostGetDevicePointer Arena");
    cuda_require(cudaMallocManaged(&device_pages, page_table_bytes),
                 "cudaMallocManaged Page Table");
    std::memset(device_pages, 0, page_table_bytes);
    if (workspace_bytes != 0) {
      cuda_require(cudaMalloc(&workspaces, workspace_bytes),
                   "cudaMalloc demand workspaces");
    }
    arena_metadata = std::make_unique<ExpertArena>(
        catalog.experts.size(), catalog.settings.arena_slots,
        catalog.kernel.slot_bytes);
    demands.resize(catalog.settings.demand_slots);
    for (auto& demand : demands) {
      demand.entries.resize(catalog.settings.arena_slots);
      demand.entry_by_page.assign(catalog.experts.size(), no_index);
      demand.lease_by_page.assign(catalog.experts.size(), no_index);
      demand.route_seen_epoch.assign(catalog.experts.size(), 0);
      demand.leases.resize(catalog.settings.arena_slots);
      demand.reservations.resize(catalog.settings.arena_slots);
      demand.pages.resize(catalog.settings.arena_slots);
      demand.original_pages.resize(catalog.settings.arena_slots);
      demand.faults.resize(catalog.settings.arena_slots);
      demand.reads.resize(catalog.settings.arena_slots);
      demand.completions.resize(catalog.settings.arena_slots);
      demand.read_metrics.resize(catalog.settings.arena_slots);
    }
    io_engine = create_io_engine(catalog.settings, catalog.packages, arena,
                                 arena_bytes);
    fixed_files = io_engine->fixed_files();
    fixed_buffers = io_engine->fixed_buffers();
  } catch (...) {
    io_engine.reset();
    if (routed_kernel_context != nullptr &&
        catalog.kernel.destroy_routed != nullptr) {
      catalog.kernel.destroy_routed(routed_kernel_context);
    }
    routed_kernel_context = nullptr;
    if (workspaces != nullptr) cudaFree(workspaces);
    if (device_pages != nullptr) cudaFree(device_pages);
    if (arena_registered) cudaHostUnregister(arena);
    std::free(arena);
    workspaces = nullptr;
    device_pages = nullptr;
    arena = nullptr;
    arena_registered = false;
    throw;
  }
}

RuntimeState::~RuntimeState() {
  io_engine.reset();
  if (routed_kernel_context != nullptr &&
      catalog.kernel.destroy_routed != nullptr) {
    catalog.kernel.destroy_routed(routed_kernel_context);
  }
  routed_kernel_context = nullptr;
  if (device_arena_allocation != nullptr &&
      cudaFree(device_arena_allocation) != cudaSuccess) std::terminate();
  if (workspaces != nullptr) cudaFree(workspaces);
  if (device_pages != nullptr) cudaFree(device_pages);
  if (arena_registered) cudaHostUnregister(arena);
  std::free(arena);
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
void ResidentExpertWindow::launch(const ResidentLaunchV1& launch, void* device_status) const {
  if (!state_ || !launch.descriptor || !device_status ||
      (launch.device_position && !state_->runtime->catalog.kernel.resident_routed.supports_device_position) ||
      reinterpret_cast<std::uintptr_t>(device_status) % alignof(std::uint32_t) != 0 ||
      reinterpret_cast<std::uintptr_t>(device_status) > UINTPTR_MAX - sizeof(std::uint32_t) ||
      !launch.tokens || launch.tokens > state_->runtime->catalog.kernel.max_tokens || !launch.stream ||
      !matches(state_->runtime->validated_routed_nodes[state_->validation_index],
               *launch.descriptor, state_->domain)) {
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
  const auto& demand = state_->demands[demand_slot_];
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
  auto& context = state_->demands[demand_slot_];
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
    if (entry_index == no_index || entry_index >= context.count) {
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
  if (state_ == nullptr || demand_index >= state_->demands[demand_slot_].count ||
      input == nullptr || output == nullptr || tokens == 0 ||
      tokens > state_->catalog.kernel.max_tokens) {
    throw RuntimeError(RuntimeErrorCode::unsupported_kernel,
                       "Expert Lease launch arguments violate package bounds");
  }
  const auto& leased = state_->demands[demand_slot_].entries[demand_index];
  const auto workspace_stride = checked_product(
      state_->catalog.kernel.workspace_bytes_per_token,
      state_->catalog.kernel.max_tokens, "per-launch workspace");
  auto* workspace =
      workspace_stride == 0
          ? nullptr
          : static_cast<std::byte*>(state_->workspaces) +
                (demand_slot_ * state_->catalog.settings.arena_slots +
                 demand_index) *
                    workspace_stride;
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
  const auto& demand = state_->demands[demand_slot_];
  std::uint64_t bytes = 0;
  for (std::size_t index = 0; index < demand.read_count; ++index) {
    bytes += demand.read_metrics[index].bytes;
  }
  return DemandMetrics{demand.read_count, bytes, demand.io_elapsed_ns};
}

std::span<const FaultReadMetric> ExpertLeaseSet::read_metrics() const noexcept {
  if (state_ == nullptr) return {};
  const auto& demand = state_->demands[demand_slot_];
  return {demand.read_metrics.data(), demand.read_count};
}

bool ExpertLeaseSet::empty() const noexcept {
  return state_ == nullptr || state_->demands[demand_slot_].count == 0;
}

void ExpertLeaseSet::release() {
  if (state_ == nullptr) return;
  auto& demand = state_->demands[demand_slot_];
  {
    std::lock_guard lock(state_->demand_mutex);
    for (std::size_t index = 0; index < demand.lease_count; ++index) {
      state_->arena_metadata->release(demand.leases[index]);
    }
    for (std::size_t index = 0; index < demand.count; ++index) {
      const auto page = demand.entries[index].page_index;
      if (page < demand.entry_by_page.size()) {
        demand.entry_by_page[page] = no_index;
      }
    }
    demand.count = 0;
    demand.lease_count = 0;
    demand.read_count = 0;
    demand.io_elapsed_ns = 0;
    demand.in_use = false;
  }
  state_->page_changed.notify_all();
  state_.reset();
}

std::unique_ptr<PackageRuntime> PackageRuntime::activate(
    const std::filesystem::path& activation_manifest,
    KernelRegistry& kernels) {
  return detail::PackageRuntimeActivation::activate(
      detail::load_package_catalog(activation_manifest, kernels));
}

std::uint64_t detail::PackageRuntimeActivation::known_allocation_bytes(const PackageCatalog& catalog) {
  const auto multiply = [](std::size_t count, std::size_t bytes) {
    return checked_product(count, bytes, "known PackageRuntime allocation");
  };
  std::uint64_t total = sizeof(RuntimeState) + sizeof(ExpertArena);
  const auto add = [&](std::uint64_t bytes) {
    if (bytes > UINT64_MAX - total) {
      throw RuntimeError(RuntimeErrorCode::resource_exhausted, "PackageRuntime allocation sum overflows");
    }
    total += bytes;
  };
  add(multiply(catalog.settings.arena_slots, catalog.kernel.slot_bytes));
  add(catalog.kernel.alignment - 1);
  add(multiply(catalog.experts.size(), sizeof(DevicePageEntry)));
  add(multiply(catalog.settings.demand_slots, sizeof(DemandContext)));
  const auto per_page = multiply(catalog.experts.size(), 2 * sizeof(std::size_t) + sizeof(std::uint64_t));
  const auto per_slot = multiply(catalog.settings.arena_slots,
      sizeof(LeasedExpert) + sizeof(LeaseToken) + sizeof(LoadingReservation) +
      2 * sizeof(std::size_t) + sizeof(FaultTicket) + sizeof(ReadRequest) +
      sizeof(ReadCompletion) + sizeof(FaultReadMetric));
  add(multiply(catalog.settings.demand_slots, per_page));
  add(multiply(catalog.settings.demand_slots, per_slot));
  // Native routed kernels use ModelRuntime's node workspace, not a second
  // per-demand/per-slot workspace. This is a lower-bound payload preflight,
  // not a full allocator/CUDA-context/Plugin/io_uring memory ledger.
  if (catalog.kernel.launch_expert != nullptr) {
    add(multiply(multiply(catalog.settings.demand_slots, catalog.settings.arena_slots),
                 multiply(catalog.kernel.workspace_bytes_per_token, catalog.kernel.max_tokens)));
  }
  return total;
}

std::unique_ptr<PackageRuntime> detail::PackageRuntimeActivation::activate(PackageCatalog catalog) {
  auto state = std::make_shared<RuntimeState>(std::move(catalog));
  auto runtime =
      std::unique_ptr<PackageRuntime>(new PackageRuntime(std::move(state)));
  const auto prewarm_blocks =
      runtime->state_->catalog.settings.prewarm_blocks;
  if (prewarm_blocks != 0) {
    std::vector<ExpertKey> prewarm;
    prewarm.reserve(prewarm_blocks);
    for (std::size_t index = 0; index < prewarm_blocks; ++index) {
      prewarm.push_back(runtime->state_->catalog.experts[index].key);
    }
    const auto started = std::chrono::steady_clock::now();
    NvtxRange prewarm_range("runtime_activation_io_prewarm");
    const auto receipt = runtime->prefetch(prewarm);
    const auto stopped = std::chrono::steady_clock::now();
    if (receipt.accepted != prewarm_blocks || receipt.rejected != 0 ||
        receipt.coalesced != 0) {
      throw RuntimeError(RuntimeErrorCode::io_failure,
                         "Runtime Activation I/O prewarm was incomplete");
    }
    runtime->state_->activation_prewarm_reads = receipt.accepted;
    runtime->state_->activation_prewarm_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(stopped - started)
            .count());
  }
  return runtime;
}

PackageRuntime::PackageRuntime(
    std::shared_ptr<detail::RuntimeState> state) noexcept
    : state_(std::move(state)) {}

PackageRuntime::~PackageRuntime() { shutdown(); }

ResidentExpertWindow PackageRuntime::prepare_resident_window(
    const ResidentNodeDescriptorV1& node, const RoutedDomainDescriptorV1& domain,
    const std::size_t max_additional_bytes) {
  auto state = state_;
  {
    std::lock_guard lock(state->demand_mutex);
    if (state->shutting_down) {
      throw RuntimeError(RuntimeErrorCode::shutting_down, "Resident Window preparation after shutdown");
    }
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
      sizeof(ExpertKey) + sizeof(LeaseToken) + sizeof(RoutedExpertBindingV1), "Resident Window preparation");
  constexpr auto owner_bytes = sizeof(detail::ResidentWindowState);
  if (!native_bytes || max_additional_bytes < owner_bytes ||
      arrays > max_additional_bytes - owner_bytes ||
      native_bytes > max_additional_bytes - owner_bytes - arrays) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       "Resident Window exceeds its reserved preparation budget");
  }
  std::vector<ExpertKey> keys(domain.expert_count);
  std::vector<LeaseToken> reservations;
  reservations.reserve(domain.expert_count);
  std::vector<RoutedExpertBindingV1> bindings(domain.expert_count);
  ScopeExit release_reservations([&]() noexcept {
    try { for (const auto& token : reservations) state->arena_metadata->release(token); }
    catch (...) { std::terminate(); }
  });
  {
    std::lock_guard lock(state->demand_mutex);
    if (state->shutting_down) {
      throw RuntimeError(RuntimeErrorCode::shutting_down, "Resident Window preparation after shutdown");
    }
    for (std::size_t i = 0; i < keys.size(); ++i) {
      keys[i] = {domain.layer_id, static_cast<std::uint32_t>(domain.expert_id_start + i)};
      const auto* record = find_expert(state->catalog, keys[i]);
      if (!record || !state->arena_metadata->ready(record->page_index)) {
        throw RuntimeError(RuntimeErrorCode::unavailable_expert,
                           "Resident Window domain is not already completely ready");
      }
      // Hold all original pages while acquiring the ordinary private Lease.
      // This prevents a concurrent demand from evicting a prechecked page and
      // accidentally turning preparation into I/O. No mutex spans acquire().
      reservations.push_back(state->arena_metadata->acquire_ready(record->page_index));
    }
  }
  auto window = std::make_unique<detail::ResidentWindowState>();
  window->runtime = state;
  window->domain = domain;
  window->lease = acquire(keys);
  if (window->lease.metrics().filesystem_reads != 0) {
    throw RuntimeError(RuntimeErrorCode::io_failure, "Resident Window unexpectedly performed I/O");
  }
  const auto leased = window->lease.experts();
  if (leased.size() != keys.size()) {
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
  {
    std::lock_guard lock(state->demand_mutex);
    if (state->shutting_down) {
      throw RuntimeError(RuntimeErrorCode::shutting_down, "Resident Window stopped during preparation");
    }
  }
  return ResidentExpertWindow(std::move(window));
}

DeviceArenaCopyReceipt PackageRuntime::copy_resident_arena_to_device(
    const std::size_t max_additional_bytes) {
  auto state = state_;
  // Block both a first acquire sealing the validated nodes and any prefetch
  // reserving an I/O destination. No in-flight work is allowed during placement.
  std::scoped_lock lock(state->routed_validation_mutex, state->demand_mutex);
  if (state->shutting_down) {
    throw RuntimeError(RuntimeErrorCode::shutting_down,
                       "device Arena placement after shutdown");
  }
  const auto resident = state->arena_metadata->snapshot();
  if (state->device_arena_allocation || state->routed_validation_sealed ||
      state->acquisitions.load() != 0 || resident.ready != resident.pages ||
      resident.pages == 0 || resident.slots < resident.pages ||
      resident.loading != 0 || resident.pinned != 0 ||
      std::any_of(state->demands.begin(), state->demands.end(),
                  [](const auto& demand) { return demand.in_use; })) {
    throw RuntimeError(RuntimeErrorCode::incompatible_package,
                       "device Arena placement requires an unused fully resident pool");
  }
  constexpr std::size_t verification_bytes = 65536;
  const auto bytes = checked_product(resident.slots, resident.slot_bytes, "device Arena");
  const auto padding = state->catalog.kernel.alignment - 1;
  if (max_additional_bytes < verification_bytes ||
      padding > max_additional_bytes - verification_bytes ||
      bytes > max_additional_bytes - verification_bytes - padding) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       "device Arena copy exceeds reserved activation budget");
  }
  const auto allocation_bytes = bytes + padding;
  const auto old_base = reinterpret_cast<std::uintptr_t>(state->device_arena);
  for (std::size_t i = 0; i < resident.pages; ++i) {
    const auto page = state->arena_metadata->page_snapshot(i);
    const auto& device = state->device_pages[i];
    if (page.state != PageState::ready || page.slot >= resident.slots ||
        device.ready != 1 || device.generation != page.generation ||
        device.address != old_base + page.slot * resident.slot_bytes) {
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
  for (std::size_t i = 0; i < resident.pages; ++i) {
    auto& page = state->device_pages[i];
    stage_device_page(page, address + (page.address - old_base), page.generation);
    publish_device_page(page);
  }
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
  {
    std::lock_guard lock(state_->demand_mutex);
    state_->shutting_down = true;
  }
  state_->page_changed.notify_all();
}

ExpertLeaseSet PackageRuntime::acquire(
    const std::span<const ExpertKey> demand) {
  return acquire(demand, {});
}

ExpertLeaseSet PackageRuntime::acquire(
    const std::span<const ExpertKey> demand, ExpertReadyObserver observer) {
  if ((observer.ready == nullptr) != (observer.quiesce == nullptr)) {
    throw std::invalid_argument("progressive acquire requires ready and quiesce callbacks");
  }
  auto state = state_;
  if (demand.empty() ||
      demand.size() > state->catalog.settings.arena_slots) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       "Demand Set size exceeds its bounded request storage");
  }
  {
    std::lock_guard validation_lock(state->routed_validation_mutex);
    state->routed_validation_sealed = true;
  }

  std::size_t context_index = state->demands.size();
  {
    std::lock_guard lock(state->demand_mutex);
    if (state->shutting_down) {
      throw RuntimeError(RuntimeErrorCode::shutting_down,
                         "PackageRuntime is shutting down");
    }
    for (std::size_t index = 0; index < state->demands.size(); ++index) {
      if (!state->demands[index].in_use) {
        context_index = index;
        state->demands[index].in_use = true;
        break;
      }
    }
  }
  if (context_index == state->demands.size()) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       "all bounded Demand slots are in use");
  }

  auto& context = state->demands[context_index];
  context.count = demand.size();
  context.lease_count = 0;
  context.read_count = 0;
  context.io_elapsed_ns = 0;
  std::size_t unique_pages = 0;
  std::size_t fault_count = 0;
  std::size_t reservation_count = 0;
  std::size_t claimed_reservations = 0;
  std::size_t resolved_count = 0;
  std::size_t published_faults = 0;

  const auto notify_leases = [&](const std::size_t begin) {
    if (observer.ready == nullptr || begin == context.lease_count) return;
    for (std::size_t i = begin; i < context.lease_count; ++i) {
      const auto& lease = context.leases[i];
      context.entries[i] = LeasedExpert{
          state->catalog.experts[lease.page].key, lease.page, lease.generation,
          static_cast<std::byte*>(state->device_arena) +
              lease.slot * state->catalog.kernel.slot_bytes,
          state->catalog.kernel.slot_bytes};
    }
    // No metadata mutex is held; these metadata entries are borrowed only for
    // this call. Real pins were acquired before anything becomes executable.
    observer.ready(observer.context,
        {context.entries.data() + begin, context.lease_count - begin});
  };

  const auto cleanup = [&]() noexcept {
    try {
      std::lock_guard lock(state->demand_mutex);
      for (std::size_t index = 0; index < context.lease_count; ++index) {
        try {
          state->arena_metadata->release(context.leases[index]);
        } catch (...) {
        }
        const auto page = context.leases[index].page;
        if (page < context.lease_by_page.size()) {
          context.lease_by_page[page] = no_index;
        }
      }
      for (std::size_t index = 0; index < resolved_count; ++index) {
        const auto page = context.original_pages[index];
        if (page < context.entry_by_page.size()) {
          context.entry_by_page[page] = no_index;
        }
      }
      for (std::size_t index = claimed_reservations;
           index < reservation_count; ++index) {
        static_cast<void>(
            state->arena_metadata->cancel_reservation(context.reservations[index]));
      }
      for (std::size_t index = 0; index < fault_count; ++index) {
        const auto& ticket = context.faults[index];
        const auto page = state->arena_metadata->page_snapshot(ticket.page);
        if (page.state == PageState::loading &&
            page.generation == ticket.generation) {
          state->arena_metadata->abort_fault(ticket);
          invalidate_device_page(state->device_pages[ticket.page]);
        }
      }
      context.count = 0;
      context.lease_count = 0;
      context.read_count = 0;
      context.io_elapsed_ns = 0;
      context.in_use = false;
    } catch (...) {
      std::terminate();
    }
    state->page_changed.notify_all();
  };
  ScopeExit rollback(cleanup);

  try {
    for (std::size_t index = 0; index < demand.size(); ++index) {
      const auto* record = find_expert(state->catalog, demand[index]);
      if (record == nullptr) {
        throw RuntimeError(RuntimeErrorCode::unavailable_expert,
                           "Demand Set contains an unavailable Expert Key");
      }
      context.original_pages[index] = record->page_index;
      context.pages[index] = record->page_index;
      ++resolved_count;
    }
    const auto demand_pages_end =
        context.pages.begin() +
        static_cast<std::vector<std::size_t>::difference_type>(demand.size());
    std::sort(context.pages.begin(), demand_pages_end);
    for (std::size_t index = 0; index < demand.size(); ++index) {
      if (index == 0 || context.pages[index] != context.pages[index - 1]) {
        context.pages[unique_pages++] = context.pages[index];
      }
    }

    {
      std::lock_guard lock(state->demand_mutex);
      std::size_t absent_pages = 0;
      for (std::size_t index = 0; index < unique_pages; ++index) {
        const auto page_index = context.pages[index];
        const auto page = state->arena_metadata->page_snapshot(page_index);
        if (page.state == PageState::ready) {
          context.leases[context.lease_count++] =
              state->arena_metadata->acquire_ready(page_index);
          continue;
        }
        if (page.state == PageState::loading) {
          context.reservations[reservation_count++] =
              state->arena_metadata->reserve_loading(page_index);
          state->coalesced_faults.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        context.pages[absent_pages++] = page_index;
      }
      for (std::size_t index = 0; index < absent_pages; ++index) {
        const auto page_index = context.pages[index];
        std::optional<FaultTicket> ticket;
        try {
          ticket = state->arena_metadata->begin_fault(page_index, true);
        } catch (const std::runtime_error&) {
          throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                             "Arena has no slot for the complete Demand Set");
        }
        if (!ticket.has_value()) {
          throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                             "Arena refused a demand Expert Fault");
        }
        if (ticket->evicted_page.has_value()) {
          invalidate_device_page(
              state->device_pages[*ticket->evicted_page]);
        }
        context.faults[fault_count] = *ticket;
        const auto& record = state->catalog.experts[page_index];
        context.reads[fault_count] = detail::ReadRequest{
            record.file_index,
            record.offset,
            record.bytes,
            static_cast<std::byte*>(state->arena) +
                ticket->slot * state->catalog.kernel.slot_bytes,
            fault_count + 1};
        context.read_metrics[fault_count] = {};
        ++fault_count;
      }
    }

    notify_leases(0);
    if (fault_count != 0) {
      detail::IoBatchResult batch{};
      std::uint64_t returned_bytes = 0;
      const auto verify_read = [&](const std::size_t index) {
        if (index >= fault_count || context.read_metrics[index].bytes != 0) {
          throw RuntimeError(RuntimeErrorCode::stale_completion,
                             "progressive completion is duplicate or out of range");
        }
        const auto& completion = context.completions[index];
        const auto& request = context.reads[index];
        if (completion.identity != request.identity ||
            completion.error_number != 0 ||
            completion.result_bytes != static_cast<std::int64_t>(request.bytes)) {
          throw RuntimeError(RuntimeErrorCode::io_failure,
                             "Expert Fault read " + std::to_string(index) +
                                 " failed: errno=" +
                                 std::to_string(completion.error_number) +
                                 " returned=" +
                                 std::to_string(completion.result_bytes) +
                                 " expected=" +
                                 std::to_string(request.bytes));
        }
        returned_bytes += static_cast<std::uint64_t>(completion.result_bytes);
        if (state->catalog.settings.fault_integrity ==
                detail::FaultIntegrity::sha256 &&
            !digest_matches(
                {static_cast<const std::byte*>(request.destination),
                 request.bytes},
                state->catalog.experts[context.faults[index].page].sha256)) {
          throw RuntimeError(RuntimeErrorCode::io_failure,
                             "Expert Fault block SHA-256 differs");
        }
        context.read_metrics[index] = FaultReadMetric{
            state->catalog.experts[context.faults[index].page].key,
            request.bytes, completion.latency_ns};
      };
      const auto publish_prefix = [&] {
        const auto begin = context.lease_count;
        {
          std::lock_guard lock(state->demand_mutex);
          if (state->shutting_down) {
            throw RuntimeError(RuntimeErrorCode::shutting_down,
                               "PackageRuntime shut down during progressive Fault");
          }
          // Preserve the old canonical-page LRU touch order, independently of
          // CQ arrival order. An unfinished first read may still hold the tail.
          while (published_faults < fault_count &&
                 context.read_metrics[published_faults].bytes != 0) {
            const auto& ticket = context.faults[published_faults];
            const auto page = state->arena_metadata->page_snapshot(ticket.page);
            if (page.state != PageState::loading || page.slot != ticket.slot ||
                page.generation != ticket.generation) {
              throw RuntimeError(RuntimeErrorCode::stale_completion,
                                 "progressive Expert Fault has stale generation");
            }
            const auto address = reinterpret_cast<std::uintptr_t>(
                static_cast<std::byte*>(state->device_arena) +
                    ticket.slot * state->catalog.kernel.slot_bytes);
            stage_device_page(state->device_pages[ticket.page], address,
                              ticket.generation);
            state->arena_metadata->publish_ready(ticket);
            publish_device_page(state->device_pages[ticket.page]);
            context.leases[context.lease_count++] =
                state->arena_metadata->acquire_ready(ticket.page);
            ++published_faults;
          }
        }
        state->page_changed.notify_all();
        notify_leases(begin);
      };
      auto completed_read = [&](const std::size_t index) {
        verify_read(index);
        publish_prefix();
      };
      {
        NvtxRange io_range("blockstore_io_batch");
        state->io_batch.acquire();
        ScopeExit release_io([&] { state->io_batch.release(); });
        if (observer.ready != nullptr) {
          batch = state->io_engine->read_batch_progressive(
              {context.reads.data(), fault_count},
              {context.completions.data(), fault_count},
              {&completed_read, [](void* opaque, const std::size_t index) {
                (*static_cast<decltype(completed_read)*>(opaque))(index);
              }});
        } else {
          batch = state->io_engine->read_batch(
              {context.reads.data(), fault_count},
              {context.completions.data(), fault_count});
        }
      }
      state->filesystem_reads.fetch_add(batch.submitted,
                                        std::memory_order_relaxed);
      state->last_io_elapsed_ns.store(batch.elapsed_ns, std::memory_order_relaxed);
      context.io_elapsed_ns = batch.elapsed_ns;
      if (observer.ready == nullptr) {
        for (std::size_t i = 0; i < fault_count; ++i) verify_read(i);
      } else if (published_faults != fault_count) {
        throw RuntimeError(RuntimeErrorCode::io_failure,
                           "progressive I/O returned an incomplete Demand");
      }
      state->filesystem_bytes.fetch_add(returned_bytes,
                                        std::memory_order_relaxed);
      context.read_count = fault_count;
    }

    {
      std::unique_lock lock(state->demand_mutex);
      if (state->shutting_down) {
        throw RuntimeError(RuntimeErrorCode::shutting_down,
                           "PackageRuntime shut down during Expert Fault");
      }
      for (std::size_t index = published_faults; index < fault_count; ++index) {
        const auto& ticket = context.faults[index];
        const auto page = state->arena_metadata->page_snapshot(ticket.page);
        if (page.state != PageState::loading || page.slot != ticket.slot ||
            page.generation != ticket.generation) {
          throw RuntimeError(RuntimeErrorCode::stale_completion,
                             "Expert Fault completion has a stale generation");
        }
        const auto address = reinterpret_cast<std::uintptr_t>(
            static_cast<std::byte*>(state->device_arena) +
            ticket.slot * state->catalog.kernel.slot_bytes);
        stage_device_page(state->device_pages[ticket.page], address,
                          ticket.generation);
      }
      if (published_faults < fault_count) {
        NvtxRange publish_range("device_page_table_publish");
        for (std::size_t index = published_faults; index < fault_count; ++index) {
          const auto& ticket = context.faults[index];
          state->arena_metadata->publish_ready(ticket);
          publish_device_page(state->device_pages[ticket.page]);
          context.leases[context.lease_count++] =
              state->arena_metadata->acquire_ready(ticket.page);
        }
      }
      fault_count = 0;
      state->page_changed.notify_all();

      while (claimed_reservations < reservation_count) {
        const auto reservation = context.reservations[claimed_reservations];
        state->page_changed.wait(lock, [&] {
          const auto page =
              state->arena_metadata->page_snapshot(reservation.page);
          return state->shutting_down || page.state != PageState::loading ||
                 page.generation != reservation.generation;
        });
        if (state->shutting_down) {
          throw RuntimeError(RuntimeErrorCode::shutting_down,
                             "PackageRuntime shut down while coalescing a Fault");
        }
        const auto page =
            state->arena_metadata->page_snapshot(reservation.page);
        if (page.state != PageState::ready ||
            page.generation != reservation.generation) {
          throw RuntimeError(RuntimeErrorCode::io_failure,
                             "coalesced Expert Fault did not publish ready state");
        }
        context.leases[context.lease_count++] =
            state->arena_metadata->claim_ready(reservation);
        // Transfer the reservation to the Lease before a callback can throw:
        // cleanup must not release it and then cancel the same pin again.
        ++claimed_reservations;
        if (observer.ready != nullptr) {
          lock.unlock();
          notify_leases(context.lease_count - 1);
          lock.lock();
        }
      }
      reservation_count = 0;

      for (std::size_t index = 0; index < context.lease_count; ++index) {
        const auto page_index = context.leases[index].page;
        if (page_index >= context.lease_by_page.size() ||
            context.lease_by_page[page_index] != no_index) {
          throw RuntimeError(RuntimeErrorCode::stale_completion,
                             "Demand Set completed a duplicate Expert Lease");
        }
        context.lease_by_page[page_index] = index;
      }
      for (std::size_t index = 0; index < demand.size(); ++index) {
        const auto page_index = context.original_pages[index];
        const auto lease_index = context.lease_by_page[page_index];
        if (lease_index == no_index || lease_index >= context.lease_count) {
          throw RuntimeError(RuntimeErrorCode::stale_completion,
                             "Demand Set has no completed Expert Lease");
        }
        const auto& lease = context.leases[lease_index];
        const auto* device_block =
            static_cast<const std::byte*>(state->device_arena) +
            lease.slot * state->catalog.kernel.slot_bytes;
        context.entries[index] = LeasedExpert{
            demand[index], lease.page, lease.generation, device_block,
            state->catalog.kernel.slot_bytes};
        context.entry_by_page[page_index] = index;
      }
      for (std::size_t index = 0; index < context.lease_count; ++index) {
        context.lease_by_page[context.leases[index].page] = no_index;
      }
      state->acquisitions.fetch_add(1, std::memory_order_relaxed);
    }
    rollback.dismiss();
    return ExpertLeaseSet(std::move(state), context_index);
  } catch (...) {
    // The I/O engine's exception contract already retired every submitted
    // destination. Drain queued GPU work before rollback releases any pins.
    if (observer.quiesce != nullptr) observer.quiesce(observer.context);
    throw;
  }
}

PrefetchReceipt PackageRuntime::prefetch(
    const std::span<const ExpertKey> hints) {
  auto state = state_;
  if (hints.empty()) return PrefetchReceipt{0, 0, 0};
  if (hints.size() > state->catalog.settings.arena_slots) {
    return PrefetchReceipt{0, hints.size(), 0};
  }
  std::size_t context_index = state->demands.size();
  {
    std::lock_guard lock(state->demand_mutex);
    if (state->shutting_down) {
      throw RuntimeError(RuntimeErrorCode::shutting_down,
                         "PackageRuntime is shutting down");
    }
    for (std::size_t index = 0; index < state->demands.size(); ++index) {
      if (!state->demands[index].in_use) {
        context_index = index;
        state->demands[index].in_use = true;
        break;
      }
    }
  }
  if (context_index == state->demands.size()) {
    return PrefetchReceipt{0, hints.size(), 0};
  }

  auto& context = state->demands[context_index];
  std::size_t candidates = 0;
  std::size_t fault_count = 0;
  std::size_t rejected = 0;
  std::size_t coalesced = 0;
  const auto cleanup = [&]() noexcept {
    try {
      std::lock_guard lock(state->demand_mutex);
      for (std::size_t index = 0; index < fault_count; ++index) {
        const auto& ticket = context.faults[index];
        const auto page = state->arena_metadata->page_snapshot(ticket.page);
        if (page.state == PageState::loading &&
            page.generation == ticket.generation) {
          state->arena_metadata->abort_fault(ticket);
          invalidate_device_page(state->device_pages[ticket.page]);
        }
      }
      context.in_use = false;
      context.count = 0;
      context.lease_count = 0;
    } catch (...) {
      std::terminate();
    }
    state->page_changed.notify_all();
  };
  ScopeExit rollback(cleanup);

  for (const auto key : hints) {
    const auto* record = find_expert(state->catalog, key);
    if (record == nullptr) {
      ++rejected;
    } else {
      context.pages[candidates++] = record->page_index;
    }
  }
  const auto candidate_pages_end =
      context.pages.begin() +
      static_cast<std::vector<std::size_t>::difference_type>(candidates);
  std::sort(context.pages.begin(), candidate_pages_end);
  std::size_t unique = 0;
  for (std::size_t index = 0; index < candidates; ++index) {
    if (index != 0 && context.pages[index] == context.pages[index - 1]) {
      ++coalesced;
    } else {
      context.pages[unique++] = context.pages[index];
    }
  }

  {
    std::lock_guard lock(state->demand_mutex);
    for (std::size_t index = 0; index < unique; ++index) {
      const auto page_index = context.pages[index];
      const auto page = state->arena_metadata->page_snapshot(page_index);
      if (page.state == PageState::ready) {
        ++rejected;
        continue;
      }
      if (page.state == PageState::loading) {
        ++coalesced;
        continue;
      }
      const auto ticket = state->arena_metadata->begin_fault(page_index, false);
      if (!ticket.has_value()) {
        ++rejected;
        continue;
      }
      context.faults[fault_count] = *ticket;
      const auto& record = state->catalog.experts[page_index];
      context.reads[fault_count] = detail::ReadRequest{
          record.file_index,
          record.offset,
          record.bytes,
          static_cast<std::byte*>(state->arena) +
              ticket->slot * state->catalog.kernel.slot_bytes,
          fault_count + 1};
      ++fault_count;
    }
  }

  if (fault_count == 0) {
    rollback.dismiss();
    {
      std::lock_guard lock(state->demand_mutex);
      context.in_use = false;
    }
    return PrefetchReceipt{0, rejected, coalesced};
  }

  detail::IoBatchResult batch{};
  {
    NvtxRange io_range("blockstore_io_batch");
    state->io_batch.acquire();
    ScopeExit release_io([&] { state->io_batch.release(); });
    batch = state->io_engine->read_batch(
        {context.reads.data(), fault_count},
        {context.completions.data(), fault_count});
  }
  state->filesystem_reads.fetch_add(batch.submitted, std::memory_order_relaxed);
  state->last_io_elapsed_ns.store(batch.elapsed_ns, std::memory_order_relaxed);
  std::uint64_t returned_bytes = 0;
  bool valid = true;
  for (std::size_t index = 0; index < fault_count; ++index) {
    const auto& completion = context.completions[index];
    const auto& request = context.reads[index];
    valid = valid && completion.identity == request.identity &&
            completion.error_number == 0 &&
            completion.result_bytes == static_cast<std::int64_t>(request.bytes);
    if (completion.result_bytes > 0) {
      returned_bytes += static_cast<std::uint64_t>(completion.result_bytes);
    }
    if (valid && state->catalog.settings.fault_integrity ==
                     detail::FaultIntegrity::sha256) {
      valid = digest_matches(
          {static_cast<const std::byte*>(request.destination), request.bytes},
          state->catalog.experts[context.faults[index].page].sha256);
    }
  }
  state->filesystem_bytes.fetch_add(returned_bytes, std::memory_order_relaxed);
  if (!valid) {
    rejected += fault_count;
    return PrefetchReceipt{0, rejected, coalesced};
  }

  {
    std::lock_guard lock(state->demand_mutex);
    if (state->shutting_down) {
      throw RuntimeError(RuntimeErrorCode::shutting_down,
                         "PackageRuntime shut down during prefetch");
    }
    for (std::size_t index = 0; index < fault_count; ++index) {
      const auto& ticket = context.faults[index];
      const auto page = state->arena_metadata->page_snapshot(ticket.page);
      if (page.state != PageState::loading || page.slot != ticket.slot ||
          page.generation != ticket.generation) {
        throw RuntimeError(RuntimeErrorCode::stale_completion,
                           "prefetch completion has a stale generation");
      }
      const auto address = reinterpret_cast<std::uintptr_t>(
          static_cast<std::byte*>(state->device_arena) +
          ticket.slot * state->catalog.kernel.slot_bytes);
      stage_device_page(state->device_pages[ticket.page], address,
                        ticket.generation);
    }
    {
      NvtxRange publish_range("device_page_table_publish");
      for (std::size_t index = 0; index < fault_count; ++index) {
        const auto& ticket = context.faults[index];
        state->arena_metadata->publish_ready(ticket);
        publish_device_page(state->device_pages[ticket.page]);
      }
    }
    context.in_use = false;
  }
  state->page_changed.notify_all();
  const auto accepted = fault_count;
  fault_count = 0;
  rollback.dismiss();
  return PrefetchReceipt{accepted, rejected, coalesced};
}

RuntimeSnapshot PackageRuntime::snapshot() const {
  const auto arena = state_->arena_metadata->snapshot();
  std::string_view io_mode;
  switch (state_->catalog.settings.io_mode) {
    case detail::IoMode::direct_pread:
      io_mode = "direct-pread";
      break;
    case detail::IoMode::io_uring_direct:
      io_mode = "io-uring-direct";
      break;
  }
  return RuntimeSnapshot{
      state_->catalog.packages.size(),
      state_->catalog.experts.size(),
      state_->catalog.packages.size(),
      state_->catalog.settings.arena_slots,
      state_->catalog.kernel.slot_bytes,
      state_->catalog.settings.demand_slots,
      state_->catalog.settings.queue_depth,
      state_->activation_prewarm_reads,
      state_->activation_prewarm_ns,
      arena.ready,
      arena.pinned,
      arena.loading,
      state_->acquisitions.load(),
      arena.faults,
      state_->coalesced_faults.load(),
      state_->filesystem_reads.load(),
      state_->filesystem_bytes.load(),
      state_->last_io_elapsed_ns.load(),
      io_mode,
      state_->fixed_files,
      state_->fixed_buffers};
}

}  // namespace mirage
