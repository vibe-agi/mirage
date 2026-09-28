#include "layer3_bridge_runtime.hpp"
#include "layer3_bridge_acceptance.hpp"
#include "bridge_plan_loader.hpp"
#include "local_routed_dispatch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

std::atomic_bool forbid_heap{false};

void* operator new(const std::size_t bytes) {
  if (forbid_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* pointer = std::malloc(bytes); pointer != nullptr) return pointer;
  throw std::bad_alloc();
}

void* operator new[](const std::size_t bytes) { return ::operator new(bytes); }

void* operator new(const std::size_t bytes, const std::align_val_t alignment) {
  if (forbid_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* pointer = nullptr;
  if (posix_memalign(&pointer, static_cast<std::size_t>(alignment), bytes) == 0) {
    return pointer;
  }
  throw std::bad_alloc();
}

void* operator new[](const std::size_t bytes,
                     const std::align_val_t alignment) {
  return ::operator new(bytes, alignment);
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::size_t,
                       std::align_val_t) noexcept {
  std::free(pointer);
}

namespace bridge = mirage::experiments::glm_moe_dsa::bridge_runtime;
namespace candidate = mirage::model_runtime_candidate;
namespace acceptance = bridge::acceptance;

namespace {

constexpr std::size_t hidden_size = 6144;
constexpr std::size_t expert_count = 256;
constexpr std::size_t top_k = 8;
constexpr std::size_t workspace_bytes = 12'582'912;
constexpr std::size_t shared_workspace_bytes = 16'896;
constexpr auto routed_kernel = "glm_moe_dsa.fp8_routed_expert.v1";
constexpr auto routed_quantization = "glm-moe-dsa-fp8-block128-e8m0-v1";
constexpr auto synthetic_input_sha256 =
    "60122860b300b7c30d989db4a540edb2eac048b5a15e118699bb5e12f438eaf0";

// Synthetic lifecycle data. It is deliberately not the frozen official route;
// real route IDs are emitted by the injected native Router Plugin.
constexpr std::array<std::uint32_t, top_k> synthetic_routes{
    1, 4, 7, 9, 12, 18, 33, 44};
constexpr std::array<float, top_k> synthetic_weights{
    0.25F, 0.1875F, 0.15625F, 0.125F,
    0.09375F, 0.078125F, 0.0625F, 0.046875F};

void require(const bool condition, const std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

template <typename Function>
void require_runtime_error(Function&& function,
                           const candidate::ModelRuntimeErrorCode code,
                           const std::string_view message) {
  try {
    std::forward<Function>(function)();
  } catch (const candidate::ModelRuntimeError& error) {
    require(error.code() == code, message);
    return;
  }
  throw std::runtime_error(std::string(message));
}

void run_without_heap(candidate::ModelSession& session) {
  forbid_heap.store(true, std::memory_order_release);
  try {
    session.run(1);
  } catch (...) {
    forbid_heap.store(false, std::memory_order_release);
    throw;
  }
  forbid_heap.store(false, std::memory_order_release);
}

[[nodiscard]] std::uint16_t bf16_from_float(const float value) noexcept {
  auto bits = std::bit_cast<std::uint32_t>(value);
  const auto rounding_bias = 0x7fffU + ((bits >> 16U) & 1U);
  bits += rounding_bias;
  return static_cast<std::uint16_t>(bits >> 16U);
}

[[nodiscard]] float float_from_bf16(const std::uint16_t value) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

[[nodiscard]] std::size_t align_up(const std::size_t value,
                                   const std::size_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

struct ResidentFixture {
  bridge::ResidentOffsetsV1 offsets;
  candidate::ResidentImage image;
};

[[nodiscard]] ResidentFixture make_resident_fixture() {
  constexpr std::size_t alignment = 256;
  constexpr std::size_t router_weight_bytes = 256 * 6144 * 2;
  constexpr std::size_t correction_bytes = 256 * 4;
  constexpr std::size_t gate_up_weight_bytes = 4096 * 6144;
  constexpr std::size_t gate_up_scale_bytes = 4096 * 12 * 4;
  constexpr std::size_t down_weight_bytes = 6144 * 2048;
  constexpr std::size_t down_scale_bytes = 6144 * 4 * 4;

  bridge::ResidentOffsetsV1 offsets;
  std::size_t cursor = 0;
  const auto place = [&](const std::size_t bytes) {
    cursor = align_up(cursor, alignment);
    const auto result = cursor;
    cursor += bytes;
    return result;
  };
  offsets.router_weight = place(router_weight_bytes);
  offsets.router_correction_bias = place(correction_bytes);
  offsets.shared_gate_up_weight = place(gate_up_weight_bytes);
  offsets.shared_gate_up_inverse_scale = place(gate_up_scale_bytes);
  offsets.shared_down_weight = place(down_weight_bytes);
  offsets.shared_down_inverse_scale = place(down_scale_bytes);
  cursor = align_up(cursor, alignment);

  void* raw = nullptr;
  if (posix_memalign(&raw, alignment, cursor) != 0 || raw == nullptr) {
    throw std::bad_alloc();
  }
  std::memset(raw, 0, cursor);
  auto owner = std::shared_ptr<const void>(raw, [](const void* pointer) {
    std::free(const_cast<void*>(pointer));
  });
  return ResidentFixture{
      offsets,
      candidate::ResidentImage{raw, cursor, std::move(owner)},
  };
}

class HostPlatform final : public candidate::ExecutionPlatform {
 public:
  candidate::MemoryRegion allocate(const candidate::MemoryKind kind,
                                   const std::size_t bytes,
                                   const std::size_t alignment) override {
    if (bytes == 0) return {};
    void* pointer = nullptr;
    const auto allocation_alignment = std::max(alignment, alignof(void*));
    if (posix_memalign(&pointer, allocation_alignment, bytes) != 0 ||
        pointer == nullptr) {
      throw candidate::PlatformError("synthetic allocation failed");
    }
    std::memset(pointer, 0, bytes);
    allocations_.push_back(pointer);
    ++active_allocations_;
    active_bytes_ += bytes;
    ++allocation_calls_;
    return candidate::MemoryRegion{
        pointer,
        kind == candidate::MemoryKind::host_mapped ? pointer : nullptr,
        bytes,
        allocation_alignment,
        reinterpret_cast<std::uintptr_t>(pointer),
    };
  }

  void release(const candidate::MemoryRegion region) noexcept override {
    if (region.device == nullptr) return;
    const auto found = std::find(allocations_.begin(), allocations_.end(),
                                 region.device);
    if (found == allocations_.end()) std::terminate();
    std::free(region.device);
    allocations_.erase(found);
    --active_allocations_;
    active_bytes_ -= region.bytes;
  }

  candidate::StreamHandle create_stream() override {
    ++active_streams_;
    return ++next_handle_;
  }

  void destroy_stream(const candidate::StreamHandle stream) noexcept override {
    if (stream != 0) --active_streams_;
  }

  candidate::EventHandle create_event() override {
    ++active_events_;
    return ++next_handle_;
  }

  void destroy_event(const candidate::EventHandle event) noexcept override {
    if (event != 0) --active_events_;
  }

  void zero(void* device, const std::size_t bytes,
            candidate::StreamHandle) override {
    if (device == nullptr) throw candidate::PlatformError("invalid zero");
    std::memset(device, 0, bytes);
  }

  void record(candidate::EventHandle, candidate::StreamHandle) override {
  }

  candidate::WaitResult wait(candidate::EventHandle,
                             const std::atomic_bool& cancelled) override {
    return cancelled.load(std::memory_order_acquire)
               ? candidate::WaitResult::cancelled
               : candidate::WaitResult::complete;
  }

  void quiesce(candidate::StreamHandle) noexcept override { ++quiesces_; }

  [[nodiscard]] std::size_t allocation_calls() const noexcept {
    return allocation_calls_;
  }
  [[nodiscard]] std::size_t active_allocations() const noexcept {
    return active_allocations_;
  }
  [[nodiscard]] std::size_t active_bytes() const noexcept {
    return active_bytes_;
  }
  [[nodiscard]] std::size_t active_streams() const noexcept {
    return active_streams_;
  }
  [[nodiscard]] std::size_t active_events() const noexcept {
    return active_events_;
  }

 private:
  std::vector<void*> allocations_;
  std::size_t allocation_calls_{0};
  std::size_t active_allocations_{0};
  std::size_t active_bytes_{0};
  std::size_t active_streams_{0};
  std::size_t active_events_{0};
  std::size_t quiesces_{0};
  std::uintptr_t next_handle_{0};
};

class HostTransfer final : public bridge::FixtureTransferPort {
 public:
  void fail_download_call(const std::size_t call) noexcept { fail_download_ = call; }
  void corrupt_download_call(const std::size_t call) noexcept { corrupt_download_ = call; }
  void set_expected_source(const std::span<const std::byte> source) noexcept {
    expected_source_ = source;
  }
  [[nodiscard]] std::size_t upload_count() const noexcept { return uploads_; }

  void upload_verified(const candidate::BufferView destination,
                       const std::span<const std::byte> source,
                       const std::string_view expected_sha256) override {
    if (destination.device == nullptr || destination.bytes != source.size() ||
        expected_sha256 != synthetic_input_sha256 ||
        source.size() != expected_source_.size() ||
        std::memcmp(source.data(), expected_source_.data(), source.size()) != 0) {
      throw std::runtime_error("host upload descriptor differs");
    }
    std::memcpy(destination.device, source.data(), source.size());
    ++uploads_;
  }

  void download(const candidate::BufferView source,
                const std::span<std::byte> destination) override {
    ++downloads_;
    if (downloads_ == fail_download_) {
      throw std::runtime_error("injected acceptance download failure");
    }
    if (source.device == nullptr || source.bytes != destination.size()) {
      throw std::runtime_error("host download descriptor differs");
    }
    std::memcpy(destination.data(), source.device, destination.size());
    if (downloads_ == corrupt_download_ && !destination.empty()) {
      destination[0] ^= std::byte{1};
    }
  }

 private:
  std::span<const std::byte> expected_source_;
  std::size_t uploads_{0};
  std::size_t downloads_{0};
  std::size_t fail_download_{0};
  std::size_t corrupt_download_{0};
};

struct PluginContext {
  std::span<const std::uint16_t> expected_input;
  std::array<const void*, 6> expected_operands{};
  std::array<int, 64> trace{};
  std::size_t trace_count{0};
  bool fail_shared{false};
  bool fail_final_add{false};
  std::shared_ptr<acceptance::SharedOutputCaptureV1> shared_output;
  bridge::FixtureTransferPort* transfer{nullptr};

  void push(const int value) {
    if (trace_count >= trace.size()) std::terminate();
    trace[trace_count++] = value;
  }
};

[[nodiscard]] bool descriptor_is_matrix(
    const mirage::RuntimeTensorDescriptorV1& descriptor,
    const mirage::ScalarType dtype, const std::int64_t rows,
    const std::int64_t columns) {
  return descriptor.dtype == dtype && descriptor.rank == 2 &&
         descriptor.shape[0] == rows && descriptor.shape[1] == columns &&
         descriptor.element_strides[0] == columns &&
         descriptor.element_strides[1] == 1;
}

bool validate_resident(const mirage::ResidentNodeDescriptorV1* descriptor,
                       const char** reason) {
  if (descriptor == nullptr || descriptor->operation_id == nullptr ||
      descriptor->kernel_id == nullptr || descriptor->target_sm == nullptr ||
      std::string_view(descriptor->target_sm) != "sm_121" ||
      descriptor->workspace_alignment != 256 ||
      descriptor->inputs == nullptr || descriptor->outputs == nullptr ||
      descriptor->resident_operands == nullptr ||
      descriptor->mutable_state_count != 0) {
    if (reason != nullptr) *reason = "synthetic resident descriptor differs";
    return false;
  }
  const std::string_view operation(descriptor->operation_id);
  bool valid = false;
  if (operation == "layer.3.router_gate") {
    valid = std::string_view(descriptor->kernel_id) ==
                "glm_moe_dsa.router_gate_fp32.v1" &&
            descriptor->workspace_bytes == 0 &&
            descriptor->input_count == 1 && descriptor->output_count == 1 &&
            descriptor->resident_operand_count == 1 &&
            descriptor_is_matrix(descriptor->inputs[0],
                                 mirage::ScalarType::bf16, 1, 6144) &&
            descriptor_is_matrix(descriptor->outputs[0],
                                 mirage::ScalarType::fp32, 1, 256);
  } else if (operation == "layer.3.router_topk") {
    valid = std::string_view(descriptor->kernel_id) ==
                "glm_moe_dsa.router_sigmoid_noaux_topk.v1" &&
            descriptor->workspace_bytes == 0 &&
            descriptor->input_count == 1 && descriptor->output_count == 2 &&
            descriptor->resident_operand_count == 1 &&
            descriptor_is_matrix(descriptor->inputs[0],
                                 mirage::ScalarType::fp32, 1, 256) &&
            descriptor_is_matrix(descriptor->outputs[0],
                                 mirage::ScalarType::int32, 1, 8) &&
            descriptor_is_matrix(descriptor->outputs[1],
                                 mirage::ScalarType::fp32, 1, 8);
  } else if (operation == "layer.3.shared_expert") {
    valid = std::string_view(descriptor->kernel_id) ==
                "glm_moe_dsa.fp8_shared_expert.v1" &&
            descriptor->workspace_bytes == shared_workspace_bytes &&
            descriptor->input_count == 2 && descriptor->output_count == 1 &&
            descriptor->resident_operand_count == 4 &&
            descriptor_is_matrix(descriptor->inputs[0],
                                 mirage::ScalarType::bf16, 1, 6144) &&
            descriptor_is_matrix(descriptor->inputs[1],
                                 mirage::ScalarType::bf16, 1, 6144) &&
            descriptor_is_matrix(descriptor->outputs[0],
                                 mirage::ScalarType::bf16, 1, 6144);
  }
  if (!valid && reason != nullptr) {
    *reason = "synthetic resident operation contract differs";
  }
  return valid;
}

void* create_resident(
    const void* input, const mirage::ResidentNodeDescriptorV1* const* nodes,
    const std::size_t count, const char** reason) {
  if (input == nullptr || nodes == nullptr || count == 0) return nullptr;
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate_resident(nodes[index], reason)) return nullptr;
  }
  // Registry/Runtime retain the shared activation owner through destroy.
  return const_cast<void*>(input);
}

void destroy_resident(void*) {}

std::int32_t launch_resident(void* instance,
                            const mirage::ResidentLaunchV1* launch) {
  auto* plugin_context = static_cast<PluginContext*>(instance);
  if (launch == nullptr || launch->descriptor == nullptr ||
      plugin_context == nullptr || launch->tokens != 1 ||
      launch->session_id == 0 || launch->stream == nullptr ||
      !validate_resident(launch->descriptor, nullptr)) {
    return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
  }
  const std::string_view operation(launch->descriptor->operation_id);
  if (operation == "layer.3.router_gate") {
    if (launch->inputs == nullptr || launch->outputs == nullptr ||
        launch->resident_operands == nullptr ||
        launch->resident_operands[0] != plugin_context->expected_operands[0] ||
        std::memcmp(launch->inputs[0], plugin_context->expected_input.data(),
                    hidden_size * sizeof(std::uint16_t)) != 0) {
      return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
    }
    auto* logits = static_cast<float*>(launch->outputs[0]);
    std::fill_n(logits, expert_count, -1024.0F);
    for (std::size_t index = 0; index < top_k; ++index) {
      logits[synthetic_routes[index]] = static_cast<float>(top_k - index);
    }
    plugin_context->push(10);
  } else if (operation == "layer.3.router_topk") {
    if (launch->inputs == nullptr || launch->outputs == nullptr ||
        launch->resident_operands == nullptr ||
        launch->resident_operands[0] != plugin_context->expected_operands[1]) {
      return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
    }
    const auto* logits = static_cast<const float*>(launch->inputs[0]);
    auto* ids = static_cast<std::uint32_t*>(launch->outputs[0]);
    auto* weights = static_cast<float*>(launch->outputs[1]);
    for (std::size_t index = 0; index < top_k; ++index) {
      if (logits[synthetic_routes[index]] !=
          static_cast<float>(top_k - index)) {
        return static_cast<std::int32_t>(
            mirage::KernelStatusV1::incompatible_descriptor);
      }
      ids[index] = synthetic_routes[index];
      weights[index] = synthetic_weights[index];
    }
    plugin_context->push(20);
  } else if (operation == "layer.3.shared_expert") {
    if (plugin_context->fail_shared) {
      plugin_context->fail_shared = false;
      return static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure);
    }
    if (launch->inputs == nullptr || launch->outputs == nullptr ||
        launch->resident_operands == nullptr || launch->workspace == nullptr ||
        reinterpret_cast<std::uintptr_t>(launch->workspace) % 256 != 0) {
      return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
    }
    // Touch the full declared range so sanitizers also exercise the contract.
    std::memset(launch->workspace, 0x5a, shared_workspace_bytes);
    for (std::size_t index = 0; index < 4; ++index) {
      if (launch->resident_operands[index] !=
          plugin_context->expected_operands[index + 2]) {
        return static_cast<std::int32_t>(
            mirage::KernelStatusV1::incompatible_descriptor);
      }
    }
    const auto* input = static_cast<const std::uint16_t*>(launch->inputs[0]);
    const auto* routed = static_cast<const std::uint16_t*>(launch->inputs[1]);
    auto* output = static_cast<std::uint16_t*>(launch->outputs[0]);
    for (std::size_t index = 0; index < hidden_size; ++index) {
      output[index] = bf16_from_float(3.0F * float_from_bf16(input[index]));
    }
    if (plugin_context->shared_output != nullptr) {
      candidate::BufferView shared;
      shared.device = output;
      shared.bytes = hidden_size * sizeof(std::uint16_t);
      shared.dtype = mirage::ScalarType::bf16;
      shared.rank = 2;
      shared.shape[0] = 1;
      shared.shape[1] = hidden_size;
      shared.element_strides[0] = hidden_size;
      shared.element_strides[1] = 1;
      try {
        plugin_context->shared_output->capture(shared, *plugin_context->transfer);
      } catch (...) {
        return static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure);
      }
    }
    if (plugin_context->fail_final_add) {
      plugin_context->fail_final_add = false;
      return static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure);
    }
    for (std::size_t index = 0; index < hidden_size; ++index) {
      const auto combined = float_from_bf16(output[index]) +
                            float_from_bf16(routed[index]);
      output[index] = bf16_from_float(combined);
    }
    plugin_context->push(40);
  } else {
    return static_cast<std::int32_t>(
        mirage::KernelStatusV1::incompatible_descriptor);
  }
  return static_cast<std::int32_t>(mirage::KernelStatusV1::success);
}

class SyntheticRoutedStore final : public candidate::ExpertStorePort {
 public:
  void dispatch_routed(std::size_t slot, const candidate::RoutedDispatch& request,
                       const std::atomic_bool& cancelled) override {
    candidate::dispatch_local_routed(*this, slot, request, cancelled);
  }
  SyntheticRoutedStore(const std::size_t session_capacity,
                      std::shared_ptr<PluginContext> context)
      : context_(std::move(context)), slots_(session_capacity) {
    for (std::size_t index = 0; index < top_k; ++index) {
      blocks_[index].expert_id = synthetic_routes[index];
      blocks_[index].gain = 4.0F;
    }
  }

  candidate::ExpertStoreContract contract() const noexcept override {
    return candidate::ExpertStoreContract{
        routed_kernel, "sm_121", routed_quantization, alignof(Block),
        sizeof(Block), workspace_bytes, 1, slots_.size(), true};
  }

  void validate_routed_node(
      const mirage::ResidentNodeDescriptorV1& descriptor,
      const mirage::RoutedDomainDescriptorV1& domain) const override {
    if (descriptor.operation_id == nullptr || descriptor.kernel_id == nullptr ||
        descriptor.target_sm == nullptr ||
        std::string_view(descriptor.operation_id) != "layer.3.routed_expert" ||
        std::string_view(descriptor.kernel_id) != routed_kernel ||
        std::string_view(descriptor.target_sm) != "sm_121" ||
        descriptor.input_count != 3 || descriptor.output_count != 1 ||
        descriptor.workspace_bytes != workspace_bytes ||
        domain.layer_id != 3 || domain.expert_id_start != 0 ||
        domain.expert_count != 256 || domain.top_k != 8) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::unsupported_contract,
          "synthetic routed descriptor differs");
    }
  }

  void acquire(const std::size_t session_slot,
               const std::span<const mirage::ExpertKey> demand,
               const std::atomic_bool& cancelled) {
    require_slot(session_slot);
    if (cancelled.load(std::memory_order_acquire)) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::cancelled,
          "synthetic acquisition cancelled");
    }
    if (fail_io_) {
      fail_io_ = false;
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::io_failure,
          "synthetic Expert fault failed");
    }
    if (demand.size() != top_k) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::unavailable_expert,
          "synthetic stable-unique demand differs");
    }
    auto& slot = slots_[session_slot];
    if (slot.count != 0) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::resource_exhausted,
          "synthetic Lease slot is occupied");
    }
    for (std::size_t index = 0; index < top_k; ++index) {
      if (demand[index] != mirage::ExpertKey{3, synthetic_routes[index]}) {
        throw candidate::ExpertStoreError(
            candidate::ExpertStoreErrorCode::unavailable_expert,
            "synthetic demand order differs");
      }
      if (cached_[index]) {
        ++hits_;
      } else {
        cached_[index] = true;
        ++faults_;
      }
    }
    slot.count = top_k;
    for (std::size_t index = 0; index < top_k; ++index) {
      const auto block_index = top_k - 1 - index;
      slot.experts[index] = mirage::LeasedExpert{
          mirage::ExpertKey{3, blocks_[block_index].expert_id}, block_index, 1,
          &blocks_[block_index], sizeof(Block)};
    }
    active_leases_ += top_k;
    ++acquires_;
  }

  std::span<const mirage::LeasedExpert> experts(
      const std::size_t session_slot) const noexcept {
    if (session_slot >= slots_.size()) return {};
    return {slots_[session_slot].experts.data(), slots_[session_slot].count};
  }

  void launch_routed(const std::size_t session_slot,
                     const mirage::RoutedExpertLaunchV1& launch) {
    require_slot(session_slot);
    if (fail_launch_) {
      fail_launch_ = false;
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::launch_failure,
          "synthetic routed launch failed");
    }
    if (launch.descriptor == nullptr || launch.domain == nullptr ||
        launch.routes == nullptr || launch.inputs == nullptr ||
        launch.outputs == nullptr || launch.workspace == nullptr ||
        launch.route_count != top_k || launch.tokens != 1 ||
        launch.workspace_bytes != workspace_bytes ||
        launch.domain->layer_id != 3 || launch.domain->top_k != top_k) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::launch_failure,
          "synthetic routed launch descriptor differs");
    }
    const auto* ids = static_cast<const std::uint32_t*>(launch.inputs[1]);
    const auto* weights = static_cast<const float*>(launch.inputs[2]);
    for (std::size_t index = 0; index < top_k; ++index) {
      const auto& binding = launch.routes[index];
      if (ids[index] != synthetic_routes[index] ||
          weights[index] != synthetic_weights[index] ||
          binding.layer_id != 3 ||
          binding.expert_id != synthetic_routes[index] ||
          binding.expected_generation != 1 || binding.device_block == nullptr ||
          binding.block_bytes != sizeof(Block)) {
        throw candidate::ExpertStoreError(
            candidate::ExpertStoreErrorCode::stale_generation,
            "synthetic route-order binding differs");
      }
      const auto* block = static_cast<const Block*>(binding.device_block);
      if (block->expert_id != synthetic_routes[index] || block->gain != 4.0F) {
        throw candidate::ExpertStoreError(
            candidate::ExpertStoreErrorCode::stale_generation,
            "synthetic direct Block differs");
      }
      observed_ids_[index] = ids[index];
      observed_weights_[index] = weights[index];
    }
    const auto* input = static_cast<const std::uint16_t*>(launch.inputs[0]);
    auto* output = static_cast<std::uint16_t*>(launch.outputs[0]);
    for (std::size_t index = 0; index < hidden_size; ++index) {
      output[index] =
          bf16_from_float(2.0F * float_from_bf16(input[index]) + 4.0F);
    }
    context_->push(30);
    ++launches_;
  }

  void release(const std::size_t session_slot) noexcept override {
    if (session_slot >= slots_.size()) return;
    auto& slot = slots_[session_slot];
    active_leases_ -= slot.count;
    slot.count = 0;
    ++releases_;
  }

  void shutdown() noexcept override { shutting_down_ = true; }

  void fail_next_io() noexcept { fail_io_ = true; }
  void fail_next_launch() noexcept { fail_launch_ = true; }
  [[nodiscard]] std::size_t faults() const noexcept { return faults_; }
  [[nodiscard]] std::size_t hits() const noexcept { return hits_; }
  [[nodiscard]] std::size_t acquires() const noexcept { return acquires_; }
  [[nodiscard]] std::size_t launches() const noexcept { return launches_; }
  [[nodiscard]] std::size_t releases() const noexcept { return releases_; }
  [[nodiscard]] std::size_t active_leases() const noexcept {
    return active_leases_;
  }
  [[nodiscard]] const auto& observed_ids() const noexcept {
    return observed_ids_;
  }
  [[nodiscard]] const auto& observed_weights() const noexcept {
    return observed_weights_;
  }
  [[nodiscard]] mirage::RuntimeSnapshot snapshot() const noexcept {
    mirage::RuntimeSnapshot result{};
    result.packages = 1;
    result.expert_pages = top_k;
    result.open_files = 1;
    result.arena_slots = top_k;
    result.arena_slot_bytes = sizeof(Block);
    result.demand_slots = slots_.size();
    result.queue_depth = top_k;
    result.ready_pages = static_cast<std::size_t>(
        std::count(cached_.begin(), cached_.end(), true));
    result.pinned_pages = active_leases_;
    result.acquisitions = acquires_;
    result.faults = faults_;
    result.filesystem_reads = faults_;
    result.filesystem_bytes = faults_ * sizeof(Block);
    // Synthetic telemetry only; no real I/O occurs in this test adapter.
    result.io_mode = "direct-pread";
    return result;
  }

 private:
  struct alignas(64) Block {
    std::uint32_t expert_id{0};
    float gain{0.0F};
    std::array<std::byte, 56> padding{};
  };
  static_assert(sizeof(Block) == 64);

  struct LeaseSlot {
    std::array<mirage::LeasedExpert, top_k> experts{};
    std::size_t count{0};
  };

  void require_slot(const std::size_t session_slot) const {
    if (shutting_down_ || session_slot >= slots_.size()) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::shutting_down,
          "synthetic store is unavailable");
    }
  }

  std::shared_ptr<PluginContext> context_;
  std::vector<LeaseSlot> slots_;
  std::array<Block, top_k> blocks_{};
  std::array<bool, top_k> cached_{};
  std::array<std::uint32_t, top_k> observed_ids_{};
  std::array<float, top_k> observed_weights_{};
  std::size_t faults_{0};
  std::size_t hits_{0};
  std::size_t acquires_{0};
  std::size_t launches_{0};
  std::size_t releases_{0};
  std::size_t active_leases_{0};
  bool fail_io_{false};
  bool fail_launch_{false};
  bool shutting_down_{false};
};

struct Fixture {
  Fixture()
      : resident(make_resident_fixture()),
        platform(std::make_shared<HostPlatform>()),
        store(std::make_shared<SyntheticRoutedStore>(1, context_owner)) {
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] = bf16_from_float(static_cast<float>(index % 7) - 3.0F);
      expected_output[index] =
          bf16_from_float(5.0F * float_from_bf16(input[index]) + 4.0F);
    }
    transfer.set_expected_source(input_bytes());
    context.expected_input = input;
    const auto* base = static_cast<const std::byte*>(resident.image.device_base);
    context.expected_operands = {
        base + resident.offsets.router_weight,
        base + resident.offsets.router_correction_bias,
        base + resident.offsets.shared_gate_up_weight,
        base + resident.offsets.shared_gate_up_inverse_scale,
        base + resident.offsets.shared_down_weight,
        base + resident.offsets.shared_down_inverse_scale,
    };
    const std::array<const char*, 3> kernels{
        "glm_moe_dsa.router_gate_fp32.v1",
        "glm_moe_dsa.router_sigmoid_noaux_topk.v1",
        "glm_moe_dsa.fp8_shared_expert.v1",
    };
    registry.register_resident_plugin(mirage::ResidentKernelPluginV1{
        mirage::kernel_plugin_abi_v1,
        "synthetic.glm53.layer3.resident.v1",
        kernels.data(),
        kernels.size(),
        validate_resident,
        create_resident,
        destroy_resident,
        launch_resident,
    }, context_owner);
  }

  [[nodiscard]] std::unique_ptr<candidate::ModelRuntime> activate_runtime() {
    return bridge::activate_synthetic_layer3_bridge(
        bridge::SyntheticActivationV1{resident.image, resident.offsets, platform,
                                      store, 1, 2},
        registry);
  }

  [[nodiscard]] std::span<const std::byte> input_bytes() const noexcept {
    return {reinterpret_cast<const std::byte*>(input.data()), sizeof(input)};
  }

  [[nodiscard]] acceptance::RunInputV1 acceptance_input() {
    context.shared_output = shared_output;
    context.transfer = &transfer;
    return acceptance::RunInputV1{
        bridge::make_synthetic_layer3_bridge_model(resident.image, resident.offsets,
                                                   1, 2),
        platform, store,
        bridge::ContentAddressedFfnInputV1{input_bytes(), synthetic_input_sha256},
        shared_output};
  }

  [[nodiscard]] std::array<std::uint16_t, hidden_size> read_output(
      candidate::ModelSession& session) {
    std::array<std::uint16_t, hidden_size> result{};
    bridge::read_ffn_output(
        session,
        {reinterpret_cast<std::byte*>(result.data()), sizeof(result)}, transfer);
    return result;
  }

  void require_preserved_input(candidate::ModelSession& session,
                               const void* original_device) {
    const auto current = session.input(0);
    require(current.device == original_device,
            "Bridge reset changed the caller input address");
    std::array<std::uint16_t, hidden_size> actual{};
    transfer.download(current, std::as_writable_bytes(std::span(actual)));
    require(actual == input,
            "Bridge reset changed authenticated caller input bytes");
    require(transfer.upload_count() == 1,
            "Bridge reset test hid input loss with a repeated upload");
  }

  ResidentFixture resident;
  std::shared_ptr<HostPlatform> platform;
  std::shared_ptr<PluginContext> context_owner = std::make_shared<PluginContext>();
  PluginContext& context = *context_owner;
  std::shared_ptr<acceptance::SharedOutputCaptureV1> shared_output =
      std::make_shared<acceptance::SharedOutputCaptureV1>();
  std::shared_ptr<SyntheticRoutedStore> store;
  mirage::KernelRegistry registry;
  HostTransfer transfer;
  std::array<std::uint16_t, hidden_size> input{};
  std::array<std::uint16_t, hidden_size> expected_output{};
};

void require_plan_contract(const candidate::PlanSpec& plan) {
  require(plan.kernel_plugin_abi == 1 && plan.target_sm == "sm_121",
          "Bridge Plan identity differs");
  require(plan.nodes.size() == 4 && plan.buffers.size() == 6 &&
              plan.resident_operands.size() == 6 &&
              plan.routed_domains.size() == 1,
          "Bridge Plan cardinality differs");
  const std::array<std::string_view, 4> operations{
      "layer.3.router_gate", "layer.3.router_topk",
      "layer.3.routed_expert", "layer.3.shared_expert"};
  const std::array<std::string_view, 4> kernels{
      "glm_moe_dsa.router_gate_fp32.v1",
      "glm_moe_dsa.router_sigmoid_noaux_topk.v1",
      "glm_moe_dsa.fp8_routed_expert.v1",
      "glm_moe_dsa.fp8_shared_expert.v1"};
  const std::array<candidate::NodeKind, 4> kinds{
      candidate::NodeKind::resident, candidate::NodeKind::router,
      candidate::NodeKind::routed_expert, candidate::NodeKind::resident};
  for (std::size_t index = 0; index < plan.nodes.size(); ++index) {
    require(plan.nodes[index].operation_id == operations[index] &&
                plan.nodes[index].kernel_id == kernels[index] &&
                plan.nodes[index].kind == kinds[index],
            "Bridge Plan node order differs");
    if (index == 0) {
      require(plan.nodes[index].dependencies.empty(),
              "first Bridge node has a dependency");
    } else {
      require(plan.nodes[index].dependencies ==
                  std::vector<std::size_t>{index - 1},
              "Bridge Plan dependency chain differs");
    }
  }
  const auto& domain = plan.routed_domains[0];
  require(plan.nodes[0].workspace_bytes == 0 &&
              plan.nodes[1].workspace_bytes == 0 &&
              plan.nodes[2].workspace_bytes == workspace_bytes &&
              plan.nodes[3].workspace_bytes == shared_workspace_bytes &&
              plan.nodes[3].workspace_alignment == 256,
          "Bridge workspace contract differs");
  require(domain.domain_id == "layer.3.routed" && domain.layer_id == 3 &&
              domain.router_node == 1 && domain.expert_node == 2 &&
              domain.expert_id_start == 0 && domain.expert_count == 256 &&
              domain.top_k == 8 && domain.expert_pool == 0 &&
              domain.expert_kernel_id == routed_kernel &&
              domain.quantization_id == routed_quantization,
          "Bridge routed domain differs");
}

void require_trace(const PluginContext& context, const std::size_t runs) {
  const std::array<int, 4> one_run{10, 20, 30, 40};
  require(context.trace_count == runs * one_run.size(),
          "Bridge launch count differs");
  for (std::size_t run = 0; run < runs; ++run) {
    for (std::size_t index = 0; index < one_run.size(); ++index) {
      require(context.trace[run * one_run.size() + index] == one_run[index],
              "Bridge Plan launch order differs");
    }
  }
}

void test_plan_and_fixture_transfer_fail_closed() {
  Fixture fixture;
  auto model = bridge::make_synthetic_layer3_bridge_model(
      fixture.resident.image, fixture.resident.offsets, 1, 2);
  require_plan_contract(model.plan);
  auto runtime = fixture.activate_runtime();
  auto session = runtime->open_session();
  std::array<std::byte, 2> undersized{};
  bool rejected = false;
  try {
    bridge::inject_ffn_input(
        session,
        bridge::ContentAddressedFfnInputV1{undersized,
                                           synthetic_input_sha256},
        fixture.transfer);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "undersized Bridge fixture was accepted");

  rejected = false;
  try {
    bridge::inject_ffn_input(
        session,
        bridge::ContentAddressedFfnInputV1{fixture.input_bytes(), "NOT-SHA256"},
        fixture.transfer);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "malformed Bridge fixture identity was accepted");

  auto corrupted = fixture.input;
  corrupted[0] ^= 1U;
  rejected = false;
  try {
    bridge::inject_ffn_input(
        session,
        bridge::ContentAddressedFfnInputV1{
            {reinterpret_cast<const std::byte*>(corrupted.data()),
             sizeof(corrupted)},
            synthetic_input_sha256},
        fixture.transfer);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  require(rejected, "corrupted Bridge fixture passed transfer authentication");
}

void test_two_bridge_activations_keep_their_own_resident_contexts() {
  Fixture first;
  Fixture second;
  auto first_runtime = first.activate_runtime();
  auto second_runtime = second.activate_runtime();
  auto first_session = first_runtime->open_session();
  auto second_session = second_runtime->open_session();
  bridge::inject_ffn_input(
      first_session, {first.input_bytes(), synthetic_input_sha256}, first.transfer);
  bridge::inject_ffn_input(
      second_session, {second.input_bytes(), synthetic_input_sha256}, second.transfer);
  run_without_heap(first_session);
  run_without_heap(second_session);
  require(first.read_output(first_session) == first.expected_output &&
              second.read_output(second_session) == second.expected_output,
          "independent Bridge activations used another fixture's Resident context");
  require_trace(first.context, 1);
  require_trace(second.context, 1);
}

void test_activation_rejects_unclosed_resident_before_allocation() {
  Fixture fixture;
  auto bad_offsets = fixture.resident.offsets;
  bad_offsets.router_correction_bias = bad_offsets.router_weight;
  require_runtime_error(
      [&] {
        auto ignored = bridge::activate_synthetic_layer3_bridge(
            bridge::SyntheticActivationV1{fixture.resident.image, bad_offsets,
                                          fixture.platform, fixture.store, 1, 2},
            fixture.registry);
        static_cast<void>(ignored);
      },
      candidate::ModelRuntimeErrorCode::invalid_plan,
      "overlapping Bridge Resident views were accepted");
  require(fixture.platform->allocation_calls() == 0 &&
              fixture.platform->active_allocations() == 0,
          "invalid Bridge Resident image reached platform allocation");
}

void test_shared_workspace_contract_is_strict_before_allocation() {
  for (const auto invalid_bytes : {std::size_t{0}, shared_workspace_bytes - 1,
                                    shared_workspace_bytes + 256}) {
    Fixture fixture;
    auto model = bridge::make_synthetic_layer3_bridge_model(
        fixture.resident.image, fixture.resident.offsets, 1, 2);
    model.plan.nodes[3].workspace_bytes = invalid_bytes;
    require_runtime_error(
        [&] {
          auto ignored = candidate::ModelRuntime::activate(
              std::move(model), fixture.registry, fixture.platform,
              {fixture.store});
          static_cast<void>(ignored);
        },
        candidate::ModelRuntimeErrorCode::unsupported_plugin,
        "invalid shared workspace was accepted");
    require(fixture.platform->allocation_calls() == 0 &&
                fixture.context.trace_count == 0,
            "invalid shared workspace reached allocation or dispatch");
  }
}

void test_cold_warm_route_order_addition_and_reset() {
  Fixture fixture;
  const auto baseline_allocations = fixture.platform->allocation_calls();
  const auto baseline_bytes = fixture.platform->active_bytes();
  {
    auto runtime = fixture.activate_runtime();
    require(fixture.platform->active_allocations() == 3 &&
                fixture.platform->active_streams() == 1 &&
                fixture.platform->active_events() == 1,
            "Bridge activation resources differ");
    const auto activated_allocations = fixture.platform->allocation_calls();
    const auto activated_bytes = fixture.platform->active_bytes();
    require(activated_allocations == baseline_allocations + 3 &&
                activated_bytes > baseline_bytes,
            "Bridge activation did not reserve bounded resources");

    auto session = runtime->open_session();
    bridge::inject_ffn_input(
        session,
        bridge::ContentAddressedFfnInputV1{fixture.input_bytes(),
                                           synthetic_input_sha256},
        fixture.transfer);
    const auto* original_input = session.input(0).device;
    fixture.require_preserved_input(session, original_input);
    session.reset();
    fixture.require_preserved_input(session, original_input);
    run_without_heap(session);
    require(fixture.read_output(session) == fixture.expected_output,
            "cold Bridge final addition differs");
    require(fixture.store->faults() == 8 && fixture.store->hits() == 0 &&
                fixture.store->active_leases() == 0 &&
                fixture.store->observed_ids() == synthetic_routes &&
                fixture.store->observed_weights() == synthetic_weights,
            "cold Bridge fault/route evidence differs");

    run_without_heap(session);
    require(fixture.read_output(session) == fixture.expected_output,
            "warm Bridge final addition differs");
    require(fixture.store->faults() == 8 && fixture.store->hits() == 8 &&
                fixture.store->acquires() == 2 &&
                fixture.store->launches() == 2 &&
                fixture.store->active_leases() == 0,
            "warm Bridge hit evidence differs");

    session.reset();
    require(session.snapshot().position == 0 &&
                !session.snapshot().poisoned,
            "Bridge reset did not restore the session");
    fixture.require_preserved_input(session, original_input);
    run_without_heap(session);
    require(fixture.read_output(session) == fixture.expected_output,
            "reset Bridge final addition differs");
    require(fixture.store->faults() == 8 && fixture.store->hits() == 16 &&
                fixture.store->acquires() == 3 &&
                fixture.store->launches() == 3 &&
                fixture.store->active_leases() == 0,
            "reset Bridge cache lifecycle differs");
    require_trace(fixture.context, 3);

    for (std::size_t iteration = 0; iteration < 1000; ++iteration) {
      session.reset();
      fixture.require_preserved_input(session, original_input);
    }
    require(fixture.platform->allocation_calls() == activated_allocations &&
                fixture.platform->active_bytes() == activated_bytes &&
                fixture.platform->active_allocations() == 3,
            "repeated Bridge reset changed allocation ownership");
  }
  require(fixture.platform->active_allocations() == 0 &&
              fixture.platform->active_streams() == 0 &&
              fixture.platform->active_events() == 0 &&
              fixture.platform->active_bytes() == 0,
          "Bridge Runtime resources survived destruction");
}

void test_routed_launch_failure_releases_and_reset_recovers() {
  Fixture fixture;
  auto runtime = fixture.activate_runtime();
  auto session = runtime->open_session();
  bridge::inject_ffn_input(
      session,
      bridge::ContentAddressedFfnInputV1{fixture.input_bytes(),
                                         synthetic_input_sha256},
      fixture.transfer);
  fixture.store->fail_next_launch();
  require_runtime_error(
      [&] { session.run(1); }, candidate::ModelRuntimeErrorCode::launch_failure,
      "routed launch failure mapping differs");
  require(session.snapshot().poisoned &&
              fixture.store->active_leases() == 0 &&
              fixture.store->faults() == 8 && fixture.store->launches() == 0,
          "routed launch failure did not release every Lease");
  session.reset();
  session.run(1);
  require(fixture.read_output(session) == fixture.expected_output &&
              fixture.store->hits() == 8 &&
              fixture.store->active_leases() == 0,
          "routed launch failure reset did not recover");
}

void test_fault_and_final_plugin_failures_release_and_recover() {
  {
    Fixture fixture;
    auto runtime = fixture.activate_runtime();
    auto session = runtime->open_session();
    bridge::inject_ffn_input(
        session,
        bridge::ContentAddressedFfnInputV1{fixture.input_bytes(),
                                           synthetic_input_sha256},
        fixture.transfer);
    fixture.store->fail_next_io();
    require_runtime_error(
        [&] { session.run(1); }, candidate::ModelRuntimeErrorCode::io_failure,
        "Expert fault failure mapping differs");
    require(session.snapshot().poisoned &&
                fixture.store->active_leases() == 0 &&
                fixture.store->faults() == 0,
            "Expert fault failure leaked a Lease");
    session.reset();
    session.run(1);
    require(fixture.store->faults() == 8 &&
                fixture.store->active_leases() == 0,
            "Expert fault reset did not recover");
  }
  {
    Fixture fixture;
    auto runtime = fixture.activate_runtime();
    auto session = runtime->open_session();
    bridge::inject_ffn_input(
        session,
        bridge::ContentAddressedFfnInputV1{fixture.input_bytes(),
                                           synthetic_input_sha256},
        fixture.transfer);
    fixture.context.fail_shared = true;
    require_runtime_error(
        [&] { session.run(1); }, candidate::ModelRuntimeErrorCode::launch_failure,
        "final Resident failure mapping differs");
    require(session.snapshot().poisoned &&
                fixture.store->active_leases() == 0 &&
                fixture.store->releases() >= 1,
            "final Resident failure left an Expert Lease active");
    session.reset();
    session.run(1);
    require(fixture.read_output(session) == fixture.expected_output,
            "final Resident failure reset did not recover");
  }
}

void test_cancel_before_dispatch_is_fail_closed_and_resettable() {
  Fixture fixture;
  auto runtime = fixture.activate_runtime();
  auto session = runtime->open_session();
  bridge::inject_ffn_input(
      session,
      bridge::ContentAddressedFfnInputV1{fixture.input_bytes(),
                                         synthetic_input_sha256},
      fixture.transfer);
  session.cancel();
  require_runtime_error(
      [&] { session.run(1); }, candidate::ModelRuntimeErrorCode::cancelled,
      "Bridge cancellation mapping differs");
  require(session.snapshot().poisoned && fixture.store->faults() == 0 &&
              fixture.store->active_leases() == 0 &&
              fixture.context.trace_count == 0,
          "cancelled Bridge reached Plugin or Expert dispatch");
  session.reset();
  run_without_heap(session);
  require(fixture.read_output(session) == fixture.expected_output,
          "cancelled Bridge did not recover after reset");
}

void test_acceptance_observes_cold_warm_reset_without_route_injection() {
  Fixture fixture;
  acceptance::DemandDiagnosticV1 diagnostic;
  const auto evidence = acceptance::run(
      fixture.acceptance_input(), fixture.registry, fixture.transfer,
      [&] { return fixture.store->snapshot(); }, &diagnostic);
  require(evidence.completed_steps == 3 && evidence.reset_count == 1000 &&
              evidence.reserved_session_bytes > 0 &&
              evidence.pool_before.faults == 0 && diagnostic.reached_acquire &&
              diagnostic.step == 2 && diagnostic.demand_count == top_k,
          "acceptance baseline/reset evidence differs");
  require(fixture.transfer.upload_count() == 1,
          "acceptance did not retain one verified input across resets");
  for (std::size_t step = 0; step < evidence.steps.size(); ++step) {
    const auto& row = evidence.steps[step];
    require(row.route_ids == synthetic_routes && row.route_weights == synthetic_weights &&
                row.combined_output == fixture.expected_output &&
                row.demand_count == top_k && row.pool_after.faults == 8 &&
                row.pool_after.acquisitions == step + 1,
            "acceptance route/combined/telemetry evidence differs");
    for (std::size_t index = 0; index < top_k; ++index) {
      require(row.demand[index] == mirage::ExpertKey{3, synthetic_routes[index]},
              "acceptance did not observe real synthetic demand");
    }
    for (std::size_t index = 0; index < hidden_size; ++index) {
      require(row.routed_output[index] == bf16_from_float(
                  2.0F * float_from_bf16(fixture.input[index]) + 4.0F),
              "acceptance routed capture happened after scratch reuse");
      constexpr std::array<std::uint16_t, 7> shared_pattern{
          0xc110, 0xc0c0, 0xc040, 0x0000, 0x4040, 0x40c0, 0x4110};
      require(row.shared_output[index] == shared_pattern[index % 7],
              "acceptance did not capture shared output before final-add");
    }
  }
  require(fixture.store->active_leases() == 0 &&
              fixture.platform->active_allocations() == 0 &&
              fixture.platform->active_streams() == 0 &&
              fixture.platform->active_events() == 0,
          "acceptance run did not destroy its Runtime resources");
}

void test_acceptance_preserves_demand_when_acquire_fails() {
  Fixture fixture;
  fixture.store->fail_next_io();
  acceptance::DemandDiagnosticV1 diagnostic;
  require_runtime_error(
      [&] {
        static_cast<void>(acceptance::run(
            fixture.acceptance_input(), fixture.registry, fixture.transfer,
            [&] { return fixture.store->snapshot(); }, &diagnostic));
      },
      candidate::ModelRuntimeErrorCode::io_failure,
      "acceptance acquisition error was not propagated");
  require(diagnostic.reached_acquire && diagnostic.demand_count == 8 &&
              diagnostic.step == 0 && fixture.store->launches() == 0,
          "failed acquire erased demand diagnostics");
  for (std::size_t index = 0; index < top_k; ++index) {
    require(diagnostic.demand[index] == mirage::ExpertKey{3, synthetic_routes[index]},
            "failed acquire demand order differs");
  }
}

void test_acceptance_pool_gates_fail_closed() {
  // Each injected observation violates a separate part of the strict pool gate.
  for (int fault = 0; fault < 9; ++fault) {
    Fixture fixture;
    std::size_t calls = 0;
    bool rejected = false;
    try {
      static_cast<void>(acceptance::run(
          fixture.acceptance_input(), fixture.registry, fixture.transfer, [&] {
            auto snapshot = fixture.store->snapshot();
            const auto call = calls++;
            if (fault == 0 && call == 0) snapshot.activation_prewarm_reads = 1;
            if (fault == 1 && call == 0) snapshot.ready_pages = 1;
            if (fault == 2 && call == 1) snapshot.faults = 7;
            if (fault == 3 && call == 1) snapshot.filesystem_bytes = 0;
            if (fault == 4 && call == 2) ++snapshot.filesystem_reads;
            if (fault == 5 && call == 2) ++snapshot.faults;
            if (fault == 6 && call == 1) snapshot.pinned_pages = 1;
            if (fault == 7 && call == 2) ++snapshot.open_files;
            if (fault == 8 && call == 1) snapshot.acquisitions = 0;
            return snapshot;
          }));
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected && fixture.store->active_leases() == 0 &&
                fixture.platform->active_allocations() == 0,
            "acceptance pool gate passed invalid evidence or leaked resources");
  }
}

void test_acceptance_capture_failure_still_releases_leases() {
  // IDs, weights, routed output, pre-add shared output, and combined output.
  for (std::size_t failed_call = 1; failed_call <= 15; ++failed_call) {
    Fixture fixture;
    fixture.transfer.fail_download_call(failed_call);
    acceptance::ExecutionEvidenceV1 captured;
    bool rejected = false;
    try {
      static_cast<void>(acceptance::run(
          fixture.acceptance_input(), fixture.registry, fixture.transfer,
          [&] { return fixture.store->snapshot(); }, nullptr, &captured));
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected && fixture.store->active_leases() == 0 &&
                fixture.platform->active_allocations() == 0,
            "acceptance capture failure was accepted or leaked leases");
    require(captured.completed_steps == (failed_call - 1) / 5,
            "capture failure lost a completed prefix or admitted a partial step");
    for (std::size_t index = 0; index < captured.completed_steps; ++index) {
      require(captured.steps[index].route_ids == synthetic_routes &&
                  captured.steps[index].combined_output == fixture.expected_output,
              "capture failure changed a completed observation");
    }
  }
}

void test_acceptance_warm_numerical_drift_is_not_a_pass() {
  Fixture fixture;
  // Corrupt only the second observation's FP32 weight, not the Router buffer.
  fixture.transfer.corrupt_download_call(7);
  bool rejected = false;
  acceptance::ExecutionEvidenceV1 captured;
  try {
    static_cast<void>(acceptance::run(
        fixture.acceptance_input(), fixture.registry, fixture.transfer,
        [&] { return fixture.store->snapshot(); }, nullptr, &captured));
  } catch (const std::runtime_error& error) {
    rejected = std::string_view(error.what()).find("repeatability") != std::string_view::npos;
  }
  require(rejected && fixture.store->active_leases() == 0,
          "acceptance warm numerical drift passed");
  require(captured.completed_steps == 2 && captured.reset_count == 0 &&
              captured.steps[0].route_weights == synthetic_weights &&
              captured.steps[1].route_weights != synthetic_weights &&
              captured.steps[1].combined_output == fixture.expected_output,
          "failed numerical gate erased completed actual observations");
}

void test_reference_gate_rejects_repeatable_but_wrong_routed_output() {
  // Independent literal expectations, not the synthetic Plugin's formula.
  std::array<std::uint16_t, hidden_size> routed, shared, combined;
  routed.fill(0x4000);    // 2
  shared.fill(0x3f80);    // 1
  combined.fill(0x4040);  // 3
  const acceptance::ReferenceOutputsV1 reference{
      std::as_bytes(std::span(synthetic_routes)),
      std::as_bytes(std::span(synthetic_weights)),
      std::as_bytes(std::span(routed)), std::as_bytes(std::span(shared)),
      std::as_bytes(std::span(combined))};
  acceptance::ExecutionEvidenceV1 evidence;
  evidence.completed_steps = 3;
  for (auto& step : evidence.steps) {
    step.route_ids = synthetic_routes;
    step.route_weights = synthetic_weights;
    step.routed_output.fill(0x4080);  // Wrong by 100%, but identical every run.
    step.shared_output.fill(0x3f80);
    step.combined_output.fill(0x4040);
  }
  bool rejected = false;
  try {
    static_cast<void>(acceptance::verify_reference(evidence, reference));
  } catch (const std::runtime_error& error) {
    rejected = std::string_view(error.what()).find("routed_output") !=
               std::string_view::npos;
  }
  require(rejected, "repeatable but wrong routed output passed the reference gate");
}

void test_reference_fixed_gates_cover_every_observed_role() {
  std::array<std::uint16_t, hidden_size> routed, shared, combined;
  routed.fill(0x4000);
  shared.fill(0x3f80);
  combined.fill(0x4040);
  auto ids = synthetic_routes;
  auto weights = synthetic_weights;
  const acceptance::ReferenceOutputsV1 reference{
      std::as_bytes(std::span(ids)), std::as_bytes(std::span(weights)),
      std::as_bytes(std::span(routed)), std::as_bytes(std::span(shared)),
      std::as_bytes(std::span(combined))};
  acceptance::ExecutionEvidenceV1 correct;
  correct.completed_steps = 3;
  for (auto& step : correct.steps) {
    step.route_ids = synthetic_routes;
    step.route_weights = synthetic_weights;
    step.routed_output.fill(0x4000);
    step.shared_output.fill(0x3f80);
    step.combined_output.fill(0x4040);
  }
  const auto exact = acceptance::verify_reference(correct, reference);
  for (const auto& step : exact) {
    require(step.route_weights.exact_elements == 8 &&
                step.routed_output.exact_elements == hidden_size &&
                step.shared_output.exact_elements == hidden_size &&
                step.combined_output.cosine == 1 &&
                step.combined_output.normalized_rmse == 0,
            "exact reference fixture did not pass the fixed gates");
  }
  // A real fixed tolerance, not bitwise-only floating acceptance.
  auto nearby = correct;
  for (auto& step : nearby.steps) step.shared_output.fill(0x3f81);  // 1 + 1/128
  require(acceptance::verify_reference(nearby, reference)[0].shared_output.normalized_rmse ==
              1.0 / 128.0,
          "in-gate BF16 rounding was rejected");

  auto close_weights = correct;
  close_weights.steps[0].route_weights[0] += 1e-6F;
  require(acceptance::verify_reference(close_weights, reference)[0].route_weights.max_abs <= 2e-6,
          "Router weights inside the standalone absolute gate were rejected");
  close_weights.steps[2].route_weights[0] += 3e-6F;
  bool weights_rejected = false;
  try {
    static_cast<void>(acceptance::verify_reference(close_weights, reference));
  } catch (const std::runtime_error& error) {
    weights_rejected = std::string_view(error.what()).find("route_weights") !=
                       std::string_view::npos;
  }
  require(weights_rejected,
          "Bridge relaxed the standalone Router weight max_abs<=2e-6 gate");

  auto zero_weights = correct;
  for (auto& step : zero_weights.steps) step.route_weights.fill(0);
  weights.fill(0);
  weights_rejected = false;
  try {
    static_cast<void>(acceptance::verify_reference(zero_weights, reference));
  } catch (const std::runtime_error& error) {
    weights_rejected = std::string_view(error.what()).find("route_weights") !=
                       std::string_view::npos;
  }
  require(weights_rejected,
          "Bridge relaxed the standalone Router nonzero-weight-norm gate");
  weights = synthetic_weights;

  for (int fault = 0; fault < 16; ++fault) {
    auto wrong = correct;
    auto expected = reference;
    // Vary the step too: checking only cold evidence is insufficient.
    auto& step = wrong.steps[static_cast<std::size_t>(fault) % 3];
    if (fault == 0) std::swap(step.route_ids[0], step.route_ids[1]);
    if (fault == 1) step.route_weights[0] *= 2;
    if (fault == 2) step.routed_output.fill(0x4080);
    if (fault == 3) step.shared_output.fill(0x3f82);  // 1 + 1/64 exceeds .01.
    if (fault == 4) step.combined_output.fill(0xc040);
    if (fault == 5) step.shared_output[0] = 0x7fc0;  // BF16 NaN.
    if (fault == 6) step.route_weights[0] = std::numeric_limits<float>::infinity();
    if (fault == 7) expected.route_ids = expected.route_ids.first(28);
    if (fault == 8) expected.shared_output = expected.shared_output.first(12286);
    if (fault == 9) ids[0] = ids[1];
    if (fault == 10) shared[0] = 0x7f80;  // Non-finite reference is not an Oracle.
    if (fault == 11) ids[0] = 256;
    if (fault == 12) expected.route_weights = expected.route_weights.first(28);
    if (fault == 13) expected.routed_output = {};
    if (fault == 14) expected.combined_output = expected.combined_output.first(12286);
    if (fault == 15) wrong.completed_steps = 2;
    bool rejected = false;
    try {
      static_cast<void>(acceptance::verify_reference(wrong, expected));
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected, "invalid route/floating/reference role passed a fixed gate");
    ids = synthetic_routes;
    shared.fill(0x3f80);
  }
}

void test_shared_capture_precedes_destructive_final_add() {
  std::array<std::uint16_t, hidden_size> device_output;
  device_output.fill(0x3f80);  // shared=1
  candidate::BufferView view;
  view.device = device_output.data();
  view.bytes = sizeof(device_output);
  view.dtype = mirage::ScalarType::bf16;
  view.rank = 2;
  view.shape[0] = 1;
  view.shape[1] = hidden_size;
  view.element_strides[0] = hidden_size;
  view.element_strides[1] = 1;
  HostTransfer transfer;
  acceptance::SharedOutputCaptureV1 capture;
  capture.capture(view, transfer);
  // BF16 RNE(256 + 1) == 256. Subtracting routed=256 would falsely report 0.
  device_output.fill(0x4380);
  require(capture.captures == 1 && capture.output[0] == 0x3f80 &&
              capture.output.back() == 0x3f80,
          "shared capture was reconstructed from rounded final-add operands");
  bool rejected = false;
  try {
    capture.capture(view, transfer);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  require(rejected, "duplicate shared capture was accepted");
  for (int fault = 0; fault < 7; ++fault) {
    auto malformed = view;
    if (fault == 0) --malformed.bytes;
    if (fault == 1) malformed.device = nullptr;
    if (fault == 2) malformed.dtype = mirage::ScalarType::fp32;
    if (fault == 3) malformed.rank = 1;
    if (fault == 4) malformed.shape[0] = 2;
    if (fault == 5) --malformed.shape[1];
    if (fault == 6) malformed.element_strides[1] = 2;
    capture.captures = 0;
    rejected = false;
    try {
      capture.capture(malformed, transfer);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected && capture.captures == 0 && capture.output[0] == 0x3f80,
            "malformed shared capture was accepted or overwrote prior evidence");
  }
}

void test_shared_capture_does_not_turn_failed_final_add_into_acceptance() {
  std::shared_ptr<acceptance::SharedOutputCaptureV1> retained_capture;
  {
    Fixture failed;
    retained_capture = failed.shared_output;
    failed.context.fail_final_add = true;
    require_runtime_error(
        [&] {
          static_cast<void>(acceptance::run(
              failed.acceptance_input(), failed.registry, failed.transfer,
              [&] { return failed.store->snapshot(); }));
        },
        candidate::ModelRuntimeErrorCode::launch_failure,
        "a captured shared output hid final-add failure");
    require(retained_capture->captures == 1 && failed.store->active_leases() == 0 &&
                failed.platform->active_allocations() == 0 &&
                failed.platform->active_streams() == 0 &&
                failed.platform->active_events() == 0,
            "late shared failure did not unwind every native resource owner");
  }
  // Reusing activation-owned diagnostic storage cannot reuse a previous step.
  Fixture fresh;
  fresh.shared_output = retained_capture;
  retained_capture->output.fill(0x7fc0);
  const auto evidence = acceptance::run(
      fresh.acceptance_input(), fresh.registry, fresh.transfer,
      [&] { return fresh.store->snapshot(); });
  require(retained_capture->captures == 1 && evidence.steps[0].shared_output[0] == 0xc110 &&
              evidence.steps[2].shared_output[0] == 0xc110 &&
              fresh.store->active_leases() == 0 && fresh.platform->active_allocations() == 0,
          "new activation reused stale shared evidence after a failed run");
}

void test_acceptance_requires_fresh_direct_shared_capture() {
  Fixture fixture;
  auto input = fixture.acceptance_input();
  fixture.context.shared_output.reset();  // Simulate a missing native observer.
  fixture.shared_output->captures = 1;     // A previous standalone run is not evidence.
  bool rejected = false;
  try {
    static_cast<void>(acceptance::run(
        std::move(input), fixture.registry, fixture.transfer,
        [&] { return fixture.store->snapshot(); }));
  } catch (const std::runtime_error& error) {
    rejected = std::string_view(error.what()).find("direct shared") !=
               std::string_view::npos;
  }
  require(rejected && fixture.store->active_leases() == 0 &&
              fixture.platform->active_allocations() == 0,
          "missing current-step shared capture passed or leaked resources");
}

void load_extracted_plan_only(const int argc, char** argv) {
  require(argc == 5 || argc == 6, "loader test requires path and both SHA-256s");
  Fixture fixture;
  const auto& offset = fixture.resident.offsets;
  std::array<bridge::ResidentBindingV1, 6> bindings{{
      {"resident.layer.3.router.weight", offset.router_weight},
      {"resident.layer.3.router.correction_bias", offset.router_correction_bias},
      {"resident.layer.3.shared.gate_up.weight", offset.shared_gate_up_weight},
      {"resident.layer.3.shared.gate_up.inverse_scale", offset.shared_gate_up_inverse_scale},
      {"resident.layer.3.shared.down.weight", offset.shared_down_weight},
      {"resident.layer.3.shared.down.inverse_scale", offset.shared_down_inverse_scale},
  }};
  if (argc == 6) bindings[1] = bindings[0];
  const auto model = bridge::load_bridge_plan(
      argv[2], argv[3], argv[4], fixture.resident.image, bindings);
  // Loading is deliberately not labeled an official numerical execution.
  std::cout << "loaded_only=1\nworkspace=" << model.plan.nodes[3].workspace_bytes
            << "\ncorrection_rank=" << model.plan.resident_operands[1].rank
            << "\ncorrection_shape0=" << model.plan.resident_operands[1].shape[0]
            << "\nfirst_buffer=" << model.plan.buffers[0].buffer_id
            << "\nsecond_buffer=" << model.plan.buffers[1].buffer_id << '\n';
}

}  // namespace

int main(const int argc, char** argv) {
  try {
    if (argc > 1) {
      require(std::string_view(argv[1]) == "--load-extracted", "unknown test option");
      load_extracted_plan_only(argc, argv);
      return EXIT_SUCCESS;
    }
    test_plan_and_fixture_transfer_fail_closed();
    test_two_bridge_activations_keep_their_own_resident_contexts();
    test_activation_rejects_unclosed_resident_before_allocation();
    test_shared_workspace_contract_is_strict_before_allocation();
    test_cold_warm_route_order_addition_and_reset();
    test_routed_launch_failure_releases_and_reset_recovers();
    test_fault_and_final_plugin_failures_release_and_recover();
    test_cancel_before_dispatch_is_fail_closed_and_resettable();
    test_acceptance_observes_cold_warm_reset_without_route_injection();
    test_acceptance_preserves_demand_when_acquire_fails();
    test_acceptance_pool_gates_fail_closed();
    test_acceptance_capture_failure_still_releases_leases();
    test_acceptance_warm_numerical_drift_is_not_a_pass();
    test_reference_gate_rejects_repeatable_but_wrong_routed_output();
    test_reference_fixed_gates_cover_every_observed_role();
    test_shared_capture_precedes_destructive_final_add();
    test_shared_capture_does_not_turn_failed_final_add_into_acceptance();
    test_acceptance_requires_fresh_direct_shared_capture();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  std::cout << "PASS: official-shape layer-3 Bridge synthetic lifecycle\n";
  return EXIT_SUCCESS;
}
