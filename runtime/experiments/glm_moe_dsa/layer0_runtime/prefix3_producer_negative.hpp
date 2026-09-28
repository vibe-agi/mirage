#pragma once
// Experiment-private, one Session's sequential p0..64 producer wiring test.
// inject() constructs the actual Probe wrapper before adding this outer tap.
// No replacement mathematics, allocation/synchronization at launch, or device
// content guard. Caller retains owners and drains even after a rejected launch.
// Main must also range-check the separate Probe pinned frame against both
// Storage allocations before construction: Probe intentionally exposes no host
// span. This tap checks Storage mutual disjointness and all borrowed Model
// views/workspace; it cannot introspect memory owned by an arbitrary Probe.
#include "prefix3_probe.hpp"

#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

namespace mirage::experiments::prefix3_producer_negative {
namespace probe = prefix3_probe;
enum class Case { control, wrong_predecessor, stale_buffer };
inline constexpr std::size_t ids_bytes = 8192, audit_bytes = 4 * ids_bytes;
inline constexpr auto invalid_launch = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
struct Storage {
  void* stale_device{};
  std::span<std::byte> audit;
  std::shared_ptr<const void> owner;
};
struct DeviceOps {
  bool (*copy_device)(void*, const void*, std::size_t, void*) noexcept{};
  bool (*copy_to_host)(void*, const void*, std::size_t, void*) noexcept{};
};
struct Evidence {
  // Enqueued copies only; host bytes become readable after caller's drain.
  std::array<probe::Endpoint, 4> captures{};
  std::size_t completed_positions{}, audit_mask{}, injections{};
  std::uintptr_t stream{}, p63_layer2{}, p64_layer1{}, p64_layer2{}, submitted{};
  std::uint64_t session_id{}, epoch{};
  std::int32_t delegate_status{};
  bool submitted_to_probe{}, probe_rejected{}, stale_copied{}, callback_failed{}, failed{}, finished{}, audit_ready{};
};
namespace detail {
struct Access;
inline bool range(const void* pointer, std::size_t bytes, std::size_t alignment = 1) noexcept {
  const auto value = reinterpret_cast<std::uintptr_t>(pointer);
  return value && bytes && value % alignment == 0 &&
      bytes <= std::numeric_limits<std::uintptr_t>::max() - value;
}
inline bool overlaps(const void* a, std::size_t an, const void* b, std::size_t bn) noexcept {
  const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
  return x < y + bn && y < x + an; // caller already validated both extents
}
inline bool name(const char* actual, const char* expected) noexcept {
  return actual && std::strcmp(actual, expected) == 0;
}
}  // namespace detail

class Injection final {
 public:
  Injection(Case selected, Storage storage, DeviceOps ops)
      : selected_(selected), storage_(std::move(storage)), ops_(ops) {
    if ((selected != Case::control && selected != Case::wrong_predecessor && selected != Case::stale_buffer) ||
        !storage_.owner || storage_.owner.use_count() == 0 ||
        storage_.audit.size() != audit_bytes ||
        !detail::range(storage_.audit.data(), audit_bytes, 4) ||
        !detail::range(storage_.stale_device, ids_bytes, 16) ||
        detail::overlaps(storage_.audit.data(), audit_bytes, storage_.stale_device, ids_bytes) ||
        !ops_.copy_device || !ops_.copy_to_host)
      throw std::invalid_argument("prefix3 negative requires owned disjoint preallocated storage and IO");
    std::memset(storage_.audit.data(), 0, audit_bytes);
  }
  [[nodiscard]] const Evidence& evidence() const noexcept { return evidence_; }
  // Caller attests actual completion of the stream; this does not perform or
  // independently prove CUDA synchronization. Once false, never recover/reuse.
  // True accepts complete experiment metadata, NOT a numerical/GPU gate. An
  // intended Probe rejection retains evidence.failed=true and its real status.
  [[nodiscard]] bool finish_after_drain(bool drained) noexcept {
    if (evidence_.finished || !drained) { misuse_ = true; evidence_.failed = true; return false; }
    evidence_.finished = true;
    evidence_.audit_ready = evidence_.audit_mask == 15;
    if (!terminal_ || misuse_ || evidence_.callback_failed || !evidence_.audit_ready || !probe_) {
      evidence_.failed = true;
      return false;
    }
    const bool accepted = selected_ == Case::control
        ? !evidence_.failed && evidence_.completed_positions == 65 &&
              !probe_->evidence().failed && probe_->evidence().total_launches == 60
        : (selected_ != Case::stale_buffer || evidence_.stale_copied) &&
        evidence_.completed_positions == 64 && evidence_.submitted_to_probe &&
        evidence_.probe_rejected && evidence_.delegate_status == invalid_launch;
    if (!accepted) evidence_.failed = true;
    return accepted;
  }

 private:
  friend struct detail::Access;
  std::int32_t fail(KernelStatusV1 status, bool callback = false) noexcept {
    evidence_.failed = true;
    evidence_.callback_failed |= callback;
    if (probe_) probe_->poison();
    return static_cast<std::int32_t>(status);
  }
  bool safe_memory(const ResidentLaunchV1& request) const noexcept {
    const auto& node = *request.descriptor;
    // Reuse this same experiment's frozen arities BEFORE borrowing arrays.
    // A corrupt count must not make our outer tap read past storage that the
    // actual Probe would reject. No Probe running state or private enter call.
    if (order_ >= std::size(probe::detail::operations) || order_ == 55) return false;
    const auto& expected = probe::detail::operations[order_];
    if (node.input_count != expected.inputs || node.output_count != expected.outputs ||
        node.mutable_state_count != expected.states || node.resident_operand_count != expected.operands)
      return false;
    const auto safe = [&](const void* pointer, std::size_t bytes) {
      return detail::range(pointer, bytes) &&
          !detail::overlaps(pointer, bytes, storage_.audit.data(), audit_bytes) &&
          !detail::overlaps(pointer, bytes, storage_.stale_device, ids_bytes);
    };
    const auto views = [&](const RuntimeTensorDescriptorV1* metadata, const auto* pointers,
                           std::size_t count, std::size_t maximum) {
      if (count > maximum || (count && (!metadata || !pointers))) return false;
      for (std::size_t i = 0; i < count; ++i)
        if (!metadata[i].buffer_id || !*metadata[i].buffer_id || !safe(pointers[i], metadata[i].bytes)) return false;
      return true;
    };
    if (!views(node.inputs, request.inputs, node.input_count, 5) ||
        !views(node.outputs, request.outputs, node.output_count, 3) ||
        !views(node.mutable_state, request.mutable_state, node.mutable_state_count, 2) ||
        node.resident_operand_count > 5 ||
        (node.resident_operand_count && (!node.resident_operands || !request.resident_operands))) return false;
    for (std::size_t i = 0; i < node.resident_operand_count; ++i)
      if (!safe(request.resident_operands[i], node.resident_operands[i].bytes)) return false;
    if (node.workspace_bytes && !safe(request.workspace, node.workspace_bytes)) return false;
    // Keep the actual p64 L1 result alive until it is submitted to the guard.
    if (evidence_.p64_layer1 && order_ > 23 && order_ <= 49) {
      const auto* source = reinterpret_cast<const void*>(evidence_.p64_layer1);
      for (std::size_t i = 0; i < node.output_count; ++i)
        if (detail::overlaps(source, ids_bytes, request.outputs[i], node.outputs[i].bytes)) return false;
      for (std::size_t i = 0; i < node.mutable_state_count; ++i)
        if (detail::overlaps(source, ids_bytes, request.mutable_state[i], node.mutable_state[i].bytes)) return false;
      if (node.workspace_bytes && detail::overlaps(source, ids_bytes, request.workspace, node.workspace_bytes))
        return false;
    }
    return true;
  }
  bool consumer_contract(const ResidentLaunchV1& request) const noexcept {
    // Freeze node49 descriptor/alignment and live-producer write checks.
    // An unrelated malformed request is an invalid experiment, not a detected
    // injected edge. The actual Probe still receives and rejects the mutation.
    const auto& node = *request.descriptor;
    if (!detail::name(node.operation_id, "layer.3.sparse_attention") ||
        !detail::name(node.kernel_id, "glm_moe_dsa.sparse_mla_attention.v1") ||
        !detail::name(node.target_sm, "sm_121") || node.input_count != 3 || node.output_count != 1 ||
        node.mutable_state_count != 0 || node.resident_operand_count != 0 ||
        node.workspace_bytes != 2105856 || node.workspace_alignment != 256 ||
        !detail::range(request.workspace, node.workspace_bytes, 256)) return false;
    const auto& view = node.inputs[2];
    if (!detail::name(view.buffer_id, "activation.layer.2.selected_positions") ||
        view.bytes != ids_bytes || view.dtype != ScalarType::int32 || view.rank != 2 ||
        !detail::range(request.inputs[2], ids_bytes, 4)) return false;
    constexpr std::int64_t shape[]{1, 2048, 0, 0}, strides[]{2048, 1, 0, 0};
    for (std::size_t i = 0; i < 4; ++i)
      if (view.shape[i] != shape[i] || view.element_strides[i] != strides[i]) return false;
    return !detail::overlaps(request.inputs[2], ids_bytes, request.outputs[0], node.outputs[0].bytes) &&
        !detail::overlaps(request.inputs[2], ids_bytes, request.workspace, node.workspace_bytes);
  }
  bool capture(std::size_t part, const void* pointer, void* stream) noexcept {
    if (part >= 4 || evidence_.audit_mask & (std::size_t{1} << part) ||
        !detail::range(pointer, ids_bytes, 4) ||
        !ops_.copy_to_host(storage_.audit.data() + part * ids_bytes, pointer, ids_bytes, stream))
      return false;
    const auto source = part == 1 || (part == 3 && selected_ == Case::wrong_predecessor)
        ? "activation.layer.1.selected_positions"
        : part == 3 && selected_ == Case::stale_buffer
            ? "experiment.p63.retained_selected_positions" : "activation.layer.2.selected_positions";
    evidence_.captures[part] = {reinterpret_cast<std::uintptr_t>(pointer),
        reinterpret_cast<std::uintptr_t>(stream), ids_bytes, order_, evidence_.epoch,
        evidence_.completed_positions, evidence_.session_id, source};
    evidence_.audit_mask |= std::size_t{1} << part;
    return true;
  }
  std::int32_t launch(const ResidentKernelBinding& delegate, void* instance,
                      const ResidentLaunchV1* request) noexcept {
    if (terminal_ || evidence_.finished || evidence_.failed) {
      misuse_ = true;
      return fail(KernelStatusV1::invalid_launch);
    }
    if (!probe_ || !request || !request->descriptor || request->tokens != 1 || !request->stream ||
        !request->session_id || request->position != evidence_.completed_positions || request->position >= 65)
      return fail(KernelStatusV1::invalid_launch);
    const auto before = probe_->evidence();
    if (before.failed || before.position != request->position || before.epoch != request->position + 1 ||
        before.total_launches != order_ || !safe_memory(*request))
      return fail(KernelStatusV1::invalid_launch);
    if (started_ && (evidence_.stream != reinterpret_cast<std::uintptr_t>(request->stream) ||
                     evidence_.session_id != request->session_id)) return fail(KernelStatusV1::invalid_launch);
    started_ = true;
    evidence_.stream = reinterpret_cast<std::uintptr_t>(request->stream);
    evidence_.session_id = request->session_id;
    evidence_.epoch = before.epoch;
    const bool consumer = request->position == 64 && order_ == 49;
    auto actual = *request;
    std::array<const void*, 3> inputs{};
    if (consumer) {
      if (!consumer_contract(*request) || evidence_.audit_mask != 7 ||
          !before.producer_recorded || before.consumer_recorded ||
          request->descriptor->input_count != 3 ||
          request->inputs[2] != reinterpret_cast<const void*>(evidence_.p64_layer2) ||
          before.producer.pointer != evidence_.p64_layer2 ||
          evidence_.p64_layer1 == evidence_.p64_layer2 || !evidence_.p64_layer1)
        return fail(KernelStatusV1::invalid_launch);
      const void* submitted = request->inputs[2];
      if (selected_ == Case::wrong_predecessor) {
        submitted = reinterpret_cast<const void*>(evidence_.p64_layer1);
        ++evidence_.injections;
      } else if (selected_ == Case::stale_buffer) {
        if (!evidence_.stale_copied) return fail(KernelStatusV1::invalid_launch);
        submitted = storage_.stale_device;
        ++evidence_.injections;
      }
      if (!capture(3, submitted, request->stream)) return fail(KernelStatusV1::launch_failure, true);
      inputs = {request->inputs[0], request->inputs[1], submitted};
      actual.inputs = inputs.data();
      evidence_.submitted = reinterpret_cast<std::uintptr_t>(submitted);
      evidence_.submitted_to_probe = true;
    }
    const auto status = delegate.plugin.launch(instance, &actual);
    evidence_.delegate_status = status;
    if (status != 0) {
      const auto& after = probe_->evidence();
      evidence_.probe_rejected = consumer && selected_ != Case::control && status == invalid_launch &&
          after.failed && after.total_launches == before.total_launches &&
          after.copies == before.copies && !after.consumer_recorded;
      terminal_ = evidence_.probe_rejected;
      return fail(static_cast<KernelStatusV1>(status));
    }
    if (request->position == 63 && order_ == 37) {
      evidence_.p63_layer2 = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
      if (!capture(0, request->outputs[0], request->stream)) return fail(KernelStatusV1::launch_failure, true);
      if (selected_ == Case::stale_buffer) {
        if (!ops_.copy_device(storage_.stale_device, request->outputs[0], ids_bytes, request->stream))
          return fail(KernelStatusV1::launch_failure, true);
        evidence_.stale_copied = true;
      }
    }
    if (request->position == 64 && (order_ == 23 || order_ == 37)) {
      const auto pointer = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
      if (order_ == 23) evidence_.p64_layer1 = pointer;
      else evidence_.p64_layer2 = pointer;
      if (!capture(order_ == 23 ? 1 : 2, request->outputs[0], request->stream))
        return fail(KernelStatusV1::launch_failure, true);
    }
    if (++order_ == 55) ++order_; // routed node55 is still executed by the actual Probe
    if (order_ == 60) {
      order_ = 0;
      if (++evidence_.completed_positions == 65) terminal_ = true;
    }
    return 0;
  }
  const Case selected_;
  const Storage storage_;
  const DeviceOps ops_;
  std::shared_ptr<probe::Probe> probe_;
  Evidence evidence_{};
  std::size_t order_{};
  bool started_{}, terminal_{}, misuse_{};
};

namespace detail {
struct Activation {
  ResidentKernelBinding delegate;
  std::shared_ptr<Injection> injection;
};
struct Instance {
  Activation activation;
  void* delegate{};
  ~Instance() { if (delegate) activation.delegate.plugin.destroy(delegate); }
};
struct Access {
  static void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
                      std::size_t count, const char** reason) noexcept {
    if (reason) *reason = nullptr;
    const auto* input = static_cast<const Activation*>(opaque);
    if (!input || !input->delegate.activation_input || !input->injection) return nullptr;
    if (input->injection->started_ || input->injection->evidence_.failed) {
      (void)input->injection->fail(KernelStatusV1::invalid_launch);
      return nullptr;
    }
    try {
      auto instance = std::make_unique<Instance>(Instance{*input, nullptr});
      instance->delegate = input->delegate.plugin.create(input->delegate.activation_input.get(), nodes, count, reason);
      if (!instance->delegate) {
        (void)input->injection->fail(KernelStatusV1::launch_failure);
        return nullptr;
      }
      return instance.release();
    } catch (...) {
      (void)input->injection->fail(KernelStatusV1::launch_failure);
      if (reason) *reason = "cannot allocate prefix3 negative activation";
      return nullptr;
    }
  }
  static void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }
  static std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
    const auto* instance = static_cast<const Instance*>(opaque);
    if (!instance) return invalid_launch;
    return instance->activation.injection->launch(instance->activation.delegate, instance->delegate, request);
  }
  static ResidentKernelBinding bind(const ResidentKernelPluginV1& native,
      std::shared_ptr<const void> owner, std::shared_ptr<probe::Probe> observer,
      std::shared_ptr<Injection> injection) {
    if (!owner || owner.use_count() == 0 || !observer || observer.use_count() == 0 ||
        !injection || injection.use_count() == 0 || injection->started_ || injection->evidence_.failed ||
        (injection->probe_ && injection->probe_ != observer) || native.launch == &launch)
      throw std::invalid_argument("prefix3 injection requires one owned matched Probe and native Plugin");
    auto observed = probe::observe(native, std::move(owner), observer);
    injection->probe_ = std::move(observer);
    auto wrapped = observed.plugin;
    wrapped.create = &create; wrapped.destroy = &destroy; wrapped.launch = &launch;
    return {wrapped, std::make_shared<const Activation>(Activation{std::move(observed), std::move(injection)})};
  }
};
}  // namespace detail
inline ResidentKernelBinding inject(const ResidentKernelPluginV1& native,
    std::shared_ptr<const void> owner, std::shared_ptr<probe::Probe> observer,
    std::shared_ptr<Injection> injection) {
  return detail::Access::bind(native, std::move(owner), std::move(observer), std::move(injection));
}
}  // namespace mirage::experiments::prefix3_producer_negative
