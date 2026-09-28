#include "layer3_bridge_acceptance.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace mirage::experiments::glm_moe_dsa::bridge_runtime::acceptance {
namespace {

[[nodiscard]] std::uint32_t little_endian(
    const std::span<const std::byte> bytes, const std::size_t offset,
    const std::size_t width) {
  std::uint32_t result = 0;
  for (std::size_t index = 0; index < width; ++index) {
    result |= std::to_integer<std::uint32_t>(bytes[offset + index]) << (8 * index);
  }
  return result;
}

template <typename Scalar, std::size_t Count>
[[nodiscard]] NumericalEvidenceV1 compare_floating(
    const std::array<Scalar, Count>& actual,
    const std::span<const std::byte> expected, const std::string& context) {
  if (expected.size() != sizeof(actual)) {
    throw std::runtime_error(context + " reference extent differs");
  }
  NumericalEvidenceV1 result;
  double dot = 0, aa = 0, bb = 0, error = 0;
  for (std::size_t index = 0; index < Count; ++index) {
    const auto expected_bits = little_endian(expected, index * sizeof(Scalar),
                                             sizeof(Scalar));
    std::uint32_t actual_bits;
    double a, b;
    if constexpr (std::is_same_v<Scalar, std::uint16_t>) {
      actual_bits = actual[index];
      a = std::bit_cast<float>(actual_bits << 16U);
      b = std::bit_cast<float>(expected_bits << 16U);
    } else {
      static_assert(std::is_same_v<Scalar, float>);
      actual_bits = std::bit_cast<std::uint32_t>(actual[index]);
      a = actual[index];
      b = std::bit_cast<float>(expected_bits);
    }
    if (!std::isfinite(a) || !std::isfinite(b)) {
      throw std::runtime_error(context + " contains non-finite values");
    }
    if (actual_bits == expected_bits) ++result.exact_elements;
    dot += a * b;
    aa += a * a;
    bb += b * b;
    error += (a - b) * (a - b);
    result.max_abs = std::max(result.max_abs, std::abs(a - b));
  }
  result.cosine = aa == 0 && bb == 0 ? 1 : aa == 0 || bb == 0 ? 0
                                                           : dot / std::sqrt(aa * bb);
  result.normalized_rmse = bb == 0
      ? (error == 0 ? 0 : std::numeric_limits<double>::infinity())
      : std::sqrt(error / bb);
  if (result.cosine < 0.9999 || result.normalized_rmse > 0.01) {
    throw std::runtime_error(context + " failed cosine>=0.9999 / normalized_rmse<=0.01");
  }
  return result;
}

[[nodiscard]] candidate::BufferView view_of(
    void* pointer, const RuntimeTensorDescriptorV1& descriptor) {
  candidate::BufferView result;
  result.device = pointer;
  result.bytes = descriptor.bytes;
  result.dtype = descriptor.dtype;
  result.rank = descriptor.rank;
  std::copy_n(descriptor.shape, 4, result.shape);
  std::copy_n(descriptor.element_strides, 4, result.element_strides);
  return result;
}

// Internal acceptance adapter, not another cache or execution engine. Runtime
// owns Plan order/completion; the local Store owns generation checks/Leases.
class ObservedStore final : public candidate::ExpertStorePort {
 public:
  ObservedStore(std::shared_ptr<candidate::ExpertStorePort> store,
                FixtureTransferPort& transfer, DemandDiagnosticV1* diagnostic)
      : store_(std::move(store)), transfer_(transfer), diagnostic_(diagnostic) {}

  void observe(StepEvidenceV1& evidence, const std::size_t step) noexcept {
    evidence_ = &evidence;
    if (diagnostic_ != nullptr) {
      *diagnostic_ = {};
      diagnostic_->step = step;
    }
    launches_ = 0;
    captured_output_ = false;
    capture_failed_ = false;
    output_ = {};
  }

  void require_complete() const {
    if (launches_ != 1 || evidence_->demand_count != 8 ||
        !captured_output_ || capture_failed_) {
      throw std::runtime_error("Bridge acceptance observation is incomplete");
    }
  }

  candidate::ExpertStoreContract contract() const noexcept override {
    return store_->contract();
  }
  void validate_routed_node(const ResidentNodeDescriptorV1& node,
                            const RoutedDomainDescriptorV1& domain) const override {
    store_->validate_routed_node(node, domain);
  }
  void dispatch_routed(const std::size_t slot,
                       const candidate::RoutedDispatch& request,
                       const std::atomic_bool& cancelled) override {
    const auto demand = request.demand;
    const auto& launch = request.launch;
    if (evidence_ == nullptr || demand.size() != 8 ||
        evidence_->demand_count != 0) {
      throw std::runtime_error("Bridge acceptance demand cardinality differs");
    }
    std::copy(demand.begin(), demand.end(), evidence_->demand.begin());
    evidence_->demand_count = demand.size();
    if (diagnostic_ != nullptr) {
      diagnostic_->demand = evidence_->demand;
      diagnostic_->demand_count = demand.size();
      diagnostic_->reached_acquire = true;
    }
    // Capture first: a genuine Router divergence may demand an Expert absent
    // from a bounded package. Preserve that diagnosis even when acquire throws.
    if (evidence_ == nullptr || launches_ != 0 || launch.descriptor == nullptr ||
        request.domain == nullptr || request.domain->layer_id != 3 ||
        request.route_ids.size() != 8 || launch.tokens != 1 ||
        launch.inputs == nullptr || launch.outputs == nullptr ||
        launch.descriptor->inputs == nullptr ||
        launch.descriptor->outputs == nullptr ||
        launch.descriptor->input_count != 3 ||
        launch.descriptor->output_count != 1 ||
        launch.descriptor->inputs[1].bytes != sizeof(evidence_->route_ids) ||
        launch.descriptor->inputs[2].bytes != sizeof(evidence_->route_weights) ||
        launch.descriptor->outputs[0].bytes != sizeof(evidence_->routed_output)) {
      throw std::runtime_error("Bridge acceptance routed launch differs");
    }
    // Router completion precedes acquire/launch in ModelRuntime. Downloads are
    // therefore safe here even when native streams are non-blocking.
    transfer_.download(
        view_of(const_cast<void*>(launch.inputs[1]), launch.descriptor->inputs[1]),
        std::as_writable_bytes(std::span(evidence_->route_ids)));
    transfer_.download(
        view_of(const_cast<void*>(launch.inputs[2]), launch.descriptor->inputs[2]),
        std::as_writable_bytes(std::span(evidence_->route_weights)));
    for (std::size_t index = 0; index < 8; ++index) {
      if (evidence_->route_ids[index] != request.route_ids[index] ||
          evidence_->demand[index] != ExpertKey{3, evidence_->route_ids[index]} ||
          !std::isfinite(evidence_->route_weights[index]) ||
          evidence_->route_weights[index] < 0.0F) {
        throw std::runtime_error("Bridge observed route payload/binding differs");
      }
    }
    output_ = view_of(launch.outputs[0], launch.descriptor->outputs[0]);
    store_->dispatch_routed(slot, request, cancelled);
    ++launches_;
  }
  void release(const std::size_t slot) noexcept override {
    // ModelRuntime calls release after completion, or after quiescing a failed
    // stream. A failed step never returns an accepted result. Capture failure
    // must not prevent the underlying store from releasing every lease.
    if (launches_ == 1 && !captured_output_ && !capture_failed_) {
      try {
        transfer_.download(
            output_, std::as_writable_bytes(std::span(evidence_->routed_output)));
        captured_output_ = true;
      } catch (...) {
        capture_failed_ = true;
      }
    }
    store_->release(slot);
  }
  void shutdown() noexcept override { store_->shutdown(); }

 private:
  std::shared_ptr<candidate::ExpertStorePort> store_;
  FixtureTransferPort& transfer_;
  DemandDiagnosticV1* diagnostic_;
  StepEvidenceV1* evidence_{nullptr};
  candidate::BufferView output_{};
  std::size_t launches_{0};
  bool captured_output_{false};
  bool capture_failed_{false};
};

}  // namespace

std::array<StepNumericalEvidenceV1, 3> verify_reference(
    const ExecutionEvidenceV1& evidence, const ReferenceOutputsV1& reference) {
  if (evidence.completed_steps != evidence.steps.size()) {
    throw std::runtime_error("Bridge reference gate requires three completed observations");
  }
  if (reference.route_ids.size() != 8 * sizeof(std::uint32_t)) {
    throw std::runtime_error("Bridge route_ids reference extent differs");
  }
  std::array<std::uint32_t, 8> expected_ids;
  for (std::size_t index = 0; index < expected_ids.size(); ++index) {
    expected_ids[index] = little_endian(reference.route_ids, index * 4, 4);
    if (expected_ids[index] >= 256 ||
        std::find(expected_ids.begin(), expected_ids.begin() + index,
                  expected_ids[index]) != expected_ids.begin() + index) {
      throw std::runtime_error("Bridge route_ids reference is out of range or duplicate");
    }
  }
  std::array<StepNumericalEvidenceV1, 3> result;
  for (std::size_t index = 0; index < evidence.steps.size(); ++index) {
    const auto& step = evidence.steps[index];
    const auto context = "Bridge step " + std::to_string(index) + " ";
    if (step.route_ids != expected_ids) {
      throw std::runtime_error(context + "route_ids differ from ordered official reference");
    }
    result[index] = {
        compare_floating(step.route_weights, reference.route_weights,
                         context + "route_weights"),
        compare_floating(step.routed_output, reference.routed_output,
                         context + "routed_output"),
        compare_floating(step.shared_output, reference.shared_output,
                         context + "shared_output"),
        compare_floating(step.combined_output, reference.combined_output,
                         context + "combined_output")};
    if (result[index].route_weights.max_abs > 2e-6 ||
        std::none_of(step.route_weights.begin(), step.route_weights.end(),
                     [](const float value) { return value != 0; })) {
      // compare_floating already rejects exactly one zero norm. The all-zero
      // pair must also fail here to preserve the standalone Router gate.
      throw std::runtime_error(
          context + "route_weights failed nonzero norm / max_abs<=2e-6");
    }
  }
  return result;
}

void SharedOutputCaptureV1::capture(const candidate::BufferView source,
                                    FixtureTransferPort& transfer) {
  if (captures != 0 || source.device == nullptr ||
      source.bytes != sizeof(output) || source.dtype != ScalarType::bf16 ||
      source.rank != 2 || source.shape[0] != 1 || source.shape[1] != 6144 ||
      source.element_strides[0] != 6144 || source.element_strides[1] != 1) {
    throw std::runtime_error("Bridge shared capture is duplicate or malformed");
  }
  transfer.download(source, std::as_writable_bytes(std::span(output)));
  ++captures;
}

ExecutionEvidenceV1 run(RunInputV1 input, KernelRegistry& kernels,
                         FixtureTransferPort& transfer,
                         const PoolSnapshotV1& pool_snapshot,
                         DemandDiagnosticV1* diagnostic,
                         ExecutionEvidenceV1* completed_evidence) {
  ExecutionEvidenceV1 local;
  auto& result = completed_evidence == nullptr ? local : *completed_evidence;
  result = {};
  if (diagnostic != nullptr) *diagnostic = {};
  if (input.expert_store == nullptr || input.shared_output == nullptr || !pool_snapshot ||
      input.model.plan.max_sessions != 1 || input.model.plan.max_positions < 2) {
    throw std::invalid_argument("Bridge acceptance requires one bounded session");
  }
  // Evidence outlives observer and Runtime, including exception cleanup.
  auto observer = std::make_shared<ObservedStore>(
      std::move(input.expert_store), transfer, diagnostic);
  const auto block_bytes = observer->contract().block_bytes;
  if (block_bytes == 0 || block_bytes > std::numeric_limits<std::uint64_t>::max() / 8) {
    throw std::invalid_argument("Bridge acceptance Block byte count overflows");
  }
  auto runtime = candidate::ModelRuntime::activate(
      std::move(input.model), kernels, std::move(input.platform), {observer});
  auto session = runtime->open_session();
  result.pool_before = pool_snapshot();
  const auto& before = result.pool_before;
  if (before.ready_pages != 0 || before.pinned_pages != 0 ||
      before.loading_pages != 0 || before.activation_prewarm_reads != 0 ||
      before.acquisitions != 0 || before.faults != 0 ||
      before.coalesced_faults != 0 || before.filesystem_reads != 0 ||
      before.filesystem_bytes != 0 || before.arena_slots < 8 ||
      before.expert_pages < 8 || before.packages == 0 ||
      before.open_files == 0 || before.demand_slots == 0 ||
      before.arena_slot_bytes != block_bytes ||
      (before.io_mode != "direct-pread" && before.io_mode != "io-uring-direct")) {
    throw std::runtime_error("Bridge cold gate requires a fresh direct-I/O pool");
  }
  result.reserved_session_bytes = session.snapshot().reserved_bytes;
  // ModelSession::reset clears session_state only, preserving caller input.
  // The host regression asserts its address and bytes across every reset, so
  // one authenticated upload intentionally serves all three executions.
  inject_ffn_input(session, input.input, transfer);
  for (std::size_t index = 0; index < result.steps.size(); ++index) {
    if (index == 2) {
      for (std::size_t reset = 0; reset < 1000; ++reset) {
        session.reset();
        ++result.reset_count;
        const auto snapshot = session.snapshot();
        if (snapshot.position != 0 || snapshot.poisoned || snapshot.cancelled ||
            snapshot.reserved_bytes != result.reserved_session_bytes) {
          throw std::runtime_error("Bridge reset changed bounded session state");
        }
      }
    }
    auto& step = result.steps[index];
    input.shared_output->captures = 0;
    observer->observe(step, index);
    session.run(1);
    observer->require_complete();
    if (input.shared_output->captures != 1) {
      throw std::runtime_error("Bridge direct shared observation is incomplete");
    }
    step.shared_output = input.shared_output->output;
    read_ffn_output(session,
                    std::as_writable_bytes(std::span(step.combined_output)), transfer);
    step.pool_after = pool_snapshot();
    // Preserve completed actual tensors even when a subsequent gate rejects
    // them. Never publish a partially captured step as numerical evidence.
    ++result.completed_steps;
    if (step.pool_after.pinned_pages != 0 || step.pool_after.loading_pages != 0) {
      throw std::runtime_error("Bridge completed step retained Expert leases");
    }
    const auto& prior = index == 0 ? result.pool_before : result.steps[index - 1].pool_after;
    const auto& after = step.pool_after;
    const std::uint64_t expected_faults = index == 0 ? 8 : 0;
    const auto delta_is = [](std::uint64_t current, std::uint64_t previous,
                              std::uint64_t expected) {
      return current >= previous && current - previous == expected;
    };
    if (!delta_is(after.acquisitions, prior.acquisitions, 1) ||
        !delta_is(after.faults, prior.faults, expected_faults) ||
        !delta_is(after.filesystem_reads, prior.filesystem_reads, expected_faults) ||
        !delta_is(after.filesystem_bytes, prior.filesystem_bytes,
                  expected_faults * block_bytes) ||
        after.ready_pages != 8 || after.coalesced_faults != 0 ||
        after.activation_prewarm_reads != 0 || after.io_mode != before.io_mode ||
        after.packages != before.packages || after.expert_pages != before.expert_pages ||
        after.open_files != before.open_files || after.arena_slots != before.arena_slots ||
        after.arena_slot_bytes != before.arena_slot_bytes ||
        after.demand_slots != before.demand_slots || after.queue_depth != before.queue_depth ||
        after.fixed_files != before.fixed_files || after.fixed_buffers != before.fixed_buffers) {
      throw std::runtime_error("Bridge cold/warm pool delta or resource gate failed");
    }
    if (index != 0) {
      const auto& cold = result.steps[0];
      if (step.route_ids != cold.route_ids ||
          std::memcmp(step.route_weights.data(), cold.route_weights.data(),
                      sizeof(step.route_weights)) != 0 ||
          step.routed_output != cold.routed_output ||
          step.shared_output != cold.shared_output ||
          step.combined_output != cold.combined_output) {
        throw std::runtime_error("Bridge cold/warm/reset numerical repeatability differs");
      }
    }
  }
  return result;
}

}  // namespace mirage::experiments::glm_moe_dsa::bridge_runtime::acceptance
