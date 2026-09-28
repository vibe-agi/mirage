#include "shared_overlap_runtime.hpp"

#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"

#include <cuda.h>

#include <charconv>
#include <cstddef>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace native = backends::glm_moe_dsa_resident;
namespace {

constexpr std::size_t kHiddenBytes = native::hidden_size * 2;
constexpr std::size_t kGateUpBytes = 2 * native::expert_intermediate_size * 2;
constexpr std::size_t kW13Bytes =
    2 * native::expert_intermediate_size * native::hidden_size;
constexpr std::size_t kW13ScaleBytes =
    2 * native::expert_intermediate_size * 12 * sizeof(std::int32_t);
constexpr std::size_t kW2Bytes =
    native::hidden_size * native::expert_intermediate_size;
constexpr std::size_t kW2ScaleBytes =
    native::hidden_size * 4 * sizeof(std::int32_t);
constexpr const char* kKernelIds[]{native::shared_expert_kernel_id};

bool succeeded(const KernelStatusV1 status) noexcept {
  return status == KernelStatusV1::success;
}

std::uintptr_t at(const CUdeviceptr base,
                  const native::WorkspaceRegion region) noexcept {
  return static_cast<std::uintptr_t>(base) + region.offset;
}

bool hidden_input(const ResidentLaunchV1& request) noexcept {
  if (request.descriptor == nullptr || request.descriptor->inputs == nullptr ||
      request.descriptor->input_count == 0 || request.inputs == nullptr ||
      request.inputs[0] == nullptr || request.tokens != 1 ||
      request.session_id == 0 || request.stream == nullptr) {
    return false;
  }
  const auto& input = request.descriptor->inputs[0];
  return input.dtype == ScalarType::bf16 && input.rank == 2 &&
         input.shape[0] == 1 &&
         input.shape[1] == static_cast<std::int64_t>(native::hidden_size) &&
         input.element_strides[0] ==
             static_cast<std::int64_t>(native::hidden_size) &&
         input.element_strides[1] == 1 && input.bytes == kHiddenBytes &&
         reinterpret_cast<std::uintptr_t>(request.inputs[0]) % 16 == 0;
}

SharedOverlapTicket ticket(const std::uint32_t layer,
                           const ResidentLaunchV1& request) noexcept {
  return {request.session_id, request.position, layer, request.inputs[0],
          request.stream};
}

std::optional<std::uint32_t> operation_layer(
    const char* operation_id) noexcept {
  if (operation_id == nullptr) return std::nullopt;
  const std::string_view operation(operation_id);
  constexpr std::string_view prefix = "layer.";
  constexpr std::string_view suffix = ".shared_expert";
  if (!operation.starts_with(prefix) || !operation.ends_with(suffix) ||
      operation.size() <= prefix.size() + suffix.size())
    return std::nullopt;
  const auto digits = operation.substr(
      prefix.size(), operation.size() - prefix.size() - suffix.size());
  std::uint32_t layer{};
  const auto parsed =
      std::from_chars(digits.data(), digits.data() + digits.size(), layer);
  if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size())
    return std::nullopt;
  return layer;
}

KernelStatusV1 compute_shared(
    native::DriverSharedExpertM1Bundle& driver,
    const detail::SharedOverlapProtocol::Weights& weights,
    const SharedOverlapTicket& current, const CUdeviceptr workspace,
    const CUdeviceptr output, const CUstream stream) noexcept {
  constexpr auto layout = native::SharedExpertWorkspaceLayout::frozen();
  static_assert(layout.valid());
  auto status = driver.quantize_hidden(
      {reinterpret_cast<std::uintptr_t>(current.hidden), kHiddenBytes,
       at(workspace, layout.input_fp8), layout.input_fp8.bytes,
       at(workspace, layout.input_scale_i32), layout.input_scale_i32.bytes,
       stream});
  if (!succeeded(status)) return status;
  status = driver.project(
      {native::SharedProjection::w13, at(workspace, layout.input_fp8),
       layout.input_fp8.bytes, at(workspace, layout.input_scale_i32),
       layout.input_scale_i32.bytes,
       reinterpret_cast<std::uintptr_t>(weights[0]), kW13Bytes,
       reinterpret_cast<std::uintptr_t>(weights[1]), kW13ScaleBytes,
       at(workspace, layout.gate_up_bf16), kGateUpBytes, stream});
  if (!succeeded(status)) return status;
  status = driver.swiglu_quantize(
      {at(workspace, layout.gate_up_bf16), kGateUpBytes,
       at(workspace, layout.activation_fp8), layout.activation_fp8.bytes,
       at(workspace, layout.activation_scale_i32),
       layout.activation_scale_i32.bytes, stream});
  if (!succeeded(status)) return status;
  return driver.project(
      {native::SharedProjection::w2, at(workspace, layout.activation_fp8),
       layout.activation_fp8.bytes,
       at(workspace, layout.activation_scale_i32),
       layout.activation_scale_i32.bytes,
       reinterpret_cast<std::uintptr_t>(weights[2]), kW2Bytes,
       reinterpret_cast<std::uintptr_t>(weights[3]), kW2ScaleBytes,
       static_cast<std::uintptr_t>(output), kHiddenBytes, stream});
}

void cuda_require(const CUresult result, const char* message) {
  if (result != CUDA_SUCCESS) throw std::runtime_error(message);
}

bool current_context(const CUcontext expected) noexcept {
  CUcontext current{};
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == expected;
}

}  // namespace

namespace detail {

SharedOverlapProtocol::SharedOverlapProtocol(const std::size_t layer_count)
    : weights_(layer_count) {
  if (layer_count == 0)
    throw std::invalid_argument("shared-overlap layer count is zero");
}

bool SharedOverlapProtocol::valid(const SharedOverlapTicket& value) const noexcept {
  return value.session_id != 0 && value.layer < weights_.size() &&
         value.hidden != nullptr &&
         value.stream != nullptr;
}

bool SharedOverlapProtocol::same_stream(
    const SharedOverlapTicket& value) const noexcept {
  return stream_ == nullptr || stream_ == value.stream;
}

SharedBeginAction SharedOverlapProtocol::reject_begin() noexcept {
  poison();
  return SharedBeginAction::reject;
}

SharedLaunchAction SharedOverlapProtocol::reject_launch() noexcept {
  poison();
  return SharedLaunchAction::reject;
}

SharedBeginAction SharedOverlapProtocol::begin(
    const SharedOverlapTicket value) noexcept {
  if (!valid(value)) return reject_begin();
  if (phase_ != Phase::idle || !same_stream(value)) return reject_begin();
  if (stream_ == nullptr) stream_ = value.stream;
  ticket_ = value;
  if (!weights_[value.layer]) {
    phase_ = Phase::cold_pending;
    return SharedBeginAction::cold_noop;
  }
  phase_ = Phase::beginning;
  return SharedBeginAction::compute;
}

bool SharedOverlapProtocol::complete_begin() noexcept {
  if (phase_ != Phase::beginning) {
    poison();
    return false;
  }
  phase_ = Phase::pending;
  return true;
}

SharedLaunchAction SharedOverlapProtocol::launch(
    const SharedOverlapTicket value, const Weights& weights) noexcept {
  if (!valid(value) || value != ticket_ || value.stream != stream_)
    return reject_launch();
  if (phase_ == Phase::cold_pending) {
    if (weights_[value.layer]) return reject_launch();
    phase_ = Phase::baseline;
    return SharedLaunchAction::baseline;
  }
  if (phase_ != Phase::pending || !weights_[value.layer] ||
      weights != *weights_[value.layer]) {
    return reject_launch();
  }
  phase_ = Phase::joining;
  return SharedLaunchAction::join;
}

bool SharedOverlapProtocol::complete_baseline(const Weights& weights) noexcept {
  if (phase_ != Phase::baseline) {
    poison();
    return false;
  }
  for (const auto* weight : weights) {
    if (weight == nullptr) {
      poison();
      return false;
    }
  }
  if (weights_[ticket_.layer]) {
    poison();
    return false;
  }
  weights_[ticket_.layer] = weights;
  ticket_ = {};
  phase_ = Phase::idle;
  return true;
}

bool SharedOverlapProtocol::complete_join() noexcept {
  if (phase_ != Phase::joining) {
    poison();
    return false;
  }
  ticket_ = {};
  phase_ = Phase::idle;
  return true;
}

void SharedOverlapProtocol::poison() noexcept {
  if (phase_ != Phase::finished) phase_ = Phase::poisoned;
}

void SharedOverlapProtocol::finish() noexcept {
  ticket_ = {};
  for (auto& weights : weights_) weights.reset();
  stream_ = nullptr;
  phase_ = Phase::finished;
}

const SharedOverlapProtocol::Weights& SharedOverlapProtocol::weights(
    const std::uint32_t layer) const noexcept {
  return *weights_[layer];
}

bool SharedOverlapProtocol::ready() const noexcept {
  return phase_ == Phase::idle;
}

bool SharedOverlapProtocol::poisoned() const noexcept {
  return phase_ == Phase::poisoned;
}

bool SharedOverlapProtocol::finished() const noexcept {
  return phase_ == Phase::finished;
}

}  // namespace detail

struct SharedOverlapCoordinator::Impl final {
  std::mutex mutex;
  detail::SharedOverlapProtocol protocol;
  std::shared_ptr<const void> context_owner;
  CUcontext context{};
  std::unique_ptr<native::DriverSharedExpertM1Bundle> driver;
  CUstream primary{};
  CUstream auxiliary{};
  CUevent ready{};
  CUevent done{};
  CUdeviceptr workspace{};
  CUdeviceptr shared_output{};

  explicit Impl(const std::size_t layer_count) : protocol(layer_count) {}

  ~Impl() { finish(); }

  void poison() noexcept { protocol.poison(); }

  void finish() noexcept {
    std::lock_guard lock(mutex);
    if (protocol.finished()) return;
    protocol.finish();

    bool pushed = false;
    if (!current_context(context)) {
      if (cuCtxPushCurrent(context) != CUDA_SUCCESS) std::terminate();
      pushed = true;
    }
    bool ok = true;
    if (primary != nullptr && cuStreamSynchronize(primary) != CUDA_SUCCESS)
      ok = false;
    if (auxiliary != nullptr && cuStreamSynchronize(auxiliary) != CUDA_SUCCESS)
      ok = false;
    driver.reset();
    if (shared_output != 0 && cuMemFree(shared_output) != CUDA_SUCCESS)
      ok = false;
    shared_output = 0;
    if (workspace != 0 && cuMemFree(workspace) != CUDA_SUCCESS) ok = false;
    workspace = 0;
    if (done != nullptr && cuEventDestroy(done) != CUDA_SUCCESS) ok = false;
    done = nullptr;
    if (ready != nullptr && cuEventDestroy(ready) != CUDA_SUCCESS) ok = false;
    ready = nullptr;
    if (auxiliary != nullptr && cuStreamDestroy(auxiliary) != CUDA_SUCCESS)
      ok = false;
    auxiliary = nullptr;
    if (pushed) {
      CUcontext popped{};
      if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != context)
        ok = false;
    }
    context_owner.reset();
    if (!ok) std::terminate();
  }
};

SharedOverlapCoordinator::SharedOverlapCoordinator(std::unique_ptr<Impl> value)
    : impl_(std::move(value)) {}

std::shared_ptr<SharedOverlapCoordinator> SharedOverlapCoordinator::activate(
    const native::SharedExpertBundlePaths& paths, void* expected_context,
    std::shared_ptr<const void> context_owner,
    const std::size_t layer_count) {
  if (expected_context == nullptr || context_owner.use_count() == 0 ||
      !current_context(static_cast<CUcontext>(expected_context))) {
    throw std::runtime_error("shared-overlap activation context differs");
  }
  auto state = std::make_unique<Impl>(layer_count);
  state->context = static_cast<CUcontext>(expected_context);
  state->context_owner = std::move(context_owner);
  state->driver = native::DriverSharedExpertM1Bundle::activate(paths);
  cuda_require(cuStreamCreate(&state->auxiliary, CU_STREAM_NON_BLOCKING),
               "shared-overlap auxiliary stream allocation failed");
  cuda_require(cuEventCreate(&state->ready, CU_EVENT_DISABLE_TIMING),
               "shared-overlap ready event allocation failed");
  cuda_require(cuEventCreate(&state->done, CU_EVENT_DISABLE_TIMING),
               "shared-overlap done event allocation failed");
  constexpr auto layout = native::SharedExpertWorkspaceLayout::frozen();
  cuda_require(cuMemAlloc(&state->workspace, layout.bytes),
               "shared-overlap workspace allocation failed");
  cuda_require(cuMemAlloc(&state->shared_output, kHiddenBytes),
               "shared-overlap output allocation failed");
  return std::shared_ptr<SharedOverlapCoordinator>(
      new SharedOverlapCoordinator(std::move(state)));
}

SharedOverlapCoordinator::~SharedOverlapCoordinator() { finish(); }

KernelStatusV1 SharedOverlapCoordinator::begin(
    const std::uint32_t layer, const ResidentLaunchV1& request) noexcept {
  if (impl_ == nullptr) return KernelStatusV1::launch_failure;
  std::lock_guard lock(impl_->mutex);
  if (!hidden_input(request)) {
    impl_->poison();
    return KernelStatusV1::invalid_launch;
  }
  if (!current_context(impl_->context)) {
    impl_->poison();
    return KernelStatusV1::launch_failure;
  }
  const auto current = ticket(layer, request);
  switch (impl_->protocol.begin(current)) {
    case detail::SharedBeginAction::cold_noop:
      impl_->primary = static_cast<CUstream>(current.stream);
      return KernelStatusV1::success;
    case detail::SharedBeginAction::reject:
      return KernelStatusV1::launch_failure;
    case detail::SharedBeginAction::compute:
      impl_->primary = static_cast<CUstream>(current.stream);
      break;
  }
  if (cuEventRecord(impl_->ready, static_cast<CUstream>(request.stream)) !=
          CUDA_SUCCESS ||
      cuStreamWaitEvent(impl_->auxiliary, impl_->ready, 0) != CUDA_SUCCESS) {
    impl_->poison();
    return KernelStatusV1::launch_failure;
  }
  const auto status = compute_shared(*impl_->driver,
                                     impl_->protocol.weights(current.layer),
                                     current, impl_->workspace,
                                     impl_->shared_output, impl_->auxiliary);
  if (!succeeded(status) ||
      cuEventRecord(impl_->done, impl_->auxiliary) != CUDA_SUCCESS ||
      !impl_->protocol.complete_begin()) {
    impl_->poison();
    return succeeded(status) ? KernelStatusV1::launch_failure : status;
  }
  return KernelStatusV1::success;
}

void SharedOverlapCoordinator::finish() noexcept {
  if (impl_ != nullptr) impl_->finish();
}

struct SharedOverlapCoordinator::PluginAccess final {
  static bool usable(SharedOverlapCoordinator& value) noexcept {
    if (value.impl_ == nullptr) return false;
    std::lock_guard lock(value.impl_->mutex);
    return !value.impl_->protocol.finished() &&
           current_context(value.impl_->context);
  }

  static KernelStatusV1 launch(
      SharedOverlapCoordinator& value, const ResidentLaunchV1& request,
      const native::SharedExpertOutputObserver observer,
      const void* observer_state) noexcept {
    if (value.impl_ == nullptr) return KernelStatusV1::launch_failure;
    auto& state = *value.impl_;
    std::lock_guard lock(state.mutex);
    if (!native::validate_shared_expert_launch(request, nullptr)) {
      state.poison();
      return KernelStatusV1::invalid_launch;
    }
    if (!current_context(state.context)) {
      state.poison();
      return KernelStatusV1::launch_failure;
    }
    detail::SharedOverlapProtocol::Weights weights{};
    for (std::size_t index = 0; index < weights.size(); ++index)
      weights[index] = request.resident_operands[index];
    const auto layer = operation_layer(request.descriptor->operation_id);
    if (!layer) {
      state.poison();
      return KernelStatusV1::invalid_launch;
    }
    const auto action = state.protocol.launch(ticket(*layer, request), weights);
    if (action == detail::SharedLaunchAction::reject)
      return KernelStatusV1::launch_failure;
    state.primary = static_cast<CUstream>(request.stream);
    if (action == detail::SharedLaunchAction::baseline) {
      const auto status = state.driver->launch(request, observer, observer_state);
      if (!succeeded(status) || !state.protocol.complete_baseline(weights)) {
        state.poison();
        return succeeded(status) ? KernelStatusV1::launch_failure : status;
      }
      return KernelStatusV1::success;
    }

    auto* output = request.outputs[0];
    const auto stream = static_cast<CUstream>(request.stream);
    if (cuStreamWaitEvent(stream, state.done, 0) != CUDA_SUCCESS ||
        cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(output),
                          state.shared_output, kHiddenBytes, stream) !=
            CUDA_SUCCESS ||
        (observer != nullptr &&
         !observer(observer_state, output, kHiddenBytes, request.stream))) {
      state.poison();
      return KernelStatusV1::launch_failure;
    }
    const auto status = state.driver->add_routed(
        {reinterpret_cast<std::uintptr_t>(output),
         reinterpret_cast<std::uintptr_t>(request.inputs[1]),
         reinterpret_cast<std::uintptr_t>(output), kHiddenBytes,
         request.stream});
    if (!succeeded(status) || !state.protocol.complete_join()) {
      state.poison();
      return succeeded(status) ? KernelStatusV1::launch_failure : status;
    }
    return KernelStatusV1::success;
  }

  static void poison(SharedOverlapCoordinator& value) noexcept {
    if (value.impl_ == nullptr) return;
    std::lock_guard lock(value.impl_->mutex);
    value.impl_->poison();
  }
};

namespace {

struct SharedOverlapInstance final {
  std::shared_ptr<SharedOverlapCoordinator> coordinator;
  std::shared_ptr<const void> observer_owner;
  native::SharedExpertOutputObserver observer{};
};

bool validate(const ResidentNodeDescriptorV1* node,
              const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr) {
    if (reason != nullptr) *reason = "missing shared-overlap descriptor";
    return false;
  }
  return native::validate_shared_expert_node(*node, reason);
}

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             const std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const SharedOverlapActivationInput*>(opaque);
  const bool observing = input != nullptr && input->observe_shared != nullptr;
  if (input == nullptr || input->coordinator == nullptr || nodes == nullptr ||
      count == 0 || observing != (input->observer_owner != nullptr) ||
      observing != (input->observer_owner.use_count() != 0)) {
    if (reason != nullptr)
      *reason = "shared-overlap activation input differs";
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
  }
  if (!SharedOverlapCoordinator::PluginAccess::usable(*input->coordinator)) {
    if (reason != nullptr) *reason = "shared-overlap coordinator is unavailable";
    return nullptr;
  }
  try {
    return new SharedOverlapInstance{input->coordinator,
                                     input->observer_owner,
                                     input->observe_shared};
  } catch (...) {
    if (reason != nullptr) *reason = "shared-overlap activation failed";
    return nullptr;
  }
}

void destroy(void* opaque) noexcept {
  delete static_cast<SharedOverlapInstance*>(opaque);
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  auto* instance = static_cast<SharedOverlapInstance*>(opaque);
  if (instance == nullptr || request == nullptr)
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  if (request->descriptor == nullptr ||
      !validate(request->descriptor, nullptr)) {
    SharedOverlapCoordinator::PluginAccess::poison(*instance->coordinator);
    instance->coordinator->finish();
    return static_cast<std::int32_t>(
        KernelStatusV1::incompatible_descriptor);
  }
  const auto status = SharedOverlapCoordinator::PluginAccess::launch(
      *instance->coordinator, *request, instance->observer,
      instance->observer_owner.get());
  if (!succeeded(status)) instance->coordinator->finish();
  return static_cast<std::int32_t>(status);
}

}  // namespace

const ResidentKernelPluginV1& shared_overlap_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1,
      "mirage.experimental.glm_moe_dsa.shared_overlap.v1", kKernelIds, 1,
      &validate, &create, &destroy, &launch};
  return plugin;
}

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
