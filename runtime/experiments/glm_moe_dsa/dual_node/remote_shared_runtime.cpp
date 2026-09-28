#include "remote_shared_runtime.hpp"

#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"

#include <cuda.h>

#include <charconv>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace native = backends::glm_moe_dsa_resident;
namespace {

constexpr std::size_t kHiddenBytes = native::hidden_size * 2;
constexpr const char* kKernelIds[]{native::shared_expert_kernel_id};

bool succeeded(const KernelStatusV1 status) noexcept {
  return status == KernelStatusV1::success;
}

bool current_context(const CUcontext expected) noexcept {
  CUcontext current{};
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == expected;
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

RemoteSharedTicket ticket(const std::uint32_t layer,
                          const ResidentLaunchV1& request) noexcept {
  return {request.session_id, request.position, layer,
          request.inputs == nullptr ? nullptr : request.inputs[0],
          request.stream};
}

bool valid_ticket(const RemoteSharedTicket& value) noexcept {
  return value.session_id != 0 && value.layer >= 3 && value.layer <= 77 &&
         value.hidden != nullptr && value.stream != nullptr;
}

}  // namespace

namespace detail {

bool RemoteSharedProtocol::stage(const RemoteSharedTicket value,
                                 const bool remote) noexcept {
  if (phase_ != Phase::ready || !valid_ticket(value)) {
    poison();
    return false;
  }
  ticket_ = value;
  phase_ = remote ? Phase::remote : Phase::fallback;
  return true;
}

RemoteSharedAction RemoteSharedProtocol::consume(
    const RemoteSharedTicket value) noexcept {
  if ((phase_ != Phase::remote && phase_ != Phase::fallback) ||
      value != ticket_) {
    poison();
    return RemoteSharedAction::reject;
  }
  const auto action = phase_ == Phase::remote ? RemoteSharedAction::remote
                                              : RemoteSharedAction::fallback;
  phase_ = Phase::joining;
  return action;
}

bool RemoteSharedProtocol::complete() noexcept {
  if (phase_ != Phase::joining) {
    poison();
    return false;
  }
  ticket_ = {};
  phase_ = Phase::ready;
  return true;
}

void RemoteSharedProtocol::poison() noexcept {
  if (phase_ != Phase::finished) phase_ = Phase::poisoned;
}

void RemoteSharedProtocol::finish() noexcept {
  ticket_ = {};
  phase_ = Phase::finished;
}

bool RemoteSharedProtocol::usable() const noexcept {
  return phase_ != Phase::poisoned && phase_ != Phase::finished;
}

bool RemoteSharedProtocol::poisoned() const noexcept {
  return phase_ == Phase::poisoned;
}

}  // namespace detail

struct RemoteSharedCoordinator::Impl final {
  std::mutex mutex;
  detail::RemoteSharedProtocol protocol;
  std::shared_ptr<const void> context_owner;
  CUcontext context{};
  CUstream last_stream{};
  CUdeviceptr shared_output{};
  std::unique_ptr<native::DriverSharedExpertM1Bundle> driver;

  ~Impl() { finish(); }

  void finish() noexcept {
    std::lock_guard lock(mutex);
    if (!protocol.usable() && !protocol.poisoned()) return;
    protocol.finish();
    bool pushed = false;
    if (!current_context(context)) {
      if (cuCtxPushCurrent(context) != CUDA_SUCCESS) std::terminate();
      pushed = true;
    }
    bool ok = true;
    if (last_stream != nullptr &&
        cuStreamSynchronize(last_stream) != CUDA_SUCCESS)
      ok = false;
    driver.reset();
    if (shared_output != 0 && cuMemFree(shared_output) != CUDA_SUCCESS)
      ok = false;
    shared_output = 0;
    if (pushed) {
      CUcontext popped{};
      if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != context)
        ok = false;
    }
    context_owner.reset();
    if (!ok) std::terminate();
  }
};

RemoteSharedCoordinator::RemoteSharedCoordinator(std::unique_ptr<Impl> value)
    : impl_(std::move(value)) {}

std::shared_ptr<RemoteSharedCoordinator> RemoteSharedCoordinator::activate(
    const native::SharedExpertBundlePaths& paths, void* expected_context,
    std::shared_ptr<const void> context_owner) {
  if (expected_context == nullptr || context_owner.use_count() == 0 ||
      !current_context(static_cast<CUcontext>(expected_context)))
    throw std::runtime_error("remote-shared activation context differs");
  auto state = std::make_unique<Impl>();
  state->context = static_cast<CUcontext>(expected_context);
  state->context_owner = std::move(context_owner);
  state->driver = native::DriverSharedExpertM1Bundle::activate(paths);
  if (cuMemAlloc(&state->shared_output, kHiddenBytes) != CUDA_SUCCESS)
    throw std::runtime_error("remote-shared output allocation failed");
  return std::shared_ptr<RemoteSharedCoordinator>(
      new RemoteSharedCoordinator(std::move(state)));
}

RemoteSharedCoordinator::~RemoteSharedCoordinator() { finish(); }

KernelStatusV1 RemoteSharedCoordinator::stage(
    const std::uint32_t layer, const ResidentLaunchV1& routed,
    const std::span<const std::byte> shared) noexcept {
  if (impl_ == nullptr) return KernelStatusV1::launch_failure;
  std::lock_guard lock(impl_->mutex);
  const bool remote = !shared.empty();
  const auto current = ticket(layer, routed);
  if ((!remote && shared.data() != nullptr) ||
      (remote && (shared.size() != kHiddenBytes || shared.data() == nullptr)) ||
      !valid_ticket(current)) {
    impl_->protocol.poison();
    return KernelStatusV1::invalid_launch;
  }
  if (!current_context(impl_->context)) {
    impl_->protocol.poison();
    return KernelStatusV1::launch_failure;
  }
  if (!impl_->protocol.stage(current, remote))
    return KernelStatusV1::launch_failure;
  impl_->last_stream = static_cast<CUstream>(routed.stream);
  if (remote &&
      cuMemcpyHtoDAsync(impl_->shared_output, shared.data(), shared.size(),
                        impl_->last_stream) != CUDA_SUCCESS) {
    impl_->protocol.poison();
    return KernelStatusV1::launch_failure;
  }
  return KernelStatusV1::success;
}

void RemoteSharedCoordinator::finish() noexcept {
  if (impl_ != nullptr) impl_->finish();
}

struct RemoteSharedCoordinator::PluginAccess final {
  static bool usable(RemoteSharedCoordinator& value) noexcept {
    if (value.impl_ == nullptr) return false;
    std::lock_guard lock(value.impl_->mutex);
    return value.impl_->protocol.usable() &&
           current_context(value.impl_->context);
  }

  static KernelStatusV1 launch(
      RemoteSharedCoordinator& value, const ResidentLaunchV1& request,
      const native::SharedExpertOutputObserver observer,
      const void* observer_state) noexcept {
    if (value.impl_ == nullptr) return KernelStatusV1::launch_failure;
    auto& state = *value.impl_;
    std::lock_guard lock(state.mutex);
    const auto layer = request.descriptor == nullptr
                           ? std::nullopt
                           : operation_layer(request.descriptor->operation_id);
    if (!layer || !native::validate_shared_expert_launch(request, nullptr)) {
      state.protocol.poison();
      return KernelStatusV1::invalid_launch;
    }
    if (!current_context(state.context)) {
      state.protocol.poison();
      return KernelStatusV1::launch_failure;
    }
    const auto action = state.protocol.consume(ticket(*layer, request));
    if (action == detail::RemoteSharedAction::reject)
      return KernelStatusV1::launch_failure;
    state.last_stream = static_cast<CUstream>(request.stream);
    KernelStatusV1 status{};
    if (action == detail::RemoteSharedAction::fallback) {
      status = state.driver->launch(request, observer, observer_state);
    } else {
      auto* output = request.outputs[0];
      if (cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(output),
                            state.shared_output, kHiddenBytes,
                            state.last_stream) != CUDA_SUCCESS ||
          (observer != nullptr &&
           !observer(observer_state, output, kHiddenBytes, request.stream))) {
        state.protocol.poison();
        return KernelStatusV1::launch_failure;
      }
      status = state.driver->add_routed(
          {reinterpret_cast<std::uintptr_t>(output),
           reinterpret_cast<std::uintptr_t>(request.inputs[1]),
           reinterpret_cast<std::uintptr_t>(output), kHiddenBytes,
           request.stream});
    }
    if (!succeeded(status) || !state.protocol.complete()) {
      state.protocol.poison();
      return succeeded(status) ? KernelStatusV1::launch_failure : status;
    }
    return KernelStatusV1::success;
  }

  static void poison(RemoteSharedCoordinator& value) noexcept {
    if (value.impl_ == nullptr) return;
    std::lock_guard lock(value.impl_->mutex);
    value.impl_->protocol.poison();
  }
};

namespace {

struct RemoteSharedInstance final {
  std::shared_ptr<RemoteSharedCoordinator> coordinator;
  std::shared_ptr<const void> observer_owner;
  native::SharedExpertOutputObserver observer{};
};

bool validate(const ResidentNodeDescriptorV1* node,
              const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr) {
    if (reason != nullptr) *reason = "missing remote-shared descriptor";
    return false;
  }
  return native::validate_shared_expert_node(*node, reason);
}

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             const std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const RemoteSharedActivationInput*>(opaque);
  const bool observing = input != nullptr && input->observe_shared != nullptr;
  if (input == nullptr || input->coordinator == nullptr || nodes == nullptr ||
      count == 0 || observing != (input->observer_owner != nullptr) ||
      observing != (input->observer_owner.use_count() != 0)) {
    if (reason != nullptr)
      *reason = "remote-shared activation input differs";
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index)
    if (!validate(nodes[index], reason)) return nullptr;
  if (!RemoteSharedCoordinator::PluginAccess::usable(*input->coordinator)) {
    if (reason != nullptr)
      *reason = "remote-shared coordinator is unavailable";
    return nullptr;
  }
  try {
    return new RemoteSharedInstance{input->coordinator,
                                    input->observer_owner,
                                    input->observe_shared};
  } catch (...) {
    if (reason != nullptr) *reason = "remote-shared activation failed";
    return nullptr;
  }
}

void destroy(void* opaque) noexcept {
  delete static_cast<RemoteSharedInstance*>(opaque);
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  auto* instance = static_cast<RemoteSharedInstance*>(opaque);
  if (instance == nullptr || request == nullptr)
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  if (request->descriptor == nullptr ||
      !validate(request->descriptor, nullptr)) {
    RemoteSharedCoordinator::PluginAccess::poison(*instance->coordinator);
    instance->coordinator->finish();
    return static_cast<std::int32_t>(
        KernelStatusV1::incompatible_descriptor);
  }
  const auto status = RemoteSharedCoordinator::PluginAccess::launch(
      *instance->coordinator, *request, instance->observer,
      instance->observer_owner.get());
  if (!succeeded(status)) instance->coordinator->finish();
  return static_cast<std::int32_t>(status);
}

}  // namespace

const ResidentKernelPluginV1& remote_shared_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1,
      "mirage.experimental.glm_moe_dsa.remote_shared.v1", kKernelIds, 1,
      &validate, &create, &destroy, &launch};
  return plugin;
}

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
