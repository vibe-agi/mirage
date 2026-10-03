#include "owner_executor.hpp"

#include "mirage/backends/qwen3_moe_resident/routed_plugin.hpp"

#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace mirage::experiments::qwen3_moe::dual_node {
namespace {
namespace native = mirage::backends::qwen3_moe_resident;
using Clock = std::chrono::steady_clock;
constexpr std::size_t layer_count = 48, expert_count = 128;
constexpr std::size_t input_capacity = maximum_tokens * hidden_bytes;
constexpr std::size_t ids_capacity = maximum_routes * sizeof(std::uint32_t);
constexpr std::size_t weights_bytes = routes_per_token * sizeof(float);
constexpr std::size_t ids_offset = input_capacity;
constexpr std::size_t weights_offset = ids_offset + ids_capacity;
constexpr std::size_t outputs_offset = weights_offset + weights_bytes;
constexpr std::size_t staging_bytes = outputs_offset + maximum_routes * hidden_bytes;
constexpr const char* kernel_id = "qwen3_moe.fp8_routed_expert.v1";
constexpr const char* quantization = "qwen3_moe.fp8_e4m3.ue8m0.v1";
constexpr TensorViewDescriptor views[]{
    {"w13_weight", 0, 3145728, ScalarType::fp8_e4m3, 2, {1536, 2048}, {2048, 1}},
    {"w13_weight_scale_inv", 3145728, 24576, ScalarType::int32, 2, {1536, 4}, {1, 1536}},
    {"w2_weight", 3170304, 1572864, ScalarType::fp8_e4m3, 2, {2048, 768}, {768, 1}},
    {"w2_weight_scale_inv", 4743168, 16384, ScalarType::int32, 2, {2048, 2}, {1, 2048}},
};

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void check(CUresult status, const char* operation) {
  if (status != CUDA_SUCCESS) throw RuntimeError(RuntimeErrorCode::kernel_launch_failure, operation);
}
bool range(const void* pointer, std::size_t bytes) noexcept {
  return pointer && bytes && reinterpret_cast<std::uintptr_t>(pointer) <=
      std::numeric_limits<std::uintptr_t>::max() - bytes;
}
void check_cancelled(const std::atomic_bool& cancelled) {
  if (cancelled.load(std::memory_order_acquire))
    throw std::system_error(std::make_error_code(std::errc::operation_canceled), "Qwen Owner cancelled");
}
std::uint64_t elapsed(Clock::time_point begin, Clock::time_point end) noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}
bool idle(const RuntimeSnapshot& snapshot) noexcept {
  return snapshot.pinned_pages == 0 && snapshot.loading_pages == 0;
}
struct PrimaryContext final {
  CUdevice device{};
  CUcontext value{};
  PrimaryContext() {
    check(cuInit(0), "Qwen Owner cuInit failed");
    check(cuDeviceGet(&device, 0), "Qwen Owner device query failed");
    check(cuDevicePrimaryCtxRetain(&value, device), "Qwen Owner context retain failed");
  }
  ~PrimaryContext() {
    if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
struct CurrentContext final {
  CUcontext expected;
  explicit CurrentContext(CUcontext context) : expected(context) {
    check(cuCtxPushCurrent(context), "Qwen Owner context push failed");
  }
  ~CurrentContext() {
    CUcontext popped{};
    if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != expected) std::terminate();
  }
};
struct SerializedCall final {
  std::atomic_flag& busy;
  explicit SerializedCall(std::atomic_flag& value) : busy(value) {
    require(!busy.test_and_set(std::memory_order_acquire), "Concurrent Qwen Owner call rejected");
  }
  ~SerializedCall() { busy.clear(std::memory_order_release); }
};
// The same actual Lease -> stream drain -> release order as the existing Owner.
// Plain acquire cannot enqueue Expert CUDA before returning its complete Lease.
struct RequestLease final {
  PackageRuntime& runtime;
  CUstream stream;
  ExpertLeaseSet value;
  bool retired{};
  RequestLease(PackageRuntime& pool, CUstream request_stream) : runtime(pool), stream(request_stream) {}
  void retire() noexcept {
    if (retired) return;
    if (cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    try {
      value.release();
      if (!idle(runtime.snapshot())) std::terminate();
    } catch (...) { std::terminate(); }
    retired = true;
  }
  ~RequestLease() { retire(); }
};
struct Descriptor final {
  const std::string operation;
  const std::array<RuntimeTensorDescriptorV1, 3> inputs{{
      {"owner.hidden", input_capacity, ScalarType::bf16, 2, {1024, 2048}, {2048, 1}},
      {"owner.ids", ids_capacity, ScalarType::int32, 2, {1024, 8}, {8, 1}},
      {"owner.weights", ids_capacity, ScalarType::fp32, 2, {1024, 8}, {8, 1}},
  }};
  const RuntimeTensorDescriptorV1 output{
      "owner.output", input_capacity, ScalarType::bf16, 2, {1024, 2048}, {2048, 1}};
  const ResidentNodeDescriptorV1 node;
  const RoutedDomainDescriptorV1 domain;
  Descriptor(std::uint32_t layer, std::size_t workspace_bytes)
      : operation("qwen.owner.layer." + std::to_string(layer)),
        node{operation.c_str(), kernel_id, "sm_121", workspace_bytes, 256,
             inputs.data(), inputs.size(), &output, 1, nullptr, 0, nullptr, 0},
        domain{layer, 0, expert_count, routes_per_token} {}
};
} // namespace

struct OwnerExecutor::Impl final {
  std::shared_ptr<PrimaryContext> context;
  KernelRegistry registry;
  std::unique_ptr<PackageRuntime> runtime;
  void* primitives{};
  std::vector<std::unique_ptr<Descriptor>> descriptors;
  std::array<std::byte, 16> uuid{};
  std::uint32_t owner_index{}, owner_count{};
  std::size_t arena_slots{}, page_count{}, workspace_bytes{};
  CUdeviceptr hidden_device{}, ids_device{}, weights_device{}, workspace{};
  void* staging{};
  CUstream stream{};
  std::atomic_flag busy = ATOMIC_FLAG_INIT;
  std::atomic_bool stopped{false};
  // Constructor-owned scratch, including the largest token-major route set.
  std::array<ExpertKey, expert_count> keys{};
  std::array<RoutedExpertBindingV1, expert_count> unique_bindings{};
  std::array<RoutedExpertBindingV1, maximum_routes> bindings{};
  std::array<std::uint32_t, maximum_routes> ordinals{};

  void check_running() const {
    if (stopped.load(std::memory_order_acquire))
      throw RuntimeError(RuntimeErrorCode::shutting_down, "Qwen Owner has shut down");
  }
  // Initialize only after Impl exists, so every partial allocation uses this
  // same context-aware destructor. Adopting never reopens the Head's Pool.
  void initialize(const std::filesystem::path* activation,
                  std::unique_ptr<PackageRuntime> admitted_pool,
                  std::span<const std::uint32_t> layers, std::uint32_t owner, std::uint32_t owners) {
    require((activation != nullptr) != (admitted_pool != nullptr), "Qwen Owner requires one Pool source");
    require(owners && owner < owners && layers.size() == layer_count &&
            range(layers.data(), layers.size_bytes()), "Qwen Owner placement/layers differ");
    for (std::size_t i = 0; i < layers.size(); ++i)
      require(layers[i] < layer_count && std::find(layers.begin(), layers.begin() + i, layers[i]) == layers.begin() + i,
              "Qwen Owner has duplicate or unauthorized layer");
    owner_index = owner;
    owner_count = owners;
    CUcontext admitted_context{};
    if (admitted_pool) check(cuCtxGetCurrent(&admitted_context), "Qwen admitted context query failed");
    context = std::make_shared<PrimaryContext>();
    CurrentContext current(context->value);
    if (admitted_pool)
      require(admitted_context && admitted_context == context->value, "Qwen adopted Pool context differs");
    runtime = std::move(admitted_pool);
    CUuuid actual_uuid{};
    static_assert(sizeof(actual_uuid.bytes) == sizeof(uuid));
    check(cuDeviceGetUuid(&actual_uuid, context->device), "Qwen Owner UUID query failed");
    std::memcpy(uuid.data(), actual_uuid.bytes, uuid.size());
    const native::RoutedActivationInput input{context->value, context};
    if (activation) {
      registry.register_routed_expert_plugin(native::routed_plugin(),
          std::make_shared<const native::RoutedActivationInput>(input));
      runtime = PackageRuntime::activate(*activation, registry);
    }
    workspace_bytes = native::routed_batch_workspace_bytes();
    require(workspace_bytes && workspace_bytes % maximum_tokens == 0, "Qwen batch workspace contract differs");
    const auto contract = runtime->contract();
    require(contract.kernel_id == kernel_id && contract.target_sm == "sm_121" &&
            contract.quantization_id == quantization && contract.block_alignment == 4096 &&
            contract.block_bytes == expert_block_bytes && contract.workspace_max_tokens == maximum_tokens &&
            contract.workspace_bytes_per_token == workspace_bytes / maximum_tokens && contract.supports_routed_launch,
            "Qwen Owner requires the original C1024 routed Pool");
    const auto initial = runtime->snapshot();
    require(initial.expert_pages == layer_count * expert_count && idle(initial) && initial.arena_slots &&
            initial.activation_prewarm_reads == 0 && initial.acquisitions == 0 && initial.ready_pages == 0 &&
            initial.filesystem_reads == 0, "Qwen Owner requires the full unused, non-prewarmed catalog");
    arena_slots = initial.arena_slots;
    page_count = initial.expert_pages;
    // The Pool retains its original native instance. This second instance is
    // prepared once for the backend-private subset and Head reduction entries.
    const PackageKernelDescriptor package{kernel_id, "sm_121", quantization, expert_block_bytes,
        workspace_bytes / maximum_tokens, views, std::size(views), 4096, maximum_tokens};
    const char* reason{};
    primitives = native::routed_plugin().create(&input, &package, &reason);
    require(primitives != nullptr, reason ? reason : "Qwen Owner native activation failed");
    descriptors.reserve(layers.size());
    for (const auto layer : layers) {
      auto descriptor = std::make_unique<Descriptor>(layer, workspace_bytes);
      runtime->validate_routed_node(descriptor->node, descriptor->domain);
      const bool accepted = native::routed_plugin().validate_node(primitives, &descriptor->node, &descriptor->domain, &reason);
      require(accepted, reason ? reason : "Qwen Owner native node rejected");
      descriptors.push_back(std::move(descriptor));
    }
    check(cuMemAlloc(&hidden_device, input_capacity), "Qwen Owner hidden allocation failed");
    check(cuMemAlloc(&ids_device, ids_capacity), "Qwen Owner IDs allocation failed");
    check(cuMemAlloc(&weights_device, weights_bytes), "Qwen Owner weights allocation failed");
    check(cuMemAlloc(&workspace, workspace_bytes), "Qwen Owner workspace allocation failed");
    check(cuMemHostAlloc(&staging, staging_bytes, 0), "Qwen Owner pinned staging allocation failed");
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "Qwen Owner stream creation failed");
    auto* host_weights = static_cast<std::byte*>(staging) + weights_offset;
    const std::array<float, routes_per_token> ones{1, 1, 1, 1, 1, 1, 1, 1};
    std::memcpy(host_weights, ones.data(), weights_bytes);
    check(cuMemsetD8Async(hidden_device, 0, input_capacity, stream), "Qwen Owner hidden initialization failed");
    check(cuMemsetD8Async(ids_device, 0, ids_capacity, stream), "Qwen Owner IDs initialization failed");
    check(cuMemcpyHtoDAsync(weights_device, host_weights, weights_bytes, stream), "Qwen Owner weights initialization failed");
    check(cuStreamSynchronize(stream), "Qwen Owner initialization drain failed");
  }

  ~Impl() {
    if (!context) return;
    if (busy.test_and_set(std::memory_order_acquire)) std::terminate();
    CurrentContext current(context->value);
    if (stream && cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    runtime.reset();
    if (primitives) native::routed_plugin().destroy(primitives);
    if (stream && cuStreamDestroy(stream) != CUDA_SUCCESS) std::terminate();
    for (const auto address : {workspace, weights_device, ids_device, hidden_device})
      if (address && cuMemFree(address) != CUDA_SUCCESS) std::terminate();
    if (staging && cuMemFreeHost(staging) != CUDA_SUCCESS) std::terminate();
  }

  OwnerMetrics execute(std::uint32_t layer, std::uint32_t tokens, std::span<const Route> routes,
                       std::span<const std::byte> hidden, std::span<std::byte> outputs,
                       const std::atomic_bool& cancelled) {
    SerializedCall serialized(busy);
    check_running();
    require(tokens && tokens <= maximum_tokens && !routes.empty() && routes.size() <= maximum_routes &&
            range(routes.data(), routes.size_bytes()), "Qwen Owner request bounds differ");
    const auto count = unique_experts(routes, tokens);
    require(count && hidden.size() == tokens * hidden_bytes &&
            outputs.size() == routes.size() * hidden_bytes && range(hidden.data(), hidden.size()) &&
            range(outputs.data(), outputs.size()), "Qwen Owner route/operand capacity differs");
    if (count > arena_slots)
      throw RuntimeError(RuntimeErrorCode::resource_exhausted, "Qwen unique Demand exceeds Owner Arena");
    const auto found = std::find_if(descriptors.begin(), descriptors.end(), [layer](const auto& d) {
      return d->domain.layer_id == layer;
    });
    require(found != descriptors.end(), "Unauthorized Qwen Owner layer");
    const auto& descriptor = **found;
    std::array<bool, expert_count> demanded{};
    std::size_t key_count{};
    for (std::size_t i = 0; i < routes.size(); ++i) {
      const auto& route = routes[i];
      require(route.expert_id % owner_count == owner_index, "Qwen route belongs to another Owner");
      if (!demanded[route.expert_id]) {
        demanded[route.expert_id] = true;
        keys[key_count++] = {layer, route.expert_id};
      }
      ordinals[i] = route.ordinal;
    }
    require(key_count == count, "Qwen stable unique Demand differs");
    check_cancelled(cancelled);
    CurrentContext current(context->value);
    require(idle(runtime->snapshot()), "Qwen Owner has an outstanding Lease");
    RequestLease lease(*runtime, stream);
    auto* const host_input = static_cast<std::byte*>(staging);
    auto* const host_ids = host_input + ids_offset;
    auto* const host_outputs = host_input + outputs_offset;
    std::memcpy(host_input, hidden.data(), hidden.size());
    std::memset(host_ids, 0, tokens * routes_per_token * sizeof(std::uint32_t));
    for (std::size_t i = 0; i < routes.size(); ++i) {
      const auto slot = tokens == 1 ? i : ordinals[i];
      std::memcpy(host_ids + slot * sizeof(std::uint32_t), &routes[i].expert_id, sizeof(std::uint32_t));
    }
    check(cuMemcpyHtoDAsync(hidden_device, host_input, hidden.size(), stream), "Qwen hidden upload failed");
    check(cuMemcpyHtoDAsync(ids_device, host_ids, tokens * routes_per_token * sizeof(std::uint32_t), stream),
          "Qwen IDs upload failed");
    check_running();
    check_cancelled(cancelled);
    const auto begin = Clock::now();
    lease.value = runtime->acquire_set(std::span(keys).first(count));
    const auto acquired = Clock::now();
    const auto entries = lease.value.experts();
    require(entries.size() == count, "Qwen actual Lease cardinality differs");
    std::array<bool, expert_count> received{};
    for (std::size_t i = 0; i < entries.size(); ++i) {
      const auto& entry = entries[i];
      require(entry.key.layer_id == layer && entry.key.expert_id < expert_count &&
              demanded[entry.key.expert_id] && !received[entry.key.expert_id] && entry.generation &&
              entry.page_index < page_count && entry.block_bytes == expert_block_bytes &&
              range(entry.device_block, entry.block_bytes) &&
              reinterpret_cast<std::uintptr_t>(entry.device_block) % 4096 == 0,
              "Qwen Owner received an invalid or unexpected actual Lease");
      const auto address = reinterpret_cast<std::uintptr_t>(entry.device_block);
      for (std::size_t j = 0; j < i; ++j) {
        const auto other = reinterpret_cast<std::uintptr_t>(entries[j].device_block);
        require(entry.page_index != entries[j].page_index &&
                !(address < other + expert_block_bytes && other < address + expert_block_bytes),
                "Qwen distinct Experts alias an actual Lease");
      }
      received[entry.key.expert_id] = true;
      unique_bindings[entry.key.expert_id] = {layer, entry.key.expert_id, entry.page_index,
          entry.generation, entry.device_block, entry.block_bytes};
    }
    for (std::size_t i = 0; i < routes.size(); ++i) {
      require(received[routes[i].expert_id], "Qwen acquisition omitted a demanded Expert");
      bindings[i] = unique_bindings[routes[i].expert_id];
    }
    const auto metrics = lease.value.metrics();
    require(metrics.filesystem_reads <= count && metrics.useful_bytes == metrics.filesystem_reads * expert_block_bytes,
            "Qwen unique Expert I/O accounting differs");
    check_running();
    check_cancelled(cancelled);
    native::RoutedOwnerRows rows{};
    const auto status = tokens == 1
        ? native::launch_routed_owner_subset(primitives,
            {&descriptor.node, &descriptor.domain, bindings.data(), routes.size(),
             reinterpret_cast<const void*>(hidden_device), reinterpret_cast<const void*>(ids_device),
             reinterpret_cast<const void*>(weights_device), reinterpret_cast<void*>(workspace), workspace_bytes, stream}, rows)
        : native::launch_routed_owner_batch(primitives,
            {&descriptor.node, &descriptor.domain, bindings.data(), ordinals.data(), routes.size(), tokens,
             reinterpret_cast<const void*>(hidden_device), reinterpret_cast<const void*>(ids_device),
             reinterpret_cast<void*>(workspace), workspace_bytes, stream}, rows);
    if (status != KernelStatusV1::success)
      throw RuntimeError(RuntimeErrorCode::kernel_launch_failure, "Qwen Owner subset enqueue failed");
    const auto base = reinterpret_cast<std::uintptr_t>(rows.data);
    require(rows.count == routes.size() && rows.row_bytes == hidden_bytes && rows.row_stride_bytes >= hidden_bytes &&
            rows.row_stride_bytes % 16 == 0 && base >= workspace && base - workspace <= workspace_bytes &&
            hidden_bytes <= workspace_bytes - (base - workspace) &&
            rows.count - 1 <= (workspace_bytes - (base - workspace) - hidden_bytes) / rows.row_stride_bytes,
            "Qwen Owner output rows escape held workspace");
    check_cancelled(cancelled);
    if (rows.row_stride_bytes == hidden_bytes) {
      check(cuMemcpyDtoHAsync(host_outputs, base, outputs.size(), stream), "Qwen compact batch readback failed");
    } else {
      for (std::size_t i = 0; i < rows.count; ++i)
        check(cuMemcpyDtoHAsync(host_outputs + i * hidden_bytes, base + i * rows.row_stride_bytes,
                               hidden_bytes, stream), "Qwen grouped route readback failed");
    }
    lease.retire();
    const auto completed = Clock::now();
    check_running();
    check_cancelled(cancelled);
    // Commit only complete unweighted rows, after real CUDA drain and release.
    // Input/output host aliasing is safe because all source reads are finished.
    std::memcpy(outputs.data(), host_outputs, outputs.size());
    return {metrics.filesystem_reads, metrics.useful_bytes, count - metrics.filesystem_reads,
            elapsed(begin, acquired), elapsed(acquired, completed)};
  }
};

OwnerExecutor::OwnerExecutor(std::unique_ptr<PackageRuntime> pool, std::span<const std::uint32_t> layers,
                             std::uint32_t owner, std::uint32_t owners) : impl_(std::make_unique<Impl>()) {
  impl_->initialize(nullptr, std::move(pool), layers, owner, owners);
}
OwnerExecutor::OwnerExecutor(const std::filesystem::path& activation, std::span<const std::uint32_t> layers,
                             std::uint32_t owner, std::uint32_t owners) : impl_(std::make_unique<Impl>()) {
  impl_->initialize(&activation, nullptr, layers, owner, owners);
}
OwnerExecutor::~OwnerExecutor() = default;
OwnerMetrics OwnerExecutor::execute(std::uint32_t layer, std::uint32_t tokens, std::span<const Route> routes,
                                    std::span<const std::byte> hidden, std::span<std::byte> outputs,
                                    const std::atomic_bool& cancelled) {
  return impl_->execute(layer, tokens, routes, hidden, outputs, cancelled);
}
void OwnerExecutor::validate_routed_node(const ResidentNodeDescriptorV1& node, const RoutedDomainDescriptorV1& domain) const {
  SerializedCall serialized(impl_->busy);
  impl_->check_running();
  require(std::any_of(impl_->descriptors.begin(), impl_->descriptors.end(), [&](const auto& descriptor) {
    return descriptor->domain.layer_id == domain.layer_id;
  }), "Unauthorized Qwen Owner Plan layer");
  CurrentContext current(impl_->context->value);
  // Keep the real Plan operation/buffer IDs; the Pool copies and seals them.
  impl_->runtime->validate_routed_node(node, domain);
}
ExpertPoolRuntimeContractV1 OwnerExecutor::contract() const noexcept { return impl_->runtime->contract(); }
std::array<std::byte, 16> OwnerExecutor::device_uuid() const noexcept { return impl_->uuid; }
KernelStatusV1 OwnerExecutor::reduce(const void* rows, const void* weights, void* output,
                                   std::uint32_t tokens, void* stream) noexcept {
  try {
    SerializedCall serialized(impl_->busy);
    impl_->check_running();
    if (!tokens || tokens > maximum_tokens) return KernelStatusV1::invalid_launch;
    CurrentContext current(impl_->context->value);
    return native::reduce_routed_owner_rows(impl_->primitives, rows, tokens * routes_per_token * hidden_bytes,
        weights, tokens * routes_per_token * sizeof(float), output, tokens * hidden_bytes, stream, tokens);
  } catch (...) { return KernelStatusV1::launch_failure; }
}
void OwnerExecutor::shutdown() noexcept {
  impl_->stopped.store(true, std::memory_order_release);
  // Stop admissions, not ownership: active Lease/stream retirement stays in
  // execute, and all native allocations remain alive until the caller drains.
  impl_->runtime->shutdown();
}
} // namespace mirage::experiments::qwen3_moe::dual_node
