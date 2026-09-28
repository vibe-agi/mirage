#include "owner_executor.hpp"
#include "oracle_trace.hpp"

#include "fixed_routed_expert_contract.hpp"
#include "mirage/backends/deepgemm_aot/routed/driver_routed_bundle.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"
#include "mirage/package_runtime.hpp"

#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace {
namespace r = mirage::backends::deepgemm_aot::routed;
namespace model = mirage::plugins::glm_moe_dsa;
using Clock = std::chrono::steady_clock;
constexpr auto layout = r::RoutedM1WorkspaceLayout::frozen();
constexpr std::size_t hidden_bytes = model::hidden_size * sizeof(std::uint16_t);
constexpr std::size_t output_bytes = model::routed_top_k * hidden_bytes;
static_assert(layout.valid() && layout.route_outputs_bf16.bytes == output_bytes);
static_assert(layout.input_scale_i32.bytes == 192 && layout.activation_scale_i32.bytes == 64);
static_assert(OwnerExecutionEvidence{}.leases.size() == model::routed_top_k);

void require(bool condition, const char* reason) {
  if (!condition) throw std::runtime_error(reason);
}
void check(CUresult status, const char* operation) {
  require(status == CUDA_SUCCESS, operation);
}
bool range(const void* pointer, std::size_t bytes) noexcept {
  return pointer && bytes && reinterpret_cast<std::uintptr_t>(pointer) <=
      std::numeric_limits<std::uintptr_t>::max() - bytes;
}
void check_cancelled(const std::atomic_bool& cancelled) {
  if (cancelled.load(std::memory_order_acquire))
    throw std::system_error(std::make_error_code(std::errc::operation_canceled), "Owner execution cancelled");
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
    check(cuInit(0), "Owner cuInit failed");
    check(cuDeviceGet(&device, 0), "Owner cuDeviceGet failed");
    check(cuDevicePrimaryCtxRetain(&value, device), "Owner primary context retain failed");
  }
  ~PrimaryContext() {
    if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
  PrimaryContext(const PrimaryContext&) = delete;
  PrimaryContext& operator=(const PrimaryContext&) = delete;
};
struct CurrentContext final {
  CUcontext expected;
  explicit CurrentContext(CUcontext context) : expected(context) {
    check(cuCtxPushCurrent(context), "Owner context push failed");
  }
  ~CurrentContext() {
    CUcontext popped{};
    if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != expected) std::terminate();
  }
  CurrentContext(const CurrentContext&) = delete;
  CurrentContext& operator=(const CurrentContext&) = delete;
};
struct SerializedCall final {
  std::atomic_flag& busy;
  explicit SerializedCall(std::atomic_flag& flag) : busy(flag) {
    require(!busy.test_and_set(std::memory_order_acquire), "Concurrent Owner execution rejected");
  }
  ~SerializedCall() { busy.clear(std::memory_order_release); }
};

// Covers even an acquire exception. No queued work may outlive its actual
// Lease; an unrecoverable CUDA drain/retirement failure terminates this owner.
struct RequestLease final {
  PackageRuntime& runtime;
  CUstream stream;
  ExpertLeaseSet value;
  OwnerExecutionEvidence& evidence;
  bool lookahead{};
  bool retired{};
  RequestLease(PackageRuntime& owner, CUstream request_stream, OwnerExecutionEvidence& actual,
               bool has_lookahead = false)
      : runtime(owner), stream(request_stream), evidence(actual), lookahead(has_lookahead) {}
  void retire() noexcept {
    if (retired) return;
    if (cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    try {
      value.release();
      // In the experiment only, a separate actual future Lease can remain
      // pinned. The current Lease still retires strictly after GPU completion.
      if (!lookahead && !idle(runtime.snapshot())) std::terminate();
    } catch (...) { std::terminate(); }
    retired = true;
    // Includes exception unwinding: only the actual drain/release/idle success
    // records retirement, never an intention to release or predicted outcome.
    evidence.retired = true;
  }
  ~RequestLease() { retire(); }
};
}  // namespace

struct OwnerExecutor::Impl final {
  std::shared_ptr<PrimaryContext> context;
  KernelRegistry registry;
  std::unique_ptr<PackageRuntime> runtime;
  std::unique_ptr<r::DriverRoutedM1Bundle> primitives;
  std::vector<std::unique_ptr<FixedDescriptorBundle>> descriptors;
  std::array<std::byte, 16> uuid{};
  std::uint32_t owner_index{}, owner_count{};
  std::size_t arena_slots{};
  CUdeviceptr hidden_device{}, workspace{};
  void* staging{};
  CUstream stream{};
  std::atomic_flag busy = ATOMIC_FLAG_INIT;
  OwnerExecutionEvidence evidence{};
  // ponytail: one actual Owner call ahead, not an unbounded predictor framework.
  // The trace is admission-only; online decisions remain the real Router's.
  std::unique_ptr<OracleTrace> oracle;
  std::size_t oracle_cursor{};
  bool lookahead_enabled{};
  std::uint64_t accounted_reads{}, accounted_bytes{}, prefetched_calls{};
  std::mutex future_mutex;
  std::condition_variable future_changed;
  std::thread future_thread;
  const OracleStep* future_step{};
  bool future_done{}, future_stop{};
  ExpertLeaseSet future_lease;
  std::exception_ptr future_error;

  void future_loop() noexcept {
    try {
      CurrentContext current(context->value);
      std::unique_lock lock(future_mutex);
      for (;;) {
        future_changed.wait(lock, [&] { return future_stop || (future_step && !future_done); });
        if (future_stop) return;
        const auto* step = future_step;
        lock.unlock();
        std::array<ExpertKey, model::routed_top_k> keys{};
        for (std::size_t i = 0; i < step->count; ++i)
          keys[i] = {step->layer, step->routes[i].expert_id};
        // Uses the same bounded Arena, retained FDs and integrity policy.
        // Real acquire can evict; prefetch() intentionally cannot when full.
        auto acquired = runtime->acquire(std::span(keys).first(step->count));
        lock.lock();
        future_lease = std::move(acquired);
        future_done = true;
        future_changed.notify_all();
      }
    } catch (...) {
      std::lock_guard lock(future_mutex);
      future_error = std::current_exception();
      future_done = true;
      future_changed.notify_all();
    }
  }
  void stop_future() noexcept {
    {
      std::lock_guard lock(future_mutex);
      future_stop = true;
      future_changed.notify_all();
    }
    if (future_thread.joinable()) future_thread.join();
    // No future GPU work ever uses this Lease. All its I/O has joined.
    try { future_lease.release(); } catch (...) { std::terminate(); }
  }
  ExpertLeaseSet take_future() {
    std::unique_lock lock(future_mutex);
    if (!future_step) return {};
    future_changed.wait(lock, [&] { return future_done || future_error; });
    if (future_error) std::rethrow_exception(future_error);
    require(!future_lease.empty(), "Oracle future acquire returned no Lease");
    future_step = nullptr;
    future_done = false;
    return std::move(future_lease);
  }
  void start_future() {
    if (!lookahead_enabled) return;
    const auto* next = oracle->next(oracle_cursor);
    if (!next) return;  // Never prewarm a later request outside its timer.
    std::lock_guard lock(future_mutex);
    require(!future_stop && !future_step && !future_error && future_lease.empty(),
            "Oracle lookahead slot is not idle");
    future_step = next;
    ++prefetched_calls;
    future_changed.notify_all();
  }

  // Called only after Impl is fully constructed, so partial activation uses
  // this same context-aware destructor rather than abandoning raw handles.
  void initialize(const std::filesystem::path* activation,
                  std::unique_ptr<PackageRuntime> admitted_pool,
                  const std::filesystem::path& routed_bundle,
                  std::span<const std::uint32_t> layers,
                  std::uint32_t index, std::uint32_t count) {
    require((activation != nullptr) != (admitted_pool != nullptr),
            "Owner requires exactly one standalone activation or admitted pool");
    runtime = std::move(admitted_pool);
    require(count && index < count, "Invalid Owner placement");
    require(!layers.empty() && layers.size() <= std::numeric_limits<std::size_t>::max() / sizeof(layers[0]) &&
            range(layers.data(), layers.size_bytes()), "Empty or invalid Owner layers");
    for (std::size_t i = 0; i < layers.size(); ++i)
      require(std::find(layers.begin(), layers.begin() + i, layers[i]) == layers.begin() + i,
              "Duplicate Owner layer");
    owner_index = index;
    owner_count = count;
    // Loader admission used device 0's existing primary context. Observe the
    // caller before pushing our retained context; do not hide a foreign one.
    CUcontext admitted_context{};
    if (runtime) check(cuCtxGetCurrent(&admitted_context), "Owner admitted context query failed");
    context = std::make_shared<PrimaryContext>();
    CurrentContext current(context->value);
    if (runtime)
      require(admitted_context != nullptr && admitted_context == context->value,
              "Owner admitted pool requires the current device-0 primary context");
    CUuuid device_uuid{};
    static_assert(sizeof(device_uuid.bytes) == sizeof(uuid));
    check(cuDeviceGetUuid(&device_uuid, context->device), "Owner device UUID failed");
    std::memcpy(uuid.data(), device_uuid.bytes, uuid.size());
    if (activation) {
      registry.register_routed_expert_plugin(r::routed_m1_plugin(),
          std::make_shared<const r::RoutedM1ActivationInput>(
              r::RoutedM1ActivationInput{routed_bundle, context->value, context}));
      runtime = PackageRuntime::activate(*activation, registry);
    }
    // The adopted pool keeps its actual retained FDs, Arena, Plugin instance,
    // and original activation/context owner. No catalog or weight reopen.
    // Loader's outer context owner must outlive ModelRuntime/this Owner; its
    // deleter may own the caller's thread-local CUDA context-stack entry.
    const auto contract = runtime->contract();
    require(contract.kernel_id == model::routed_expert_kernel_id &&
            contract.target_sm == model::routed_expert_target_sm &&
            contract.quantization_id == model::routed_expert_quantization_id &&
            contract.block_alignment == model::expert_block_alignment &&
            contract.block_bytes == model::expert_block_bytes &&
            contract.workspace_bytes_per_token == model::package_workspace_bytes_per_token &&
            contract.workspace_max_tokens >= 1 && contract.supports_routed_launch,
            "Owner actual pool contract differs from the fixed routed backend");
    const auto initial = runtime->snapshot();
    require(idle(initial) && initial.activation_prewarm_reads == 0,
            "Owner requires idle activation without prewarm");
    if (!activation)
      require(initial.acquisitions == 0 && initial.ready_pages == 0 && initial.filesystem_reads == 0,
              "Owner may only adopt the Loader's unused admitted pool");
    arena_slots = initial.arena_slots;
    primitives = r::DriverRoutedM1Bundle::activate(routed_bundle);
    descriptors.reserve(layers.size());
    for (const auto layer : layers) {
      auto descriptor = std::make_unique<FixedDescriptorBundle>(layer);
      runtime->validate_routed_node(descriptor->node(), descriptor->domain());
      descriptors.push_back(std::move(descriptor));
    }
    check(cuMemAlloc(&hidden_device, hidden_bytes), "Owner hidden allocation failed");
    check(cuMemAlloc(&workspace, layout.bytes), "Owner workspace allocation failed");
    check(cuMemHostAlloc(&staging, hidden_bytes + output_bytes, 0), "Owner pinned staging allocation failed");
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "Owner stream creation failed");
    const char* trace_path = std::getenv("MIRAGE_ORACLE_ROUTE_TRACE");
    const char* mode = std::getenv("MIRAGE_ORACLE_LOOKAHEAD");
    if (trace_path || mode) {
      require(trace_path && *trace_path && mode &&
              (std::strcmp(mode, "0") == 0 || std::strcmp(mode, "1") == 0),
              "Oracle requires route trace and explicit lookahead 0 or 1");
      oracle = std::make_unique<OracleTrace>(trace_path, index, count);
      lookahead_enabled = std::strcmp(mode, "1") == 0;
      require(!lookahead_enabled || (initial.demand_slots >= 2 && arena_slots >= 16),
              "Oracle lookahead requires two demand slots and 16 Arena slots");
      if (lookahead_enabled) future_thread = std::thread([this] { future_loop(); });
    }
  }

  ~Impl() {
    if (!context) return;
    if (busy.test_and_set(std::memory_order_acquire)) std::terminate();
    stop_future();
    CurrentContext current(context->value);
    if (stream && cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    runtime.reset();
    primitives.reset();
    if (stream && cuStreamDestroy(stream) != CUDA_SUCCESS) std::terminate();
    if (workspace && cuMemFree(workspace) != CUDA_SUCCESS) std::terminate();
    if (hidden_device && cuMemFree(hidden_device) != CUDA_SUCCESS) std::terminate();
    if (staging && cuMemFreeHost(staging) != CUDA_SUCCESS) std::terminate();
  }

  OwnerMetrics execute(std::uint32_t layer, std::span<const Route> routes,
                       std::span<const std::byte> hidden,
                       std::span<std::byte> outputs,
                       const std::atomic_bool& cancelled) {
    SerializedCall serialized(busy);
    try {
    evidence = {};
    require(!routes.empty() && routes.size() <= model::routed_top_k &&
            routes.size() <= arena_slots && range(routes.data(), routes.size_bytes()),
            "Owner routes exceed bounded capacity");
    require(hidden.size() == hidden_bytes && range(hidden.data(), hidden.size()) &&
            outputs.size() == routes.size() * hidden_bytes && range(outputs.data(), outputs.size()),
            "Owner hidden/output capacity differs");
    const auto found = std::find_if(descriptors.begin(), descriptors.end(), [&](const auto& descriptor) {
      return descriptor->domain().layer_id == layer;
    });
    require(found != descriptors.end(), "Unauthorized Owner layer");
    const auto& descriptor = **found;
    std::array<ExpertKey, model::routed_top_k> keys{};
    std::array<std::uint32_t, model::routed_top_k> ordinals{};
    std::array<RoutedExpertBindingV1, model::routed_top_k> bindings{};
    for (std::size_t i = 0; i < routes.size(); ++i) {
      require(routes[i].ordinal < model::routed_top_k && routes[i].expert_id < model::routed_expert_count &&
              routes[i].expert_id % owner_count == owner_index, "Route does not belong to this Owner");
      for (std::size_t prior = 0; prior < i; ++prior)
        require(routes[prior].ordinal != routes[i].ordinal && routes[prior].expert_id != routes[i].expert_id,
                "Duplicate Owner ordinal or Expert");
      keys[i] = {layer, routes[i].expert_id};
      ordinals[i] = routes[i].ordinal;
    }
    check_cancelled(cancelled);
    if (oracle) static_cast<void>(oracle->expect(oracle_cursor, layer, routes));
    CurrentContext current(context->value);
    const auto before = runtime->snapshot();
    require(lookahead_enabled || idle(before), "Owner has outstanding work before acquire");
    RequestLease lease(*runtime, stream, evidence, lookahead_enabled);
    auto* const host_input = static_cast<std::byte*>(staging);
    auto* const host_outputs = host_input + hidden_bytes;
    std::memcpy(host_input, hidden.data(), hidden_bytes);
    check(cuMemcpyHtoDAsync(hidden_device, host_input, hidden_bytes, stream), "Owner hidden upload failed");
    std::array<bool, model::routed_top_k> announced{};
    auto launch_ready = [&](std::span<const LeasedExpert> ready) {
      check_cancelled(cancelled);
      std::array<RoutedExpertBindingV1, model::routed_top_k> batch{};
      std::array<std::uint32_t, model::routed_top_k> positions{};
      require(!ready.empty() && ready.size() <= routes.size(), "Owner ready batch is invalid");
      for (std::size_t j = 0; j < ready.size(); ++j) {
        const auto& entry = ready[j];
        const auto found = std::find(keys.begin(), keys.begin() + routes.size(), entry.key);
        require(found != keys.begin() + routes.size() && entry.device_block && entry.generation &&
                entry.block_bytes == model::expert_block_bytes, "Owner received an unexpected ready Lease");
        const auto i = static_cast<std::size_t>(found - keys.begin());
        require(!announced[i], "Owner received a duplicate ready Expert");
        announced[i] = true;
        batch[j] = {layer, entry.key.expert_id, entry.page_index, entry.generation,
                    entry.device_block, entry.block_bytes};
        bindings[i] = batch[j];
        positions[j] = routes[i].ordinal;
        evidence.leases[evidence.count++] = {
            routes[i], entry.key.layer_id, entry.page_index, entry.generation,
            reinterpret_cast<std::uintptr_t>(entry.device_block), entry.block_bytes};
      }
      // Reuse the exact private subset body. Each ready group quantizes the
      // same hidden again; that bounded extra launch is included in timing.
      evidence.launched = true;
      const auto status = r::launch_routed_m1_subset(*primitives,
          {&descriptor.node(), &descriptor.domain(), batch.data(), positions.data(), ready.size(),
           reinterpret_cast<const void*>(hidden_device), hidden_bytes,
           reinterpret_cast<void*>(workspace), layout.bytes, stream});
      require(status == KernelStatusV1::success, "Owner ready subset launch failed");
    };
    struct ReadyContext { decltype(launch_ready)* enqueue; CUstream stream; } ready_context{&launch_ready, stream};
    const auto acquire_start = Clock::now();
    if (lookahead_enabled) lease.value = take_future();
    if (!lease.value.empty()) {
      // Exact matching was checked before taking the future capability. Do
      // not substitute trace IDs for Router IDs or bypass any CUDA compute.
      launch_ready(lease.value.experts());
    } else lease.value = runtime->acquire(std::span(keys).first(routes.size()),
        {&ready_context,
         [](void* opaque, std::span<const LeasedExpert> ready) {
           (*static_cast<ReadyContext*>(opaque)->enqueue)(ready);
         },
         [](void* opaque) noexcept {
           if (cuStreamSynchronize(static_cast<ReadyContext*>(opaque)->stream) != CUDA_SUCCESS)
             std::terminate();
         }});
    const auto acquired = Clock::now();
    const auto entries = lease.value.experts();
    require(entries.size() == routes.size(), "Owner Lease cardinality differs");
    for (std::size_t i = 0; i < routes.size(); ++i) {
      require(announced[i], "Owner acquisition omitted a ready Expert");
      const auto entry = std::find_if(entries.begin(), entries.end(), [&](const auto& value) { return value.key == keys[i]; });
      require(entry != entries.end() && entry->device_block && entry->generation &&
              entry->block_bytes == model::expert_block_bytes, "Owner has no matching actual Lease");
      require(bindings[i].page_index == entry->page_index &&
              bindings[i].expected_generation == entry->generation &&
              bindings[i].device_block == entry->device_block &&
              bindings[i].block_bytes == entry->block_bytes,
              "Owner final Lease differs from its actual queued capability");
    }
    // Do not overwrite any announcement until the entire final set is checked:
    // a later validation failure must retain every already-queued capability.
    for (std::size_t i = 0; i < routes.size(); ++i) {
      const auto& binding = bindings[i];
      evidence.leases[i] = {routes[i], layer, binding.page_index, binding.expected_generation,
                           reinterpret_cast<std::uintptr_t>(binding.device_block), binding.block_bytes};
    }
    evidence.count = routes.size();
    const auto demand_metrics = lease.value.metrics();
    // Current pins protect the running kernels while the next actual demand
    // faults into other Arena slots. No ready callback reenters the Runtime.
    start_future();
    // Normalize successful evidence back to original Route order. Errors keep
    // only actually announced Leases; Runtime drains before rollback on throw.
    check_cancelled(cancelled);
    for (std::size_t i = 0; i < routes.size(); ++i) {
      check(cuMemcpyDtoHAsync(host_outputs + i * hidden_bytes,
          workspace + layout.route_outputs_bf16.offset + ordinals[i] * hidden_bytes,
          hidden_bytes, stream), "Owner route readback failed");
    }
    lease.retire();
    // All requested DtoH rows were queued successfully and are now synchronized.
    // This does not authorize caller delivery if later cancellation/checks fail.
    evidence.completed = true;
    const auto completed = Clock::now();
    const auto after = runtime->snapshot();
    require((lookahead_enabled || idle(after)) && after.filesystem_reads >= before.filesystem_reads &&
            after.filesystem_bytes >= before.filesystem_bytes,
            "Owner completion metrics or retirement differ");
    // Future I/O overlaps this call, so global snapshot deltas are not this
    // demand's counters. Charge every prefetched read when its Lease is used.
    const auto reads = oracle ? demand_metrics.filesystem_reads : after.filesystem_reads - before.filesystem_reads;
    const auto bytes = oracle ? demand_metrics.useful_bytes : after.filesystem_bytes - before.filesystem_bytes;
    require(reads <= routes.size(), "Owner performed unexpected Fault reads");
    if (oracle) {
      accounted_reads += reads;
      accounted_bytes += bytes;
      const bool boundary = oracle->next(oracle_cursor) == nullptr;
      ++oracle_cursor;
      if (boundary) {
        require(idle(after) && accounted_reads == after.filesystem_reads &&
                accounted_bytes == after.filesystem_bytes,
                "Oracle request boundary has outstanding work or uncharged I/O");
        std::fprintf(stderr, "oracle-route-v1 owner=%u lookahead=%u consumed=%zu/%zu scheduled=%llu reads=%llu bytes=%llu idle=1\n",
            owner_index, lookahead_enabled ? 1u : 0u, oracle_cursor, oracle->size(),
            static_cast<unsigned long long>(prefetched_calls),
            static_cast<unsigned long long>(accounted_reads),
            static_cast<unsigned long long>(accounted_bytes));
      }
    }
    check_cancelled(cancelled);
    // Only requested rows were read; neither stale unowned rows nor a partial
    // failed request can be delivered. Host input/output aliasing is safe here.
    std::memcpy(outputs.data(), host_outputs, outputs.size());
    check_cancelled(cancelled);
    return {reads, bytes,
            routes.size() - reads, elapsed(acquire_start, acquired), elapsed(acquired, completed)};
  } catch (...) {
    // Current RequestLease already synchronized/released during unwinding.
    // Join pending I/O and drop its pins before returning a failed call.
    stop_future();
    throw;
    }
  }
};

OwnerExecutor::OwnerExecutor(const std::filesystem::path& activation,
                             const std::filesystem::path& routed_bundle,
                             std::span<const std::uint32_t> allowed_layers,
                             std::uint32_t owner_index, std::uint32_t owner_count)
    : impl_(std::make_unique<Impl>()) {
  impl_->initialize(&activation, nullptr, routed_bundle, allowed_layers, owner_index, owner_count);
}
OwnerExecutor::OwnerExecutor(std::unique_ptr<PackageRuntime> admitted_pool,
                             const std::filesystem::path& routed_bundle,
                             std::span<const std::uint32_t> allowed_layers,
                             std::uint32_t owner_index, std::uint32_t owner_count)
    : impl_(std::make_unique<Impl>()) {
  impl_->initialize(nullptr, std::move(admitted_pool), routed_bundle, allowed_layers, owner_index, owner_count);
}
OwnerExecutor::~OwnerExecutor() = default;
OwnerMetrics OwnerExecutor::execute(std::uint32_t layer, std::span<const Route> routes,
                                    std::span<const std::byte> hidden,
                                    std::span<std::byte> outputs,
                                    const std::atomic_bool& cancelled) {
  return impl_->execute(layer, routes, hidden, outputs, cancelled);
}
std::array<std::byte, 16> OwnerExecutor::device_uuid() const noexcept { return impl_->uuid; }
const OwnerExecutionEvidence& OwnerExecutor::last_execution() const noexcept { return impl_->evidence; }
ExpertPoolRuntimeContractV1 OwnerExecutor::contract() const noexcept { return impl_->runtime->contract(); }
void OwnerExecutor::validate_routed_node(const ResidentNodeDescriptorV1& node,
                                        const RoutedDomainDescriptorV1& domain) const {
  SerializedCall serialized(impl_->busy);
  require(std::any_of(impl_->descriptors.begin(), impl_->descriptors.end(), [&](const auto& descriptor) {
    return descriptor->domain().layer_id == domain.layer_id;
  }), "Unauthorized Owner Plan layer");
  CurrentContext current(impl_->context->value);
  // Preserve the real operation/buffer IDs. The shared Runtime deep-copies
  // this validation and seals new descriptors at the first actual acquire.
  impl_->runtime->validate_routed_node(node, domain);
}
void OwnerExecutor::shutdown() noexcept { impl_->runtime->shutdown(); }

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
