#include "cuda_execution_platform.hpp"
#include "model_runtime.hpp"
#include "local_routed_dispatch.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__unix__)
#include <sys/wait.h>
#include <unistd.h>
#endif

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
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), bytes) ==
      0) {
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

namespace {

namespace cuda = mirage::model_runtime_candidate::cuda;

enum class FakeOperation : std::uint8_t {
  none,
  initialize,
  device_allocate,
  host_allocate,
  host_device_pointer,
  stream_create,
  event_create,
  memset_async,
  event_record,
  stream_synchronize,
};

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void require_platform_error(Function&& function, const char* message) {
  try {
    function();
  } catch (const mirage::model_runtime_candidate::PlatformError&) {
    return;
  }
  throw std::runtime_error(message);
}

template <typename Function>
void require_runtime_error(
    Function&& function,
    const mirage::model_runtime_candidate::ModelRuntimeErrorCode expected,
    const char* message) {
  try {
    function();
  } catch (const mirage::model_runtime_candidate::ModelRuntimeError& error) {
    require(error.code() == expected, message);
    return;
  }
  throw std::runtime_error(message);
}

class FakeCudaApi final : public cuda::CudaApi {
 public:
  cuda::CudaCallResult initialize() noexcept override {
    return result(FakeOperation::initialize);
  }

  cuda::CudaCallResult device_allocate(void** pointer,
                                       const std::size_t bytes) noexcept override {
    ++device_allocation_calls;
    if (const auto status = result(FakeOperation::device_allocate);
        status.kind != cuda::CudaCallKind::success) {
      return status;
    }
    *pointer = std::malloc(bytes);
    if (*pointer == nullptr) return {cuda::CudaCallKind::failure, "malloc"};
    ++active_device_allocations;
    return {};
  }

  cuda::CudaCallResult device_release(void* pointer) noexcept override {
    std::free(pointer);
    --active_device_allocations;
    return {};
  }

  cuda::CudaCallResult host_allocate(void** pointer,
                                     const std::size_t bytes) noexcept override {
    ++host_allocation_calls;
    if (const auto status = result(FakeOperation::host_allocate);
        status.kind != cuda::CudaCallKind::success) {
      return status;
    }
    *pointer = std::malloc(bytes);
    if (*pointer == nullptr) return {cuda::CudaCallKind::failure, "malloc"};
    ++active_host_allocations;
    return {};
  }
  cuda::CudaCallResult host_device_pointer(void** device,
                                           void* host) noexcept override {
    if (const auto status = result(FakeOperation::host_device_pointer);
        status.kind != cuda::CudaCallKind::success) {
      return status;
    }
    *device = static_cast<std::byte*>(host) + device_alias_bias;
    return {};
  }
  cuda::CudaCallResult host_release(void* pointer) noexcept override {
    std::free(pointer);
    --active_host_allocations;
    return {};
  }
  cuda::CudaCallResult stream_create(std::uintptr_t* stream) noexcept override {
    ++stream_create_calls;
    if (const auto status = result(FakeOperation::stream_create);
        status.kind != cuda::CudaCallKind::success) {
      return status;
    }
    *stream = ++next_handle;
    ++active_streams;
    return {};
  }
  cuda::CudaCallResult stream_destroy(std::uintptr_t) noexcept override {
    --active_streams;
    return {};
  }
  cuda::CudaCallResult event_create(std::uintptr_t* event) noexcept override {
    ++event_create_calls;
    if (const auto status = result(FakeOperation::event_create);
        status.kind != cuda::CudaCallKind::success) {
      return status;
    }
    *event = ++next_handle;
    ++active_events;
    return {};
  }
  cuda::CudaCallResult event_destroy(std::uintptr_t) noexcept override {
    --active_events;
    return {};
  }
  cuda::CudaCallResult memset_async(void* device, const int value,
                                    const std::size_t bytes,
                                    std::uintptr_t) noexcept override {
    if (const auto status = result(FakeOperation::memset_async);
        status.kind != cuda::CudaCallKind::success) {
      return status;
    }
    std::memset(device, value, bytes);
    return {};
  }
  cuda::CudaCallResult event_record(std::uintptr_t,
                                    std::uintptr_t) noexcept override {
    if (const auto status = result(FakeOperation::event_record);
        status.kind != cuda::CudaCallKind::success) {
      return status;
    }
    ++records;
    return {};
  }
  cuda::CudaCallResult event_query(std::uintptr_t) noexcept override {
    queries.fetch_add(1, std::memory_order_relaxed);
    if (hold_queries.load(std::memory_order_acquire)) {
      return {cuda::CudaCallKind::not_ready, "not ready"};
    }
    if (queries_until_ready != 0) {
      --queries_until_ready;
      return {cuda::CudaCallKind::not_ready, "not ready"};
    }
    return query_result;
  }
  cuda::CudaCallResult stream_synchronize(std::uintptr_t) noexcept override {
    ++synchronizations;
    return result(FakeOperation::stream_synchronize);
  }

  std::size_t active_device_allocations{0};
  std::size_t active_host_allocations{0};
  std::size_t device_allocation_calls{0};
  std::size_t host_allocation_calls{0};
  std::size_t device_alias_bias{0};
  std::uintptr_t next_handle{0};
  std::size_t active_streams{0};
  std::size_t active_events{0};
  std::size_t stream_create_calls{0};
  std::size_t event_create_calls{0};
  std::size_t records{0};
  std::atomic_size_t queries{0};
  std::size_t synchronizations{0};
  cuda::CudaCallResult query_result{};
  std::size_t queries_until_ready{0};
  std::atomic_bool hold_queries{false};
  FakeOperation fail_next{FakeOperation::none};

 private:
  cuda::CudaCallResult result(const FakeOperation operation) noexcept {
    if (fail_next != operation) return {};
    fail_next = FakeOperation::none;
    return {cuda::CudaCallKind::failure, "injected CUDA failure"};
  }
};

namespace candidate = mirage::model_runtime_candidate;

struct SyntheticPluginContext {
  mutable std::atomic_size_t resident_launches{0};
  mutable std::atomic_size_t router_launches{0};
};

struct SyntheticPluginInstance {
  const SyntheticPluginContext* context;
};

bool validate_resident(
    const mirage::ResidentNodeDescriptorV1* descriptor,
    const char** reason) {
  const auto valid =
      descriptor != nullptr && descriptor->operation_id != nullptr &&
      descriptor->kernel_id != nullptr && descriptor->target_sm != nullptr &&
      std::string_view(descriptor->target_sm) == "sm_test" &&
      descriptor->workspace_alignment == 256;
  if (!valid && reason != nullptr) *reason = "synthetic CUDA node differs";
  return valid;
}

void* create_resident(const void* input,
                      const mirage::ResidentNodeDescriptorV1* const* nodes,
                      const std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (input == nullptr || nodes == nullptr || count == 0) {
    if (reason != nullptr) *reason = "missing synthetic CUDA activation input";
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate_resident(nodes[index], reason)) return nullptr;
  }
  try {
    // Use the test's paired malloc/free new/delete interposer under ASan.
    return new SyntheticPluginInstance{
        static_cast<const SyntheticPluginContext*>(input)};
  } catch (const std::bad_alloc&) {
    if (reason != nullptr) {
      *reason = "synthetic CUDA activation allocation failed";
    }
    return nullptr;
  }
}

void destroy_resident(void* instance) noexcept {
  delete static_cast<SyntheticPluginInstance*>(instance);
}

std::int32_t launch_resident(void* opaque,
                            const mirage::ResidentLaunchV1* launch) {
  const auto* instance = static_cast<const SyntheticPluginInstance*>(opaque);
  const auto* plugin_context = instance == nullptr ? nullptr : instance->context;
  if (launch == nullptr || launch->descriptor == nullptr ||
      launch->descriptor->operation_id == nullptr || plugin_context == nullptr ||
      launch->inputs == nullptr || launch->outputs == nullptr ||
      launch->workspace == nullptr ||
      launch->descriptor->workspace_bytes != 64 ||
      launch->stream == nullptr || launch->tokens != 1) {
    return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
  }
  const std::string_view operation(launch->descriptor->operation_id);
  if (operation == "test.cuda.resident.input") {
    if (launch->mutable_state == nullptr) {
      return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
    }
    const auto input = *static_cast<const std::int32_t*>(launch->inputs[0]);
    auto* state = static_cast<std::int32_t*>(launch->mutable_state[0]);
    *static_cast<std::int32_t*>(launch->outputs[0]) = input + *state;
    ++*state;
    ++plugin_context->resident_launches;
    return static_cast<std::int32_t>(mirage::KernelStatusV1::success);
  }
  if (operation == "test.cuda.router") {
    const auto hidden = *static_cast<const std::int32_t*>(launch->inputs[0]);
    *static_cast<std::int32_t*>(launch->outputs[0]) = hidden & 1;
    *static_cast<float*>(launch->outputs[1]) = 1.0F;
    ++plugin_context->router_launches;
    return static_cast<std::int32_t>(mirage::KernelStatusV1::success);
  }
  if (operation == "test.cuda.resident.output") {
    *static_cast<std::int32_t*>(launch->outputs[0]) =
        *static_cast<const std::int32_t*>(launch->inputs[0]);
    ++plugin_context->resident_launches;
    return static_cast<std::int32_t>(mirage::KernelStatusV1::success);
  }
  return static_cast<std::int32_t>(
      mirage::KernelStatusV1::incompatible_descriptor);
}

class SyntheticExpertStore final : public candidate::ExpertStorePort {
 public:
  void dispatch_routed(std::size_t slot, const candidate::RoutedDispatch& request,
                       const std::atomic_bool& cancelled) override {
    candidate::dispatch_local_routed(*this, slot, request, cancelled);
  }
  explicit SyntheticExpertStore(const std::size_t sessions)
      : slots_(sessions) {}

  candidate::ExpertStoreContract contract() const noexcept override {
    return candidate::ExpertStoreContract{
        "test.cuda.expert", "sm_test", "test.quantization", alignof(Block),
        sizeof(Block), 64, 1, slots_.size(), true};
  }

  void validate_routed_node(
      const mirage::ResidentNodeDescriptorV1& node,
      const mirage::RoutedDomainDescriptorV1& domain) const override {
    if (node.kernel_id == nullptr ||
        std::string_view(node.kernel_id) != "test.cuda.expert" ||
        domain.expert_count != blocks_.size() || domain.top_k != 1) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::unsupported_contract,
          "synthetic CUDA Expert contract differs");
    }
  }

  void acquire(const std::size_t session_slot,
               const std::span<const mirage::ExpertKey> demand,
               const std::atomic_bool& cancelled) {
    if (shutting_down_.load(std::memory_order_acquire)) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::shutting_down,
          "synthetic CUDA Expert store is shutting down");
    }
    if (cancelled.load(std::memory_order_acquire)) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::cancelled,
          "synthetic CUDA Expert acquire was cancelled");
    }
    if (session_slot >= slots_.size() || demand.size() != 1 ||
        slots_[session_slot].count != 0 ||
        demand[0].expert_id >= blocks_.size()) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::resource_exhausted,
          "synthetic CUDA Expert demand is invalid");
    }
    auto& slot = slots_[session_slot];
    slot.expert = mirage::LeasedExpert{
        demand[0], demand[0].expert_id, 1, &blocks_[demand[0].expert_id],
        sizeof(Block)};
    slot.count = 1;
    ++active_leases_;
    ++acquisitions_;
  }

  std::span<const mirage::LeasedExpert> experts(
      const std::size_t session_slot) const noexcept {
    if (session_slot >= slots_.size()) return {};
    return {&slots_[session_slot].expert, slots_[session_slot].count};
  }

  void launch_routed(
      const std::size_t session_slot,
      const mirage::RoutedExpertLaunchV1& launch) {
    if (session_slot >= slots_.size() || slots_[session_slot].count != 1 ||
        launch.routes == nullptr || launch.route_count != 1 ||
        launch.inputs == nullptr || launch.outputs == nullptr ||
        launch.workspace == nullptr || launch.workspace_bytes != 64 ||
        launch.stream == nullptr ||
        launch.routes[0].device_block !=
            slots_[session_slot].expert.device_block) {
      throw candidate::ExpertStoreError(
          candidate::ExpertStoreErrorCode::launch_failure,
          "synthetic CUDA routed launch differs");
    }
    *static_cast<std::int32_t*>(launch.outputs[0]) =
        *static_cast<const std::int32_t*>(launch.inputs[0]) +
        static_cast<std::int32_t>(launch.routes[0].expert_id);
    ++launches_;
  }

  void release(const std::size_t session_slot) noexcept override {
    if (session_slot >= slots_.size()) return;
    active_leases_ -= slots_[session_slot].count;
    slots_[session_slot].count = 0;
  }

  void shutdown() noexcept override {
    shutting_down_.store(true, std::memory_order_release);
  }

  [[nodiscard]] std::size_t active_leases() const noexcept {
    return active_leases_;
  }
  [[nodiscard]] std::size_t acquisitions() const noexcept {
    return acquisitions_;
  }
  [[nodiscard]] std::size_t launches() const noexcept { return launches_; }

 private:
  struct alignas(16) Block {
    std::array<std::byte, 16> payload{};
  };
  struct LeaseSlot {
    mirage::LeasedExpert expert{};
    std::size_t count{0};
  };

  std::array<Block, 2> blocks_{};
  std::vector<LeaseSlot> slots_;
  std::atomic_bool shutting_down_{false};
  std::size_t active_leases_{0};
  std::size_t acquisitions_{0};
  std::size_t launches_{0};
};

candidate::BufferSpec buffer(std::string id,
                             const candidate::BufferStorage storage,
                             const mirage::ScalarType dtype,
                             const std::uint32_t rank,
                             const std::array<std::int64_t, 4>& shape,
                             const std::array<std::int64_t, 4>& strides,
                             const std::size_t bytes,
                             const std::size_t live_from,
                             const std::size_t live_through) {
  return candidate::BufferSpec{std::move(id), storage, dtype, rank, shape,
                               strides,       bytes,   256,   live_from,
                               live_through};
}

candidate::NodeSpec node(std::string id, const candidate::NodeKind kind,
                         std::string operation, std::string kernel,
                         std::vector<std::size_t> dependencies,
                         std::vector<std::size_t> inputs,
                         std::vector<std::size_t> outputs,
                         std::vector<std::size_t> state = {}) {
  return candidate::NodeSpec{
      std::move(id),       kind,          std::move(operation),
      std::move(kernel),   std::move(dependencies),
      std::move(inputs),   std::move(outputs),
      std::move(state),    {},
      64,                  256};
}

candidate::ActivatedModel synthetic_routed_model() {
  candidate::PlanSpec plan;
  plan.target_sm = "sm_test";
  plan.max_sessions = 2;
  plan.max_positions = 8;
  plan.buffers = {
      buffer("test.input", candidate::BufferStorage::input,
             mirage::ScalarType::int32, 1, {1, 0, 0, 0}, {1, 0, 0, 0}, 4, 0,
             0),
      buffer("test.state", candidate::BufferStorage::session_state,
             mirage::ScalarType::int32, 1, {1, 0, 0, 0}, {1, 0, 0, 0}, 4, 0,
             3),
      buffer("test.hidden", candidate::BufferStorage::scratch,
             mirage::ScalarType::int32, 1, {1, 0, 0, 0}, {1, 0, 0, 0}, 4, 0,
             2),
      buffer("test.route.ids", candidate::BufferStorage::scratch,
             mirage::ScalarType::int32, 2, {1, 1, 0, 0}, {1, 1, 0, 0}, 4, 1,
             2),
      buffer("test.route.weights", candidate::BufferStorage::scratch,
             mirage::ScalarType::fp32, 2, {1, 1, 0, 0}, {1, 1, 0, 0}, 4, 1,
             2),
      buffer("test.routed", candidate::BufferStorage::scratch,
             mirage::ScalarType::int32, 1, {1, 0, 0, 0}, {1, 0, 0, 0}, 4, 2,
             3),
      buffer("test.output", candidate::BufferStorage::output,
             mirage::ScalarType::int32, 1, {1, 0, 0, 0}, {1, 0, 0, 0}, 4, 3,
             4),
  };
  plan.nodes = {
      node("test.node.input", candidate::NodeKind::resident,
           "test.cuda.resident.input", "test.cuda.resident", {}, {0}, {2},
           {1}),
      node("test.node.router", candidate::NodeKind::router,
           "test.cuda.router", "test.cuda.router", {0}, {2}, {3, 4}),
      node("test.node.expert", candidate::NodeKind::routed_expert,
           "test.cuda.expert", "test.cuda.expert", {1}, {2, 3, 4}, {5}),
      node("test.node.output", candidate::NodeKind::resident,
           "test.cuda.resident.output", "test.cuda.resident", {2}, {5}, {6}),
  };
  plan.routed_domains = {candidate::RoutedDomainSpec{
      "test.domain", 5, 1, 2, 3, 4, 0, 2, 1, "test.cuda.expert",
      "test.quantization", 0}};
  plan.output_buffers = {6};
  return candidate::ActivatedModel{std::move(plan), {}};
}

void register_synthetic_plugins(mirage::KernelRegistry& registry,
                                const std::shared_ptr<SyntheticPluginContext>& context) {
  static constexpr std::array<const char*, 2> kernel_ids{
      "test.cuda.resident", "test.cuda.router"};
  registry.register_resident_plugin(mirage::ResidentKernelPluginV1{
      mirage::kernel_plugin_abi_v1, "test.cuda.plugin", kernel_ids.data(),
      kernel_ids.size(), validate_resident, create_resident, destroy_resident,
      launch_resident}, context);
}

class HeapBan final {
 public:
  HeapBan() { forbid_heap.store(true, std::memory_order_release); }
  ~HeapBan() { forbid_heap.store(false, std::memory_order_release); }
  HeapBan(const HeapBan&) = delete;
  HeapBan& operator=(const HeapBan&) = delete;
};

void put_input(candidate::ModelSession& session, const std::int32_t value) {
  const auto view = session.input(0);
  require(view.device != nullptr && view.host == nullptr &&
              view.bytes == sizeof(value) &&
              view.dtype == mirage::ScalarType::int32 && view.rank == 1 &&
              view.shape[0] == 1 && view.element_strides[0] == 1,
          "synthetic CUDA input view differs");
  *static_cast<std::int32_t*>(view.device) = value;
}

std::int32_t get_output(candidate::ModelSession& session) {
  const auto view = session.output(0);
  require(view.device != nullptr && view.host == nullptr &&
              view.bytes == sizeof(std::int32_t) &&
              view.dtype == mirage::ScalarType::int32 && view.rank == 1 &&
              view.shape[0] == 1 && view.element_strides[0] == 1,
          "synthetic CUDA output view differs");
  return *static_cast<const std::int32_t*>(view.device);
}

struct RoutedRuntimeFixture {
  RoutedRuntimeFixture()
      : api(std::make_shared<FakeCudaApi>()),
        platform(std::make_shared<cuda::CudaExecutionPlatform>(api)),
        store(std::make_shared<SyntheticExpertStore>(2)) {
    register_synthetic_plugins(registry, plugin_owner);
  }

  std::unique_ptr<candidate::ModelRuntime> activate() {
    std::vector<std::shared_ptr<candidate::ExpertStorePort>> stores{store};
    return candidate::ModelRuntime::activate(
        synthetic_routed_model(), registry, platform, std::move(stores));
  }

  std::shared_ptr<FakeCudaApi> api;
  std::shared_ptr<cuda::CudaExecutionPlatform> platform;
  std::shared_ptr<SyntheticExpertStore> store;
  std::shared_ptr<SyntheticPluginContext> plugin_owner =
      std::make_shared<SyntheticPluginContext>();
  SyntheticPluginContext& plugin = *plugin_owner;
  mirage::KernelRegistry registry;
};

void test_overaligned_device_allocation_is_owned_by_the_adapter() {
  auto api = std::make_shared<FakeCudaApi>();
  cuda::CudaExecutionPlatform platform(api);
  const auto region = platform.allocate(
      mirage::model_runtime_candidate::MemoryKind::device, 257, 4096);
  require(region.device != nullptr && region.host == nullptr &&
              region.bytes == 257 && region.alignment == 4096 &&
              reinterpret_cast<std::uintptr_t>(region.device) % 4096 == 0,
          "CUDA adapter did not satisfy the requested device alignment");
  require(platform.snapshot().active_device_allocations == 1 &&
              api->active_device_allocations == 1,
          "CUDA adapter did not retain the backing allocation");
  platform.release(region);
  require(platform.snapshot().active_device_allocations == 0 &&
              api->active_device_allocations == 0,
          "CUDA adapter leaked the backing device allocation");
}

void test_overaligned_host_mapping_preserves_both_views() {
  auto api = std::make_shared<FakeCudaApi>();
  cuda::CudaExecutionPlatform platform(api);
  const auto region = platform.allocate(
      mirage::model_runtime_candidate::MemoryKind::host_mapped, 513, 4096);
  require(region.device != nullptr && region.host != nullptr &&
              region.bytes == 513 && region.alignment == 4096 &&
              reinterpret_cast<std::uintptr_t>(region.device) % 4096 == 0 &&
              reinterpret_cast<std::uintptr_t>(region.host) % 4096 == 0,
          "CUDA adapter did not align both mapped-memory views");
  require(platform.snapshot().active_host_allocations == 1 &&
              api->active_host_allocations == 1,
          "CUDA adapter did not retain the mapped host allocation");
  platform.release(region);
  require(platform.snapshot().active_host_allocations == 0 &&
              api->active_host_allocations == 0,
          "CUDA adapter leaked the mapped host allocation");
}

void test_stream_event_and_async_zero_lifecycle() {
  auto api = std::make_shared<FakeCudaApi>();
  cuda::CudaExecutionPlatform platform(api);
  const auto region = platform.allocate(
      mirage::model_runtime_candidate::MemoryKind::host_mapped, 257, 64);
  std::memset(region.host, 0x5a, region.bytes);
  const auto stream = platform.create_stream();
  const auto event = platform.create_event();
  platform.zero(region.device, region.bytes, stream);
  platform.record(event, stream);
  std::atomic_bool cancelled{false};
  require(platform.wait(event, cancelled) ==
              mirage::model_runtime_candidate::WaitResult::complete,
          "CUDA completion event did not report success");
  const auto* bytes = static_cast<const std::byte*>(region.host);
  for (std::size_t index = 0; index < region.bytes; ++index) {
    require(bytes[index] == std::byte{0},
            "CUDA async zero did not update mapped storage");
  }
  platform.quiesce(stream);
  platform.destroy_event(event);
  platform.destroy_stream(stream);
  platform.release(region);
  const auto state = platform.snapshot();
  require(state.active_host_allocations == 0 && state.active_host_bytes == 0 &&
              state.active_streams == 0 && state.active_events == 0 &&
              api->records == 1 && api->queries == 1 &&
              api->synchronizations == 1,
          "CUDA stream/event lifecycle leaked bounded resources");
}

void test_cuda_failures_are_translated_and_rolled_back() {
  {
    auto api = std::make_shared<FakeCudaApi>();
    api->fail_next = FakeOperation::initialize;
    require_platform_error(
        [&] { cuda::CudaExecutionPlatform platform(api); },
        "CUDA context initialization failure was accepted");
  }
  {
    auto api = std::make_shared<FakeCudaApi>();
    cuda::CudaExecutionPlatform platform(api);
    require_platform_error(
        [&] {
          static_cast<void>(platform.allocate(
              static_cast<candidate::MemoryKind>(255), 64, 16));
        },
        "unknown CUDA memory kind was accepted");
    api->fail_next = FakeOperation::device_allocate;
    require_platform_error(
        [&] {
          static_cast<void>(platform.allocate(
              mirage::model_runtime_candidate::MemoryKind::device, 64, 16));
        },
        "CUDA device allocation failure was accepted");
    require(api->active_device_allocations == 0 &&
                platform.snapshot().active_device_allocations == 0,
            "failed CUDA device allocation leaked ownership");
  }
  {
    auto api = std::make_shared<FakeCudaApi>();
    cuda::CudaExecutionPlatform platform(api);
    api->fail_next = FakeOperation::host_device_pointer;
    require_platform_error(
        [&] {
          static_cast<void>(platform.allocate(
              mirage::model_runtime_candidate::MemoryKind::host_mapped, 64,
              16));
        },
        "CUDA mapped alias failure was accepted");
    require(api->active_host_allocations == 0 &&
                platform.snapshot().active_host_allocations == 0,
            "failed CUDA mapped alias leaked host ownership");
  }
  {
    auto api = std::make_shared<FakeCudaApi>();
    cuda::CudaExecutionPlatform platform(api);
    api->fail_next = FakeOperation::stream_create;
    require_platform_error([&] { static_cast<void>(platform.create_stream()); },
                           "CUDA stream creation failure was accepted");
    api->fail_next = FakeOperation::event_create;
    require_platform_error([&] { static_cast<void>(platform.create_event()); },
                           "CUDA event creation failure was accepted");
    require(platform.snapshot().active_streams == 0 &&
                platform.snapshot().active_events == 0,
            "failed CUDA handle creation published a resource");
  }
  {
    auto api = std::make_shared<FakeCudaApi>();
    cuda::CudaExecutionPlatform platform(api);
    const auto region = platform.allocate(
        mirage::model_runtime_candidate::MemoryKind::device, 64, 16);
    const auto stream = platform.create_stream();
    const auto event = platform.create_event();
    api->fail_next = FakeOperation::memset_async;
    require_platform_error([&] { platform.zero(region.device, 64, stream); },
                           "CUDA memset failure was accepted");
    api->fail_next = FakeOperation::event_record;
    require_platform_error([&] { platform.record(event, stream); },
                           "CUDA event-record failure was accepted");
    api->query_result = {cuda::CudaCallKind::failure,
                         "injected query failure"};
    std::atomic_bool cancelled{false};
    require(platform.wait(event, cancelled) ==
                mirage::model_runtime_candidate::WaitResult::failure,
            "CUDA event-query failure was reported as completion");
    api->query_result = {static_cast<cuda::CudaCallKind>(255),
                         "injected unknown status"};
    require(platform.wait(event, cancelled) ==
                mirage::model_runtime_candidate::WaitResult::failure,
            "unknown CUDA event status did not fail closed");
    api->query_result = {};
    api->queries_until_ready = 3;
    require(platform.wait(event, cancelled) ==
                mirage::model_runtime_candidate::WaitResult::complete,
            "CUDA not-ready polling did not reach completion");
    cancelled.store(true, std::memory_order_release);
    api->query_result = {cuda::CudaCallKind::not_ready, "not ready"};
    require(platform.wait(event, cancelled) ==
                mirage::model_runtime_candidate::WaitResult::cancelled,
            "CUDA completion wait ignored cancellation");
    platform.destroy_event(event);
    platform.destroy_stream(stream);
    platform.release(region);
  }
  {
    auto api = std::make_shared<FakeCudaApi>();
    cuda::CudaExecutionPlatform platform(api);
    api->device_alias_bias = 1;
    require_platform_error(
        [&] {
          static_cast<void>(platform.allocate(
              mirage::model_runtime_candidate::MemoryKind::host_mapped, 64,
              16));
        },
        "incompatible host/device alias alignment was accepted");
    require(api->active_host_allocations == 0,
            "rejected alias alignment leaked mapped storage");
  }
}

void test_routed_plan_uses_only_activation_time_cuda_resources() {
  RoutedRuntimeFixture fixture;
  {
    auto runtime = fixture.activate();
    const auto activation = runtime->snapshot();
    const auto cuda_activation = fixture.platform->snapshot();
    const auto device_allocations = fixture.api->device_allocation_calls;
    const auto host_allocations = fixture.api->host_allocation_calls;
    const auto stream_creations = fixture.api->stream_create_calls;
    const auto event_creations = fixture.api->event_create_calls;

    require(activation.max_sessions == 2 && activation.active_sessions == 0 &&
                activation.reserved_session_bytes != 0 &&
                cuda_activation.active_device_allocations != 0 &&
                cuda_activation.active_host_allocations != 0 &&
                cuda_activation.active_streams == activation.max_sessions &&
                cuda_activation.active_events == activation.max_sessions,
            "activation did not preallocate bounded CUDA session resources");

    {
      auto session = runtime->open_session();
      put_input(session, 7);
      {
        HeapBan no_online_heap;
        session.run(1);
      }
      require(get_output(session) == 8 && session.snapshot().position == 1 &&
                  !session.snapshot().poisoned &&
                  fixture.store->active_leases() == 0,
              "Resident->Router->routed->Resident execution differs");

      {
        HeapBan no_reset_heap;
        session.reset();
      }
      put_input(session, 7);
      {
        HeapBan no_online_heap;
        session.run(1);
      }
      require(get_output(session) == 8 && session.snapshot().position == 1,
              "warm routed execution after reset differs");
    }

    for (std::size_t iteration = 0; iteration < 1000; ++iteration) {
      HeapBan no_session_heap;
      auto session = runtime->open_session();
      session.reset();
    }

    const auto stable = fixture.platform->snapshot();
    require(fixture.api->device_allocation_calls == device_allocations &&
                fixture.api->host_allocation_calls == host_allocations &&
                fixture.api->stream_create_calls == stream_creations &&
                fixture.api->event_create_calls == event_creations &&
                stable.active_device_allocations ==
                    cuda_activation.active_device_allocations &&
                stable.active_host_allocations ==
                    cuda_activation.active_host_allocations &&
                stable.active_device_bytes ==
                    cuda_activation.active_device_bytes &&
                stable.active_host_bytes == cuda_activation.active_host_bytes &&
                stable.active_streams == cuda_activation.active_streams &&
                stable.active_events == cuda_activation.active_events &&
                fixture.store->active_leases() == 0,
            "repeated session/reset lifecycle grew CUDA resources");
    require(fixture.store->acquisitions() == 2 &&
                fixture.store->launches() == 2 &&
                fixture.plugin.router_launches == 2 &&
                fixture.plugin.resident_launches == 4,
            "synthetic routed Plan launch accounting differs");
  }

  const auto retired = fixture.platform->snapshot();
  require(retired.active_device_allocations == 0 &&
              retired.active_host_allocations == 0 &&
              retired.active_device_bytes == 0 &&
              retired.active_host_bytes == 0 && retired.active_streams == 0 &&
              retired.active_events == 0 &&
              fixture.api->active_device_allocations == 0 &&
              fixture.api->active_host_allocations == 0 &&
              fixture.api->active_streams == 0 &&
              fixture.api->active_events == 0,
          "Runtime retirement leaked CUDA resources");
}

void wait_for_query(const FakeCudaApi& api, const std::size_t baseline) {
  constexpr std::size_t spin_limit = 1'000'000;
  for (std::size_t spin = 0; spin < spin_limit; ++spin) {
    if (api.queries.load(std::memory_order_acquire) > baseline) return;
    std::this_thread::yield();
  }
  throw std::runtime_error("synthetic CUDA run did not reach event wait");
}

void test_activation_and_event_failures_release_resources() {
  {
    RoutedRuntimeFixture fixture;
    fixture.api->fail_next = FakeOperation::event_create;
    require_runtime_error(
        [&] { static_cast<void>(fixture.activate()); },
        candidate::ModelRuntimeErrorCode::resource_exhausted,
        "event creation failure used the wrong Runtime error");
    const auto state = fixture.platform->snapshot();
    require(state.active_device_allocations == 0 &&
                state.active_host_allocations == 0 &&
                state.active_streams == 0 && state.active_events == 0 &&
                fixture.api->active_device_allocations == 0 &&
                fixture.api->active_host_allocations == 0 &&
                fixture.api->active_streams == 0 &&
                fixture.api->active_events == 0,
            "partial Runtime activation leaked CUDA resources");
  }

  {
    RoutedRuntimeFixture fixture;
    auto runtime = fixture.activate();
    const auto cuda_activation = fixture.platform->snapshot();
    fixture.api->fail_next = FakeOperation::event_record;
    require_runtime_error(
        [&] { static_cast<void>(runtime->open_session()); },
        candidate::ModelRuntimeErrorCode::launch_failure,
        "session initialization failure used the wrong Runtime error");
    require(runtime->snapshot().active_sessions == 0 &&
                fixture.store->active_leases() == 0,
            "failed session initialization was published");
    {
      auto recovered = runtime->open_session();
      require(runtime->snapshot().active_sessions == 1,
              "failed session slot could not be reused");
    }
    const auto stable = fixture.platform->snapshot();
    require(stable.active_device_allocations ==
                    cuda_activation.active_device_allocations &&
                stable.active_host_allocations ==
                    cuda_activation.active_host_allocations &&
                stable.active_streams == cuda_activation.active_streams &&
                stable.active_events == cuda_activation.active_events,
            "failed session initialization grew CUDA resources");
  }

  RoutedRuntimeFixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  const auto activation = fixture.platform->snapshot();
  const auto device_allocations = fixture.api->device_allocation_calls;
  const auto host_allocations = fixture.api->host_allocation_calls;
  const auto stream_creations = fixture.api->stream_create_calls;
  const auto event_creations = fixture.api->event_create_calls;

  for (std::size_t iteration = 0; iteration < 1000; ++iteration) {
    put_input(session, 9);
    fixture.api->query_result = {cuda::CudaCallKind::failure,
                                 "injected event failure"};
    require_runtime_error(
        [&] { session.run(1); },
        candidate::ModelRuntimeErrorCode::launch_failure,
        "event query failure used the wrong Runtime error");
    require(session.snapshot().poisoned &&
                fixture.store->active_leases() == 0,
            "event failure did not poison and release the session");
    fixture.api->query_result = {};
    session.reset();
  }

  const auto stable = fixture.platform->snapshot();
  require(runtime->snapshot().failed_steps == 1000 &&
              fixture.api->device_allocation_calls == device_allocations &&
              fixture.api->host_allocation_calls == host_allocations &&
              fixture.api->stream_create_calls == stream_creations &&
              fixture.api->event_create_calls == event_creations &&
              stable.active_device_allocations ==
                  activation.active_device_allocations &&
              stable.active_host_allocations ==
                  activation.active_host_allocations &&
              stable.active_device_bytes == activation.active_device_bytes &&
              stable.active_host_bytes == activation.active_host_bytes &&
              stable.active_streams == activation.active_streams &&
              stable.active_events == activation.active_events,
          "failure/reset cycle grew CUDA resources");
}

void test_cancellation_and_shutdown_fail_closed() {
  {
    RoutedRuntimeFixture fixture;
    auto runtime = fixture.activate();
    auto session = runtime->open_session();
    put_input(session, 3);
    fixture.api->hold_queries.store(true, std::memory_order_release);
    const auto baseline = fixture.api->queries.load(std::memory_order_acquire);
    std::exception_ptr result;
    std::thread runner([&] {
      try {
        session.run(1);
      } catch (...) {
        result = std::current_exception();
      }
    });
    wait_for_query(*fixture.api, baseline);
    session.cancel();
    runner.join();
    fixture.api->hold_queries.store(false, std::memory_order_release);
    require(result != nullptr, "cancelled CUDA run returned success");
    try {
      std::rethrow_exception(result);
    } catch (const candidate::ModelRuntimeError& error) {
      require(error.code() == candidate::ModelRuntimeErrorCode::cancelled,
              "cancelled CUDA run returned the wrong error");
    }
    require(runtime->snapshot().failed_steps == 1 &&
                runtime->snapshot().cancellations == 1 &&
                session.snapshot().poisoned &&
                fixture.store->active_leases() == 0,
            "cancelled CUDA run retained work or used wrong metrics");
    session.reset();
    put_input(session, 3);
    session.run(1);
    require(get_output(session) == 4,
            "cancelled CUDA session did not recover after reset");
  }

  {
    RoutedRuntimeFixture fixture;
    auto runtime = fixture.activate();
    auto session = runtime->open_session();
    put_input(session, 3);
    fixture.api->hold_queries.store(true, std::memory_order_release);
    const auto baseline = fixture.api->queries.load(std::memory_order_acquire);
    std::exception_ptr result;
    std::thread runner([&] {
      try {
        session.run(1);
      } catch (...) {
        result = std::current_exception();
      }
    });
    wait_for_query(*fixture.api, baseline);
    runtime->shutdown();
    runner.join();
    require(result != nullptr, "shutdown CUDA run returned success");
    try {
      std::rethrow_exception(result);
    } catch (const candidate::ModelRuntimeError& error) {
      require(error.code() == candidate::ModelRuntimeErrorCode::shutting_down,
              "Runtime shutdown lost precedence over cancellation");
    }
    require(runtime->snapshot().failed_steps == 1 &&
                runtime->snapshot().cancellations == 0 &&
                session.snapshot().poisoned &&
                fixture.store->active_leases() == 0,
            "shutdown CUDA run retained work or used wrong metrics");
    require_runtime_error(
        [&] { session.reset(); },
        candidate::ModelRuntimeErrorCode::shutting_down,
        "shutdown Runtime accepted a session reset");
    require_runtime_error(
        [&] { static_cast<void>(runtime->open_session()); },
        candidate::ModelRuntimeErrorCode::shutting_down,
        "shutdown Runtime accepted a new session");
  }
}

void test_quiesce_failure_terminates_instead_of_releasing_live_storage() {
#if defined(__unix__)
  const auto child = ::fork();
  require(child >= 0, "fork failed for CUDA fail-closed death test");
  if (child == 0) {
    std::set_terminate([] { ::_exit(86); });
    auto api = std::make_shared<FakeCudaApi>();
    cuda::CudaExecutionPlatform platform(api);
    const auto stream = platform.create_stream();
    api->fail_next = FakeOperation::stream_synchronize;
    platform.quiesce(stream);
    ::_exit(EXIT_SUCCESS);
  }
  int status = 0;
  require(::waitpid(child, &status, 0) == child,
          "waitpid failed for CUDA fail-closed death test");
  require(WIFEXITED(status) && WEXITSTATUS(status) == 86,
          "CUDA synchronization failure did not terminate fail closed");
#endif
}

}  // namespace

int main() {
  try {
    test_overaligned_device_allocation_is_owned_by_the_adapter();
    test_overaligned_host_mapping_preserves_both_views();
    test_stream_event_and_async_zero_lifecycle();
    test_cuda_failures_are_translated_and_rolled_back();
    test_routed_plan_uses_only_activation_time_cuda_resources();
    test_activation_and_event_failures_release_resources();
    test_cancellation_and_shutdown_fail_closed();
    test_quiesce_failure_terminates_instead_of_releasing_live_storage();
    std::cout << "mirage_cuda_execution_platform_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_cuda_execution_platform_test: FAIL: " << error.what()
              << '\n';
    return EXIT_FAILURE;
  }
}
