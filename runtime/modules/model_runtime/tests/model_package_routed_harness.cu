#include "model_package_loader.hpp"
#include "package_runtime_adapter.hpp"
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#if defined(MIRAGE_EXPERIMENT_POOL_POST_CREATE)
#include "pool_post_create_audit.hpp"
#endif

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace {
namespace mr = mirage::model_runtime_candidate;
namespace mc = mr::cuda;

// External libc observation only. The declared first fixture uses direct-pread;
// the wrapper neither mocks the Reader nor covers io_uring submissions.
struct FileIdentity {
  std::uint64_t device{0}, inode{0}, size{0};
  bool valid{false};
};
struct DirectRead {
  int fd{-1};
  off_t offset{0};
  std::size_t bytes{0};
  FileIdentity identity{};
};
struct DirectReadAttempt {
  int fd{-1}, fd_flags{0}, error_number{0};
  off_t offset{0};
  std::size_t requested_bytes{0};
  ssize_t result_bytes{0};
  FileIdentity identity{};
};
std::atomic_bool observe_reads{false};
std::atomic_size_t read_count{0}, read_bytes{0}, attempt_count{0};
std::array<DirectRead, 32> reads{};
std::array<DirectReadAttempt, 32> attempts{};

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
FileIdentity fd_identity(int fd) noexcept {
  struct stat value {};
  if (::fstat(fd, &value) != 0 || !S_ISREG(value.st_mode) || value.st_size < 0) return {};
  return {static_cast<std::uint64_t>(value.st_dev), static_cast<std::uint64_t>(value.st_ino),
          static_cast<std::uint64_t>(value.st_size), true};
}
FileIdentity opened_identity(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  require(fd >= 0, "cannot open controlled replacement fixture file");
  const auto identity = fd_identity(fd);
  const auto close_result = ::close(fd);
  require(identity.valid && close_result == 0, "controlled replacement fixture file is not regular");
  return identity;
}
bool same_file(const FileIdentity& lhs, const FileIdentity& rhs) noexcept {
  return lhs.valid && rhs.valid && lhs.device == rhs.device && lhs.inode == rhs.inode && lhs.size == rhs.size;
}
nlohmann::json identity_json(const FileIdentity& identity) {
  require(identity.valid, "actual direct read FD identity is unavailable");
  return {{"device", identity.device}, {"inode", identity.inode}, {"size", identity.size}};
}
void cuda_require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) throw std::runtime_error(
      std::string(operation) + ": " + cudaGetErrorString(status));
}
bool text(const char* actual, std::string_view expected) noexcept {
  return actual && std::string_view(actual) == expected;
}
bool vector(const mirage::RuntimeTensorDescriptorV1& value,
            mirage::ScalarType dtype, std::int64_t elements) noexcept {
  return value.dtype == dtype && value.rank == 1 && value.shape[0] == elements &&
         value.element_strides[0] == 1 && value.bytes == static_cast<std::size_t>(elements) * 4;
}
bool scalar_route(const mirage::RuntimeTensorDescriptorV1& value,
                  mirage::ScalarType dtype) noexcept {
  return value.dtype == dtype && value.rank == 2 && value.shape[0] == 1 && value.shape[1] == 1 &&
         value.element_strides[0] == 1 && value.element_strides[1] == 1 && value.bytes == 4;
}

struct Trace {
  std::uint32_t expert_id{0};
  std::size_t page{0};
  std::uint64_t generation{0}, position{0};
  std::uintptr_t address{0};
  std::uint64_t session_id{0};
  std::uintptr_t stream{0}, workspace{0}, hidden_input{0}, routed_output{0};
};
struct Counters {
  mutable std::size_t resident_created{0}, resident_destroyed{0}, routed_created{0}, routed_destroyed{0};
  mutable std::size_t router_launches{0}, routed_launches{0};
  mutable std::array<Trace, 96> traces{};
};

bool validate_resident(const mirage::ResidentNodeDescriptorV1* node, const char**) noexcept {
  using Type = mirage::ScalarType;
  if (!node || !text(node->kernel_id, "fixture.cuda.resident") || !text(node->target_sm, "sm_121") ||
      !node->inputs || !node->outputs || node->input_count != 1 || node->workspace_bytes != 64 ||
      node->workspace_alignment != 64) return false;
  if (text(node->operation_id, "fixture.operation.prepare")) {
    return node->output_count == 1 && vector(node->inputs[0], Type::int32, 1) &&
        vector(node->outputs[0], Type::int32, 2) && node->mutable_state_count == 1 && node->mutable_state &&
        vector(node->mutable_state[0], Type::int32, 1) && node->resident_operand_count == 1 && node->resident_operands &&
        text(node->resident_operands[0].view_id, "bias") && node->resident_operands[0].offset == 64 &&
        node->resident_operands[0].bytes == 4 && node->resident_operands[0].dtype == Type::int32 &&
        node->resident_operands[0].rank == 1 && node->resident_operands[0].shape[0] == 1 &&
        node->resident_operands[0].element_strides[0] == 1;
  }
  if (node->mutable_state_count || node->resident_operand_count || !vector(node->inputs[0], Type::int32, 2)) return false;
  if (text(node->operation_id, "fixture.operation.router")) {
    return node->output_count == 2 && scalar_route(node->outputs[0], Type::int32) &&
           scalar_route(node->outputs[1], Type::fp32);
  }
  if (text(node->operation_id, "fixture.operation.logits")) {
    return node->output_count == 1 && vector(node->outputs[0], Type::int32, 2);
  }
  return text(node->operation_id, "fixture.operation.argmax") && node->output_count == 1 &&
         vector(node->outputs[0], Type::int32, 1);
}

__global__ void prepare(const std::int32_t* token, const std::int32_t* bias,
                        std::int32_t* state, std::int32_t* hidden) {
  hidden[0] = token[0] + bias[0];
  hidden[1] = hidden[0] + state[0];
  ++state[0];
}
__global__ void router(const std::int32_t* hidden, std::int32_t* ids, float* weights) {
  ids[0] = hidden[0] % 2;
  weights[0] = 1.0F;
}
__global__ void expert(const std::int32_t* hidden, const std::int32_t* weight,
                       const float* route_weight, std::int32_t* output) {
  const auto i = threadIdx.x;
  if (i < 2) output[i] = static_cast<std::int32_t>(static_cast<float>(hidden[i] * weight[i]) * route_weight[0]);
}
__global__ void logits(const std::int32_t* hidden, std::int32_t* output) {
  if (threadIdx.x < 2) output[threadIdx.x] = hidden[threadIdx.x];
}
__global__ void argmax(const std::int32_t* values, std::int32_t* output) {
  output[0] = values[1] > values[0] ? 1 : 0;
}

void* create_resident(const void* owner, const mirage::ResidentNodeDescriptorV1* const* nodes,
                      std::size_t count, const char** reason) noexcept {
  if (!owner || !nodes || count != 4) return nullptr;
  for (std::size_t i = 0; i < count; ++i) if (!validate_resident(nodes[i], reason)) return nullptr;
  const auto* counters = static_cast<const Counters*>(owner);
  ++counters->resident_created;
  return const_cast<Counters*>(counters);
}
void destroy_resident(void* context) noexcept {
  if (context) ++static_cast<const Counters*>(context)->resident_destroyed;
}
std::int32_t launch_resident(void* context, const mirage::ResidentLaunchV1* request) noexcept {
  using Status = mirage::KernelStatusV1;
  if (!context || !request || request->tokens != 1 || !request->inputs || !request->outputs ||
      !validate_resident(request->descriptor, nullptr) || !request->workspace || !request->stream)
    return static_cast<std::int32_t>(Status::invalid_launch);
  const auto stream = static_cast<cudaStream_t>(request->stream);
  const auto* input = static_cast<const std::int32_t*>(request->inputs[0]);
  auto* output = static_cast<std::int32_t*>(request->outputs[0]);
  if (text(request->descriptor->operation_id, "fixture.operation.prepare")) {
    if (!request->resident_operands || !request->mutable_state) return static_cast<std::int32_t>(Status::invalid_launch);
    prepare<<<1, 1, 0, stream>>>(input, static_cast<const std::int32_t*>(request->resident_operands[0]),
                                static_cast<std::int32_t*>(request->mutable_state[0]), output);
  } else if (text(request->descriptor->operation_id, "fixture.operation.router")) {
    ++static_cast<const Counters*>(context)->router_launches;
    router<<<1, 1, 0, stream>>>(input, output, static_cast<float*>(request->outputs[1]));
  } else if (text(request->descriptor->operation_id, "fixture.operation.logits")) {
    logits<<<1, 2, 0, stream>>>(input, output);
  } else {
    argmax<<<1, 1, 0, stream>>>(input, output);
  }
  return static_cast<std::int32_t>(cudaGetLastError() == cudaSuccess ? Status::success : Status::launch_failure);
}

bool validate_package(const mirage::PackageKernelDescriptor* package, const char**) noexcept {
  if (!package || !text(package->kernel_id, "fixture.cuda.routed") || !text(package->target_sm, "sm_121") ||
      !text(package->quantization_id, "fixture.int32.block") || package->slot_bytes != 4096 ||
      package->block_alignment != 4096 || package->workspace_bytes_per_token != 64 ||
      package->workspace_max_tokens != 1 || package->view_count != 1 || !package->views) return false;
  const auto& weight = package->views[0];
  return text(weight.role, "weight") && weight.offset == 0 && weight.bytes == 8 &&
         weight.dtype == mirage::ScalarType::int32 && weight.rank == 1 &&
         weight.shape[0] == 2 && weight.element_strides[0] == 1;
}
void* create_routed(const void* owner, const mirage::PackageKernelDescriptor* package, const char** reason) noexcept {
  if (!owner || !validate_package(package, reason)) return nullptr;
  const auto* counters = static_cast<const Counters*>(owner);
  ++counters->routed_created;
  return const_cast<Counters*>(counters);
}
void destroy_routed(void* context) noexcept {
  if (context) ++static_cast<const Counters*>(context)->routed_destroyed;
}
bool validate_routed(void* context, const mirage::ResidentNodeDescriptorV1* node,
                     const mirage::RoutedDomainDescriptorV1* domain, const char**) noexcept {
  using Type = mirage::ScalarType;
  return context && node && domain && text(node->kernel_id, "fixture.cuda.routed") &&
      text(node->operation_id, "fixture.operation.experts") && text(node->target_sm, "sm_121") &&
      node->input_count == 3 && node->inputs && node->output_count == 1 && node->outputs &&
      !node->mutable_state_count && !node->resident_operand_count && node->workspace_bytes == 64 &&
      node->workspace_alignment == 64 && vector(node->inputs[0], Type::int32, 2) &&
      scalar_route(node->inputs[1], Type::int32) && scalar_route(node->inputs[2], Type::fp32) &&
      vector(node->outputs[0], Type::int32, 2) && domain->layer_id == 7 && domain->expert_id_start == 0 &&
      domain->expert_count == 2 && domain->top_k == 1;
}
std::int32_t launch_routed(void* context, const mirage::RoutedExpertLaunchV1* request) noexcept {
  using Status = mirage::KernelStatusV1;
  if (!context || !request || !validate_routed(context, request->descriptor, request->domain, nullptr) ||
      request->tokens != 1 || request->route_count != 1 || !request->routes || !request->inputs ||
      !request->outputs || !request->workspace || request->workspace_bytes != 64 || !request->stream)
    return static_cast<std::int32_t>(Status::invalid_launch);
  const auto& route = request->routes[0];
  auto* counters = static_cast<const Counters*>(context);
  if (route.layer_id != 7 || route.expert_id > 1 || !route.device_block || route.block_bytes != 4096 ||
      !route.expected_generation || reinterpret_cast<std::uintptr_t>(route.device_block) % 4096 ||
      counters->routed_launches >= counters->traces.size()) return static_cast<std::int32_t>(Status::invalid_launch);
  counters->traces[counters->routed_launches++] = {
      route.expert_id, route.page_index, route.expected_generation, request->position,
      reinterpret_cast<std::uintptr_t>(route.device_block), request->session_id,
      reinterpret_cast<std::uintptr_t>(request->stream), reinterpret_cast<std::uintptr_t>(request->workspace),
      reinterpret_cast<std::uintptr_t>(request->inputs[0]), reinterpret_cast<std::uintptr_t>(request->outputs[0])};
  expert<<<1, 2, 0, static_cast<cudaStream_t>(request->stream)>>>(
      static_cast<const std::int32_t*>(request->inputs[0]), static_cast<const std::int32_t*>(route.device_block),
      static_cast<const float*>(request->inputs[2]), static_cast<std::int32_t*>(request->outputs[0]));
  return static_cast<std::int32_t>(cudaGetLastError() == cudaSuccess ? Status::success : Status::launch_failure);
}

int open_fds() {
  int count = 0;
  for (int fd = 0; fd < 4096; ++fd) if (::fcntl(fd, F_GETFD) >= 0) ++count;
  return count;
}
bool retired(const mc::CudaExecutionPlatformSnapshot& state) noexcept {
  return state.active_device_allocations == 0 && state.active_host_allocations == 0 &&
         state.active_device_bytes == 0 && state.active_host_bytes == 0 &&
         state.active_streams == 0 && state.active_events == 0;
}
bool same_resources(const mc::CudaExecutionPlatformSnapshot& lhs,
                    const mc::CudaExecutionPlatformSnapshot& rhs) noexcept {
  return lhs.active_device_allocations == rhs.active_device_allocations &&
         lhs.active_host_allocations == rhs.active_host_allocations &&
         lhs.active_device_bytes == rhs.active_device_bytes && lhs.active_host_bytes == rhs.active_host_bytes &&
         lhs.active_streams == rhs.active_streams && lhs.active_events == rhs.active_events;
}
nlohmann::json platform_json(const mc::CudaExecutionPlatformSnapshot& state) {
  return {{"active_device_allocations", state.active_device_allocations},
          {"active_host_allocations", state.active_host_allocations},
          {"active_device_bytes", state.active_device_bytes}, {"active_host_bytes", state.active_host_bytes},
          {"active_streams", state.active_streams}, {"active_events", state.active_events}};
}
void warm_platform(mc::CudaExecutionPlatform& platform) {
  const auto device = platform.allocate(mr::MemoryKind::device, 4, 4);
  const auto mapped = platform.allocate(mr::MemoryKind::host_mapped, 4, 4);
  const auto stream = platform.create_stream();
  const auto event = platform.create_event();
  platform.zero(device.device, 4, stream);
  platform.zero(mapped.device, 4, stream);
  platform.record(event, stream);
  std::atomic_bool cancelled{false};
  require(platform.wait(event, cancelled) == mr::WaitResult::complete, "CUDA warmup wait failed");
  platform.destroy_event(event);
  platform.destroy_stream(stream);
  platform.release(mapped);
  platform.release(device);
}

// Separate admission-only instrumentation. The five execution modes above
// keep their original Plugin implementations and observation schemas.
constexpr std::array<const char*, 2> two_pool_ids{
    "fixture.cuda.routed", "fixture.cuda.routed.second"};
constexpr const char* create2_reason = "fixture second Pool create failure";
constexpr const char* factory2_reason = "fixture second Pool factory exception";

// The negative changes only the returned contract. It still owns the actual
// admitted Pool and delegates every operation; no fake Plugin is admitted.
class ChangedContractStore final : public mr::ExpertStorePort {
 public:
  explicit ChangedContractStore(std::shared_ptr<mr::ExpertStorePort> actual) : actual_(std::move(actual)) {}
  mr::ExpertStoreContract contract() const noexcept override {
    auto result = actual_->contract();
    result.block_bytes = 0;
    return result;
  }
  void validate_routed_node(const mirage::ResidentNodeDescriptorV1& node,
                            const mirage::RoutedDomainDescriptorV1& domain) const override {
    actual_->validate_routed_node(node, domain);
  }
  void dispatch_routed(std::size_t slot, const mr::RoutedDispatch& request,
                       const std::atomic_bool& cancelled) override {
    actual_->dispatch_routed(slot, request, cancelled);
  }
  void release(std::size_t slot) noexcept override { actual_->release(slot); }
  void shutdown() noexcept override { actual_->shutdown(); }
 private:
  std::shared_ptr<mr::ExpertStorePort> actual_;
};

struct TwoPoolAdmission;
struct TwoPoolContext {
  TwoPoolAdmission* owner{nullptr};
  std::size_t ordinal{0};
  bool live{false};
};
struct TwoPoolCreate {
  nlohmann::json package;
  int fd_count{-1};
  mc::CudaExecutionPlatformSnapshot platform{};
  std::size_t live_before{0};
  bool first_alive{false}, returned_context{false};
};
struct TwoPoolAdmission {
  Counters calls;
  std::shared_ptr<mc::CudaExecutionPlatform> platform;
  std::array<TwoPoolContext, 2> contexts{};
  std::array<TwoPoolCreate, 2> creates{};
  std::array<std::size_t, 2> destroys{};
  std::size_t create_calls{0}, contexts_created{0};
  bool fail_second{false}, injected{false}, unexpected_callback{false};
#if defined(MIRAGE_EXPERIMENT_POOL_POST_CREATE)
  std::unique_ptr<mirage::experiments::pool_post_create::Audit> post_create;
#endif
  std::size_t live_contexts() const noexcept {
    return static_cast<std::size_t>(contexts[0].live) + static_cast<std::size_t>(contexts[1].live);
  }
};

bool validate_two_pool_package(const mirage::PackageKernelDescriptor* package, const char** reason) noexcept {
  if (!package || (!text(package->kernel_id, two_pool_ids[0]) && !text(package->kernel_id, two_pool_ids[1])))
    return false;
  // Both private IDs intentionally describe the same frozen integer layout.
  // Validate a local alias, never rewrite a Catalog, Package, or caller view.
  auto alias = *package;
  alias.kernel_id = two_pool_ids[0];
  return validate_package(&alias, reason);
}
nlohmann::json observed_two_pool_package(const mirage::PackageKernelDescriptor& package) {
  const auto& view = package.views[0];
  return {{"kernel_id", package.kernel_id}, {"target_sm", package.target_sm},
      {"quantization_id", package.quantization_id}, {"slot_bytes", package.slot_bytes},
      {"block_alignment", package.block_alignment}, {"workspace_bytes_per_token", package.workspace_bytes_per_token},
      {"workspace_max_tokens", package.workspace_max_tokens},
      {"views", {{{"role", view.role}, {"offset", view.offset}, {"bytes", view.bytes},
          {"dtype", view.dtype == mirage::ScalarType::int32 ? "int32" : "unexpected"},
          {"shape", {view.shape[0]}}, {"element_strides", {view.element_strides[0]}}}}}};
}
void* create_two_pool_routed(const void* owner, const mirage::PackageKernelDescriptor* package,
                              const char** reason) noexcept {
  if (!owner) return nullptr;
  auto& state = *const_cast<TwoPoolAdmission*>(static_cast<const TwoPoolAdmission*>(owner));
  const auto index = state.create_calls++;
  if (index >= state.contexts.size() || !validate_two_pool_package(package, reason) ||
      !text(package->kernel_id, two_pool_ids[index]) || state.live_contexts() != index ||
      state.contexts[index].live) {
    state.unexpected_callback = true;
    if (reason) *reason = "fixture unexpected Pool create callback";
    return nullptr;
  }
  auto& observed = state.creates[index];
  try {
    // Snapshot the actual temporary descriptor while its views are valid.
    // No descriptor pointers survive the callback and no math is replaced.
    observed.package = observed_two_pool_package(*package);
    observed.fd_count = open_fds();
    observed.platform = state.platform->snapshot();
    observed.live_before = state.live_contexts();
    observed.first_alive = state.contexts[0].live;
  } catch (...) {
    state.unexpected_callback = true;
    if (reason) *reason = "fixture Pool create observation failed";
    return nullptr;
  }
  if (index == 1 && state.fail_second) {
    state.injected = true;
    if (reason) *reason = create2_reason;
    // RuntimeState already owns this Pool's raw host Arena and retained FD.
    // Returning null precedes HostRegister/Page Table allocation. A failed
    // callback owns no returned Context and must not receive destroy().
    return nullptr;
  }
  state.contexts[index] = {&state, index, true};
  observed.returned_context = true;
  ++state.contexts_created;
#if defined(MIRAGE_EXPERIMENT_POOL_POST_CREATE)
  if (state.post_create) state.post_create->pool_created(index, &state.contexts[index]);
#endif
  return &state.contexts[index];
}
void destroy_two_pool_routed(void* raw) noexcept {
  if (!raw) return;
  auto& context = *static_cast<TwoPoolContext*>(raw);
  auto& state = *context.owner;
  if (context.ordinal >= state.contexts.size() || &context != &state.contexts[context.ordinal] ||
      !context.live || state.destroys[context.ordinal] != 0) {
    state.unexpected_callback = true;
    return;
  }
#if defined(MIRAGE_EXPERIMENT_POOL_POST_CREATE)
  if (state.post_create) state.post_create->pool_destroyed(context.ordinal, raw);
#endif
  ++state.destroys[context.ordinal];
  context.live = false;
}
bool validate_two_pool_node(void* raw, const mirage::ResidentNodeDescriptorV1* node,
                            const mirage::RoutedDomainDescriptorV1* domain, const char** reason) noexcept {
  if (!raw || !node || !domain) return false;
  const auto& context = *static_cast<TwoPoolContext*>(raw);
  if (!context.live || context.ordinal >= two_pool_ids.size() ||
      !text(node->kernel_id, two_pool_ids[context.ordinal]) || domain->layer_id != 7 + context.ordinal)
    return false;
  auto node_alias = *node;
  auto domain_alias = *domain;
  node_alias.kernel_id = two_pool_ids[0];
  domain_alias.layer_id = 7;
  return validate_routed(&context.owner->calls, &node_alias, &domain_alias, reason);
}
std::int32_t two_pool_admission_launch_sentinel(void* raw, const mirage::RoutedExpertLaunchV1*) noexcept {
  if (raw) {
    auto& state = *static_cast<TwoPoolContext*>(raw)->owner;
    ++state.calls.routed_launches;
    state.unexpected_callback = true;
  }
  // No Session is opened. An unexpected execution request is a failure, not
  // a CPU/GPU numerical substitute for the admission-only experiment.
  return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
}
void* create_two_pool_resident(const void* owner, const mirage::ResidentNodeDescriptorV1* const* nodes,
                               std::size_t count, const char** reason) noexcept {
  constexpr std::array operations{"fixture.operation.prepare", "fixture.operation.router",
      "fixture.operation.router", "fixture.operation.logits", "fixture.operation.argmax"};
  if (!owner || !nodes || count != operations.size()) return nullptr;
  for (std::size_t i = 0; i < count; ++i)
    if (!validate_resident(nodes[i], reason) || !text(nodes[i]->operation_id, operations[i])) return nullptr;
  auto* counters = static_cast<const Counters*>(owner);
  ++counters->resident_created;
  return const_cast<Counters*>(counters);
}

int run_two_pool_admission(const char* activation, std::string_view mode) {
  auto state = std::make_shared<TwoPoolAdmission>();
  state->fail_second = mode == "two-pool-create2-failure";
  const bool factory_mode = mode.starts_with("two-pool-factory-");
  const bool factory_empty = mode == "two-pool-factory-empty";
  const bool factory_null = mode == "two-pool-factory-null";
  const bool factory_throw = mode == "two-pool-factory-throw";
  const bool factory_mismatch = mode == "two-pool-factory-mismatch";
  const bool factory_budget = mode == "two-pool-factory-budget";
  const bool factory_overflow = mode == "two-pool-factory-overflow";
  const bool factory_no_create = factory_empty || factory_budget || factory_overflow;
  const std::size_t factory_additional_bytes = factory_budget ? 2U * 1024U * 1024U :
      factory_overflow ? std::numeric_limits<std::size_t>::max() : 0;
  bool expect_failure = state->fail_second || factory_no_create || factory_null || factory_throw || factory_mismatch;
  std::size_t factory_calls = 0;
  std::array<std::weak_ptr<mr::ExpertStorePort>, 2> factory_stores;
  std::array<std::uintptr_t, 2> pool_addresses{};
  nlohmann::json factory_rows = nlohmann::json::array();
#if defined(MIRAGE_EXPERIMENT_POOL_POST_CREATE)
  const bool post_create_failure = mode == "two-pool-post-create-register";
  // The budget guard follows bound FD admission but precedes Resident memory
  // allocation and Pool create. Keep the two-created-Pools audit unchanged;
  // these early negatives use FD counts/platform snapshots and callback counts.
  const bool post_create = post_create_failure || mode == "two-pool-post-create-control" ||
                           (factory_mode && !factory_no_create);
  expect_failure = expect_failure || post_create_failure;
#endif
  int initial_fds = -1;
  try {
    cuda_require(cudaFree(nullptr), "initialize two-pool primary context");
    state->platform = std::make_shared<mc::CudaExecutionPlatform>(mc::make_cuda_runtime_api());
    warm_platform(*state->platform);
    initial_fds = open_fds();
#if defined(MIRAGE_EXPERIMENT_POOL_POST_CREATE)
    if (post_create) state->post_create =
        std::make_unique<mirage::experiments::pool_post_create::Audit>(
            factory_mode ? "two-pool-post-create-control" : mode);
#endif
    bool activation_returned = false, expected_failure = false;
    std::size_t live_after_admission = 0;
    nlohmann::json admission_snapshot, error_code, error_message;
    {
      mirage::KernelRegistry registry;
      const char* resident_id = "fixture.cuda.resident";
      std::shared_ptr<Counters> counters(state, &state->calls);
      registry.register_resident_plugin({mirage::kernel_plugin_abi_v1, "fixture.cuda.resident.plugin",
          &resident_id, 1, validate_resident, create_two_pool_resident, destroy_resident, launch_resident}, counters);
      registry.register_routed_expert_plugin({mirage::kernel_plugin_abi_v1, "fixture.cuda.two-pool.admission",
          two_pool_ids.data(), two_pool_ids.size(), validate_two_pool_package, create_two_pool_routed,
          destroy_two_pool_routed, validate_two_pool_node, two_pool_admission_launch_sentinel}, state);
      mr::ExpertStoreFactory factory;
      factory.additional_allocation_bytes = factory_additional_bytes;
      if (factory_mode && !factory_empty) {
        factory.activate = [&](std::unique_ptr<mirage::PackageRuntime> pool,
                               const mr::PlanSpec& plan, std::size_t index) -> std::shared_ptr<mr::ExpertStorePort> {
          require(index == factory_calls && index < 2 && pool && plan.max_sessions == 1 &&
                  plan.routed_domains.size() == 2 && plan.routed_domains[index].expert_pool == index &&
                  plan.routed_domains[index].layer_id == 7 + index && state->create_calls == index + 1 &&
                  state->contexts_created == index + 1 && state->live_contexts() == index + 1,
                  "factory did not receive the actual admitted Pool and Plan in order");
          const auto source = pool->contract();
          const auto snapshot = pool->snapshot();
          pool_addresses[index] = reinterpret_cast<std::uintptr_t>(pool.get());
          const bool first_alive = !factory_stores[0].expired();
          require(source.kernel_id == two_pool_ids[index] && source.supports_routed_launch &&
                  snapshot.packages == 1 && snapshot.open_files == 1 && snapshot.expert_pages == 2 &&
                  snapshot.arena_slots == 1 && snapshot.arena_slot_bytes == 4096 && snapshot.demand_slots == 1 &&
                  snapshot.ready_pages == 0 && snapshot.pinned_pages == 0 && snapshot.loading_pages == 0 &&
                  snapshot.acquisitions == 0 && snapshot.filesystem_reads == 0 && snapshot.activation_prewarm_reads == 0 &&
                  (index == 0 || (first_alive && pool_addresses[0] != pool_addresses[1])),
                  "factory received an aliased, warm, or incompatible actual Pool");
          ++factory_calls;
          factory_rows.push_back({{"pool_index", index}, {"pool_address", pool_addresses[index]},
              {"kernel_id", source.kernel_id}, {"plan_layer", plan.routed_domains[index].layer_id},
              {"first_store_alive", first_alive}, {"live_contexts", state->live_contexts()},
              {"packages", snapshot.packages}, {"open_files", snapshot.open_files},
              {"expert_pages", snapshot.expert_pages}, {"arena_slots", snapshot.arena_slots},
              {"arena_slot_bytes", snapshot.arena_slot_bytes}, {"fd_count", open_fds()},
              {"returned_store", false}});
          if (index == 1 && factory_null) return {};
          if (index == 1 && factory_throw) throw std::runtime_error(factory2_reason);
          std::shared_ptr<mr::ExpertStorePort> store =
              std::make_shared<mr::PackageRuntimeExpertStore>(std::move(pool), plan.max_sessions);
          require(!pool, "factory did not transfer unique Pool ownership");
          if (index == 1 && factory_mismatch) store = std::make_shared<ChangedContractStore>(std::move(store));
          factory_stores[index] = store;
          factory_rows.back()["returned_store"] = true;
          return store;
        };
      }
      observe_reads.store(true, std::memory_order_relaxed);
      try {
        // The actual shared Catalog/Plan/Binding/Resident/PackageRuntime path.
        // No FakeStore, changed metadata, or manual create() call is involved.
        auto runtime = mr::activate_model_package(activation, registry, state->platform,
                                                  factory_mode ? &factory : nullptr);
        activation_returned = true;
        const auto snapshot = runtime->snapshot();
        admission_snapshot = {{"max_sessions", snapshot.max_sessions}, {"active_sessions", snapshot.active_sessions},
            {"successful_steps", snapshot.successful_steps}, {"failed_steps", snapshot.failed_steps},
            {"cancellations", snapshot.cancellations}};
        live_after_admission = state->live_contexts();
        runtime.reset();
      } catch (const mr::ModelRuntimeError& error) {
        if (factory_mode) {
          const auto* expected = factory_budget ? "known Model Package allocations exceed ceiling" : factory_overflow ?
              "Model Package allocation overflows" : factory_empty ? "Expert store factory is empty" : factory_null ?
              "Expert store factory returned no store" : "Expert store factory changed the admitted pool contract";
          require((factory_no_create || factory_null || factory_mismatch) &&
                  factory_calls == (factory_no_create ? 0U : 2U) &&
                  error.code() == mr::ModelRuntimeErrorCode::invalid_plan && std::string_view(error.what()) == expected,
                  "factory rejection differs from the selected callback failure");
          error_code = "invalid_plan";
        } else
#if defined(MIRAGE_EXPERIMENT_POOL_POST_CREATE)
        if (state->post_create) {
          require(post_create_failure && state->post_create->injected() && state->create_calls == 2 &&
                  state->contexts_created == 2 && state->creates[1].first_alive &&
                  state->creates[1].returned_context && !state->unexpected_callback &&
                  error.code() == mr::ModelRuntimeErrorCode::resource_exhausted &&
                  std::string(error.what()) == std::string("cudaHostRegister Arena: ") +
                      cudaGetErrorString(cudaErrorMemoryAllocation),
                  "two-pool rejection differs from the actual post-create CUDA failure");
          error_code = "resource_exhausted";
        } else
#endif
        {
          require(state->fail_second && state->injected && state->create_calls == 2 &&
                  state->creates[1].first_alive && !state->unexpected_callback &&
                  error.code() == mr::ModelRuntimeErrorCode::unsupported_plugin &&
                  std::string(error.what()) == std::string("Routed Expert Plugin activation failed: ") + create2_reason,
                  "two-pool admission rejected outside the actual second create failure");
          error_code = "unsupported_plugin";
        }
        expected_failure = true;
        error_message = error.what();
        live_after_admission = state->live_contexts();
      } catch (const std::runtime_error& error) {
        require(factory_throw && factory_calls == 2 && std::string_view(error.what()) == factory2_reason,
                "factory exception was not the selected second callback failure");
        expected_failure = true;
        error_code = "callback_exception";
        error_message = error.what();
        live_after_admission = state->live_contexts();
      }
      observe_reads.store(false, std::memory_order_relaxed);
    }
    const auto retired_platform = state->platform->snapshot();
    const auto retired_fds = open_fds();
    require(retired(retired_platform) && retired_fds == initial_fds && state->live_contexts() == 0 &&
            state->calls.resident_created == state->calls.resident_destroyed,
            "PARTIAL ACTIVATION RESOURCE LEAK");
    require(!state->unexpected_callback && state->create_calls == (factory_no_create ? 0U : 2U) &&
            state->contexts_created == (factory_no_create ? 0U : state->fail_second ? 1U : 2U) &&
            state->destroys[0] == (factory_no_create ? 0U : 1U) &&
            state->destroys[1] == (factory_no_create || state->fail_second ? 0U : 1U) &&
            activation_returned != expect_failure && expected_failure == expect_failure &&
            read_count.load() == 0 && read_bytes.load() == 0 && attempt_count.load() == 0 &&
            state->calls.router_launches == 0 && state->calls.routed_launches == 0,
            "two-pool admission lifecycle, injection, or no-execution contract differs");
    if (factory_mode) {
      require(factory_calls == (factory_no_create ? 0U : 2U) && factory_stores[0].expired() && factory_stores[1].expired() &&
              state->calls.resident_created == (expect_failure ? 0U : 1U),
              "factory did not release its adopted stores or failed after Resident creation");
    }
    nlohmann::json report{{"mode", std::string(mode)}, {"activation_returned", activation_returned},
        {"expected_create2_failure_observed", expected_failure}, {"error_code", error_code}, {"error_message", error_message},
        {"create_calls", state->create_calls}, {"contexts_created", state->contexts_created},
        {"destroy_counts", state->destroys}, {"live_contexts_after_admission", live_after_admission},
        {"live_contexts_final", state->live_contexts()}, {"unexpected_callback", state->unexpected_callback},
        {"resident_contexts", {state->calls.resident_created, state->calls.resident_destroyed}},
        {"router_launches", state->calls.router_launches}, {"routed_launches", state->calls.routed_launches},
        {"direct_read_attempts", attempt_count.load()}, {"direct_read_calls", read_count.load()}, {"direct_read_bytes", read_bytes.load()},
        {"initial_fd_count", initial_fds}, {"retired_fd_count", retired_fds}, {"fds_retired", retired_fds == initial_fds},
        {"retired_platform", platform_json(retired_platform)}, {"platform_resources_retired", retired(retired_platform)},
        {"admission_snapshot", admission_snapshot},
        {"scope", {{"admission_only", true}, {"model_session_opened", false}, {"official_target_numerics_qualified", false},
            {"platform_snapshot", "CudaExecutionPlatform-only"}, {"pool_allocator_ledger_exposed", false},
            {"second_pool_post_create_failure_cleanup_qualified", false}}}};
    if (factory_mode) {
      report["expected_create2_failure_observed"] = false;
      report["factory"] = {{"callbacks", factory_calls}, {"rows", factory_rows},
          {"stores_expired", {factory_stores[0].expired(), factory_stores[1].expired()}},
          {"expected_rejection_observed", expected_failure}, {"pool_reopened", false}};
      if (factory_budget || factory_overflow)
        report["factory"]["additional_allocation_bytes"] = factory_additional_bytes;
    }
    for (std::size_t i = 0; i < state->creates.size(); ++i) {
      const auto& observed = state->creates[i];
      report["creates"].push_back({{"attempt", i + 1}, {"package", observed.package},
          {"first_context_alive", observed.first_alive}, {"live_contexts_before", observed.live_before},
          {"returned_context", observed.returned_context}, {"fd_count", observed.fd_count},
          {"platform", platform_json(observed.platform)}});
    }
#if defined(MIRAGE_EXPERIMENT_POOL_POST_CREATE)
    if (state->post_create) {
      report["post_create_resources"] = state->post_create->finish();
      const auto& audit = report["post_create_resources"];
      require(audit.at("bounded_observation_healthy") == true &&
              audit.at("resources_retired") == true && audit.at("fd_baseline_restored") == true,
              "post-create observation is incomplete or actual owned resources were not retired");
      report["expected_create2_failure_observed"] = false;
      report["scope"]["pool_allocator_ledger_exposed"] = true;
      report["scope"]["second_pool_post_create_failure_cleanup_qualified"] = post_create_failure;
    }
#endif
    std::cout << "routed-package-two-pool=" << report.dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    observe_reads.store(false, std::memory_order_relaxed);
    std::cerr << error.what() << '\n';
    if ((state->platform && !retired(state->platform->snapshot())) || state->live_contexts() != 0 ||
        state->calls.resident_created != state->calls.resident_destroyed ||
        (initial_fds >= 0 && open_fds() != initial_fds)) {
      std::cerr << "PARTIAL ACTIVATION RESOURCE LEAK\n";
      return 3;
    }
    return 1;
  }
}
}  // namespace

extern "C" ssize_t __real_pread(int fd, void* buffer, std::size_t bytes, off_t offset);
extern "C" ssize_t __wrap_pread(int fd, void* buffer, std::size_t bytes, off_t offset) {
  const auto result = __real_pread(fd, buffer, bytes, offset);
  const auto saved_errno = errno;
  const auto flags = ::fcntl(fd, F_GETFL);
  if (observe_reads.load(std::memory_order_relaxed) && flags >= 0 && (flags & O_DIRECT)) {
    const auto identity = fd_identity(fd);
    const auto attempt = attempt_count.fetch_add(1, std::memory_order_relaxed);
    // errno is unspecified after a nonnegative syscall result. Do not report a
    // stale value from an earlier operation as this read's error.
    if (attempt < attempts.size()) attempts[attempt] = {
        fd, flags, result < 0 ? saved_errno : 0, offset, bytes, result, identity};
    if (result > 0) {
      const auto index = read_count.fetch_add(1, std::memory_order_relaxed);
      if (index < reads.size()) reads[index] = {fd, offset, static_cast<std::size_t>(result), identity};
      read_bytes.fetch_add(static_cast<std::size_t>(result), std::memory_order_relaxed);
    }
  }
  errno = saved_errno;
  return result;
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const auto mode = argc == 3 ? std::string_view(argv[2]) : std::string_view("baseline");
  if (mode == "two-pool-admission-control" || mode == "two-pool-create2-failure")
    return run_two_pool_admission(argv[1], mode);
#if defined(MIRAGE_EXPERIMENT_POOL_POST_CREATE)
  if (mode == "two-pool-post-create-control" || mode == "two-pool-post-create-register" ||
      mode == "two-pool-factory-empty" || mode == "two-pool-factory-null" ||
      mode == "two-pool-factory-budget" || mode == "two-pool-factory-overflow" ||
      mode == "two-pool-factory-throw" || mode == "two-pool-factory-mismatch" || mode == "two-pool-factory-adopt")
    return run_two_pool_admission(argv[1], mode);
#endif
  if (mode != "baseline" && mode != "retained-fd-replacement" && mode != "session-cycles" &&
      mode != "short-read-recovery" && mode != "two-live-sessions") return 2;
  const bool replace_path = mode == "retained-fd-replacement";
  const bool cycle_sessions = mode == "session-cycles";
  const bool short_read = mode == "short-read-recovery";
  const bool two_live = mode == "two-live-sessions";
  const std::size_t expected_steps = short_read ? 1 : cycle_sessions ? 96 : two_live ? 9 : 5;
  std::shared_ptr<mc::CudaExecutionPlatform> platform;
  auto counters = std::make_shared<Counters>();
  int before_fds = -1;
  try {
    cuda_require(cudaFree(nullptr), "initialize primary context");
    platform = std::make_shared<mc::CudaExecutionPlatform>(mc::make_cuda_runtime_api());
    warm_platform(*platform);
    before_fds = open_fds();
    mr::ModelSession session;
    std::array<std::array<std::int32_t, 3>, 96> outputs{};
    std::array<std::size_t, 96> cumulative_calls{}, cumulative_bytes{};
    std::uint64_t successful_steps = 0, failed_steps = 0;
    std::size_t resets = 0;
    FileIdentity original_pack{};
    nlohmann::json replacement_report, cycles_report, short_read_report, two_live_report;
    mc::CudaExecutionPlatformSnapshot short_read_platform{};
    int short_read_fds = -1;
    std::size_t short_read_reserved = 0;
    mc::CudaExecutionPlatformSnapshot two_live_platform{};
    int two_live_fds = -1;
    std::size_t two_live_reserved = 0, live_created = 0, live_closed = 0;
    const auto check_ports = [&] {
      require(session.input_count() == 1 && session.output_count() == 3 && session.input(0).bytes == 4 &&
              session.output(0).bytes == 8 && session.output(1).bytes == 8 && session.output(2).bytes == 4,
              "real Package Plan public ports differ");
    };
    const auto run_step = [&](std::int32_t token, std::size_t step) {
      require(step < outputs.size(), "output observation trace overflow");
      cuda_require(cudaMemcpy(session.input(0).device, &token, 4, cudaMemcpyHostToDevice), "copy actual token");
      session.run(1);
      cuda_require(cudaMemcpy(outputs[step].data(), session.output(0).device, 8, cudaMemcpyDeviceToHost), "read final hidden");
      std::array<std::int32_t, 2> actual_logits{};
      cuda_require(cudaMemcpy(actual_logits.data(), session.output(1).device, 8, cudaMemcpyDeviceToHost), "read logits");
      require(actual_logits[0] == outputs[step][0] && actual_logits[1] == outputs[step][1], "real logits node differs");
      cuda_require(cudaMemcpy(&outputs[step][2], session.output(2).device, 4, cudaMemcpyDeviceToHost), "read greedy token");
      cumulative_calls[step] = read_count.load(std::memory_order_relaxed);
      cumulative_bytes[step] = read_bytes.load(std::memory_order_relaxed);
    };
    {
      mirage::KernelRegistry registry;
      const char* resident_id = "fixture.cuda.resident";
      const char* expert_id = "fixture.cuda.routed";
      registry.register_resident_plugin({mirage::kernel_plugin_abi_v1, "fixture.cuda.resident.plugin",
          &resident_id, 1, validate_resident, create_resident, destroy_resident, launch_resident}, counters);
      registry.register_routed_expert_plugin({mirage::kernel_plugin_abi_v1, "fixture.cuda.routed.plugin",
          &expert_id, 1, validate_package, create_routed, destroy_routed, validate_routed, launch_routed}, counters);
      // These modes must account for every genuine Expert read, including any
      // accidental prewarm at admission, not only post-admission launches.
      if (replace_path || cycle_sessions || short_read || two_live) observe_reads.store(true, std::memory_order_relaxed);
      auto runtime = mr::activate_model_package(argv[1], registry, platform);
      if (cycle_sessions) {
        const auto active_platform = platform->snapshot();
        const auto active_fds = open_fds();
        const auto admission = runtime->snapshot();
        require(admission.active_sessions == 0 && admission.successful_steps == 0 && read_count.load() == 0,
                "session cycle fixture was not cold at admission");
        cycles_report = {{"initial_fd_count", before_fds}, {"activation_fd_count", active_fds},
            {"activation_platform", platform_json(active_platform)},
            {"activation_reserved_session_bytes", admission.reserved_session_bytes},
            {"cycles", nlohmann::json::array()}};
        std::size_t sessions_created = 0, sessions_closed = 0;
        for (std::size_t cycle = 0; cycle < 32; ++cycle) {
          session = runtime->open_session();
          ++sessions_created;
          check_ports();
          nlohmann::json row{{"cycle", cycle}, {"samples", nlohmann::json::array()}};
          const auto sample = [&](const char* stage) {
            const auto current_platform = platform->snapshot();
            const auto current_fds = open_fds();
            const auto current_runtime = runtime->snapshot();
            const auto current_session = session.snapshot();
            require(same_resources(active_platform, current_platform) && current_fds == active_fds,
                    "Session cycle changed the live Runtime resource baseline");
            row["samples"].push_back({{"stage", stage}, {"fd_count", current_fds},
                {"platform", platform_json(current_platform)}, {"active_sessions", current_runtime.active_sessions},
                {"successful_steps", current_runtime.successful_steps}, {"failed_steps", current_runtime.failed_steps},
                {"cancellations", current_runtime.cancellations}, {"session_position", current_session.position},
                {"session_reserved_bytes", current_session.reserved_bytes},
                {"session_cancelled", current_session.cancelled}, {"session_poisoned", current_session.poisoned},
                {"direct_read_calls", read_count.load()}, {"direct_read_bytes", read_bytes.load()}});
          };
          const std::int32_t token = cycle % 2 == 0 ? 1 : 2;
          sample("opened");
          run_step(token, cycle * 3);
          sample("run1");
          run_step(token, cycle * 3 + 1);
          sample("run2");
          session.reset();
          ++resets;
          sample("reset");
          run_step(token, cycle * 3 + 2);
          sample("run3");
          session = {};
          ++sessions_closed;
          sample("closed");
          cycles_report["cycles"].push_back(std::move(row));
        }
        require(read_count.load() == 32 && read_bytes.load() == 32 * 4096,
                "session cycles did not produce exactly 32 complete Expert Fault reads");
        cycles_report["sessions_created"] = sessions_created;
        cycles_report["sessions_closed"] = sessions_closed;
      } else if (two_live) {
        two_live_platform = platform->snapshot();
        two_live_fds = open_fds();
        const auto admission = runtime->snapshot();
        two_live_reserved = admission.reserved_session_bytes;
        require(admission.max_sessions == 2 && admission.active_sessions == 0 &&
                admission.successful_steps == 0 && admission.failed_steps == 0 &&
                read_count.load() == 0 && attempt_count.load() == 0,
                "two-live fixture must admit two cold preallocated Session slots");
        two_live_report = {{"samples", nlohmann::json::array()},
            {"maximum_live_sessions_observed", 0}, {"overlapping_gpu_execution_qualified", false},
            {"lease_counter_exposed", false}};
        mr::ModelSession other;
        const auto sample = [&](const char* stage) {
          const auto current_platform = platform->snapshot();
          const auto current_fds = open_fds();
          const auto current_runtime = runtime->snapshot();
          const auto a = session.snapshot(), b = other.snapshot();
          require(same_resources(two_live_platform, current_platform) && current_fds == two_live_fds,
                  "two live Sessions changed the preallocated Runtime resource baseline");
          if (current_runtime.active_sessions > two_live_report["maximum_live_sessions_observed"].get<std::size_t>())
            two_live_report["maximum_live_sessions_observed"] = current_runtime.active_sessions;
          two_live_report["samples"].push_back({{"stage", stage}, {"fd_count", current_fds},
              {"platform", platform_json(current_platform)}, {"max_sessions", current_runtime.max_sessions},
              {"active_sessions", current_runtime.active_sessions}, {"positions", {a.position, b.position}},
              {"reserved_bytes", {a.reserved_bytes, b.reserved_bytes}},
              {"cancelled", {a.cancelled, b.cancelled}}, {"poisoned", {a.poisoned, b.poisoned}},
              {"successful_steps", current_runtime.successful_steps}, {"failed_steps", current_runtime.failed_steps},
              {"cancellations", current_runtime.cancellations}, {"resets", resets},
              {"router_launches", counters->router_launches}, {"routed_launches", counters->routed_launches},
              {"direct_read_calls", read_count.load()}, {"direct_read_bytes", read_bytes.load()}});
        };
        session = runtime->open_session();
        ++live_created;
        sample("opened-a");
        other = runtime->open_session();
        ++live_created;
        sample("opened-b");
        require(session.snapshot().reserved_bytes > 0 &&
                session.snapshot().reserved_bytes == other.snapshot().reserved_bytes &&
                session.snapshot().reserved_bytes <= std::numeric_limits<std::size_t>::max() / 2 &&
                session.snapshot().reserved_bytes * 2 == two_live_reserved,
                "two live Sessions do not own distinct complete preallocations");
        two_live_report["reserved_bytes_per_session"] = session.snapshot().reserved_bytes;
        const auto ports_for = [](const mr::ModelSession& value) {
          require(value.input_count() == 1 && value.output_count() == 3 && value.input(0).bytes == 4 &&
                  value.output(0).bytes == 8 && value.output(1).bytes == 8 && value.output(2).bytes == 4,
                  "two-live Package public ports differ");
          return std::array{value.input(0), value.output(0), value.output(1), value.output(2)};
        };
        const auto a_ports = ports_for(session), b_ports = ports_for(other);
        for (const auto& a : a_ports) {
          const auto left = reinterpret_cast<std::uintptr_t>(a.device);
          require(left != 0 && a.bytes <= std::numeric_limits<std::uintptr_t>::max() - left,
                  "two-live A port has no valid physical range");
          for (const auto& b : b_ports) {
            const auto right = reinterpret_cast<std::uintptr_t>(b.device);
            require(right != 0 && b.bytes <= std::numeric_limits<std::uintptr_t>::max() - right &&
                    (left + a.bytes <= right || right + b.bytes <= left),
                    "two live Sessions alias public CUDA port storage");
          }
          two_live_report["ports"]["A"].push_back({{"device", left}, {"bytes", a.bytes}});
        }
        for (const auto& b : b_ports)
          two_live_report["ports"]["B"].push_back({{"device", reinterpret_cast<std::uintptr_t>(b.device)}, {"bytes", b.bytes}});
        const auto run_selected = [&](mr::ModelSession& selected, const char* tag,
                                      std::int32_t token, std::size_t step) {
          require(step < outputs.size() && counters->routed_launches == step,
                  "two-live output/launch trace is not consecutive");
          const auto position = selected.snapshot().position;
          cuda_require(cudaMemcpy(selected.input(0).device, &token, 4, cudaMemcpyHostToDevice), "copy two-live token");
          selected.run(1);
          cuda_require(cudaMemcpy(outputs[step].data(), selected.output(0).device, 8, cudaMemcpyDeviceToHost), "read two-live final hidden");
          std::array<std::int32_t, 2> actual_logits{};
          cuda_require(cudaMemcpy(actual_logits.data(), selected.output(1).device, 8, cudaMemcpyDeviceToHost), "read two-live logits");
          require(actual_logits[0] == outputs[step][0] && actual_logits[1] == outputs[step][1], "two-live real logits differ");
          cuda_require(cudaMemcpy(&outputs[step][2], selected.output(2).device, 4, cudaMemcpyDeviceToHost), "read two-live greedy token");
          require(counters->routed_launches == step + 1, "two-live step did not execute one routed launch");
          const auto& trace = counters->traces[step];
          require(trace.position == position && trace.session_id != 0 && trace.stream != 0 && trace.workspace != 0 &&
                  trace.hidden_input != 0 && trace.routed_output == reinterpret_cast<std::uintptr_t>(selected.output(0).device),
                  "two-live actual RoutedLaunch identity or ports differ");
          cumulative_calls[step] = read_count.load(std::memory_order_relaxed);
          cumulative_bytes[step] = read_bytes.load(std::memory_order_relaxed);
          two_live_report["step_sessions"].push_back(tag);
          two_live_report["step_tokens"].push_back(token);
          two_live_report["session_ids"].push_back(trace.session_id);
          two_live_report["streams"].push_back(trace.stream);
          two_live_report["workspaces"].push_back(trace.workspace);
          two_live_report["hidden_inputs"].push_back(trace.hidden_input);
          two_live_report["routed_outputs"].push_back(trace.routed_output);
        };
        // Both objects remain live through both independent resets. Calls are
        // intentionally sequential: this is not an overlapping-GPU claim.
        run_selected(session, "A", 1, 0); sample("step-a0");
        run_selected(other, "B", 2, 1); sample("step-b0");
        run_selected(session, "A", 1, 2); sample("step-a1");
        run_selected(other, "B", 2, 3); sample("step-b1");
        session.reset(); ++resets; sample("reset-a");
        run_selected(other, "B", 2, 4); sample("step-b2");
        run_selected(session, "A", 1, 5); sample("step-a0-after-reset");
        other.reset(); ++resets; sample("reset-b");
        run_selected(session, "A", 1, 6); sample("step-a1-after-peer-reset");
        run_selected(other, "B", 2, 7); sample("step-b0-after-reset");
        session = {}; ++live_closed; sample("closed-a");
        run_selected(other, "B", 2, 8); sample("step-b1-after-peer-close");
        require(read_count.load() == 2 && read_bytes.load() == 8192 && attempt_count.load() == 2,
                "two live Sessions did not retain exactly two real cold Expert reads");
        two_live_report["actual_read_attempts"] = attempt_count.load();
        // B now has position 2 and retains the true Runtime/Pool owners after
        // the ModelRuntime facade and Registry leave their ordinary scope.
        session = std::move(other);
      } else {
        session = runtime->open_session();
        check_ports();
      }
      if (short_read) {
        short_read_platform = platform->snapshot();
        short_read_fds = open_fds();
        const auto before = runtime->snapshot();
        short_read_reserved = before.reserved_session_bytes;
        const auto attempts_before = attempt_count.load();
        require(attempts_before == 0 && before.successful_steps == 0 && counters->routed_launches == 0,
                "short-read injection must precede prewarm/first Fault/launch");
        const auto manifest = std::filesystem::absolute(argv[1]);
        require(manifest.filename() == "activation.json", "short-read mode requires the controlled fixture manifest");
        const auto pack = manifest.parent_path() / "model/experts/node-a/experts.pack";
        const auto expected_identity = opened_identity(pack);
        const int fd = ::open(pack.c_str(), O_WRONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        require(fd >= 0, "cannot open the controlled short-read fixture pack");
        const auto old_identity = fd_identity(fd);
        // No throwing operation between this open and close: even a wrong
        // fixture must not leak the diagnostic writer FD.
        const bool valid_target = same_file(old_identity, expected_identity) && old_identity.size == 8192;
        int truncate_result = -1;
        std::size_t truncate_calls = 0;
        if (valid_target) {
          ++truncate_calls;
          truncate_result = ::ftruncate(fd, 4096);
        }
        const auto truncated_identity = fd_identity(fd);
        const auto close_result = ::close(fd);
        require(valid_target && truncate_result == 0 && close_result == 0 && truncated_identity.valid &&
                truncated_identity.device == old_identity.device && truncated_identity.inode == old_identity.inode &&
                truncated_identity.size == 4096, "controlled same-FD fixture truncation failed");
        short_read_report = {{"old_identity", identity_json(old_identity)},
            {"truncated_identity", identity_json(truncated_identity)}, {"truncate_calls", truncate_calls},
            {"direct_read_attempts_before_truncate", attempts_before},
            {"successful_steps_before_truncate", before.successful_steps},
            {"routed_launches_before_truncate", counters->routed_launches},
            {"samples", nlohmann::json::array()}};
        const auto sample = [&](const char* stage, const mr::ModelRuntimeError* error = nullptr) {
          const auto current_platform = platform->snapshot();
          const auto current_fds = open_fds();
          const auto current_runtime = runtime->snapshot();
          const auto current_session = session.snapshot();
          require(same_resources(short_read_platform, current_platform) && current_fds == short_read_fds,
                  "short-read recovery changed the live Runtime resource baseline");
          short_read_report["samples"].push_back({{"stage", stage}, {"fd_count", current_fds},
              {"platform", platform_json(current_platform)}, {"active_sessions", current_runtime.active_sessions},
              {"successful_steps", current_runtime.successful_steps}, {"failed_steps", current_runtime.failed_steps},
              {"cancellations", current_runtime.cancellations}, {"session_position", current_session.position},
              {"session_reserved_bytes", current_session.reserved_bytes},
              {"session_cancelled", current_session.cancelled}, {"session_poisoned", current_session.poisoned},
              {"router_launches", counters->router_launches}, {"routed_launches", counters->routed_launches},
              {"direct_read_attempts", attempt_count.load()}, {"direct_read_calls", read_count.load()},
              {"direct_read_bytes", read_bytes.load()},
              {"error_code", error ? nlohmann::json("io_failure") : nlohmann::json(nullptr)},
              {"error_message", error ? nlohmann::json(error->what()) : nlohmann::json(nullptr)}});
        };
        constexpr std::array<const char*, 2> failures{"failure1", "failure2"}, resets_after{"reset1", "reset2"};
        for (std::size_t attempt = 0; attempt < failures.size(); ++attempt) {
          bool rejected = false;
          try {
            run_step(2, 0);
          } catch (const mr::ModelRuntimeError& error) {
            require(error.code() == mr::ModelRuntimeErrorCode::io_failure &&
                    std::string_view(error.what()) == "Expert Fault read 0 failed: errno=0 returned=0 expected=4096",
                    "short-read case failed for an unexpected reason");
            rejected = true;
            sample(failures[attempt], &error);
          }
          require(rejected, "truncated Expert was accepted or became a false warm hit");
          session.reset();
          ++resets;
          sample(resets_after[attempt]);
        }
        run_step(1, 0);
        sample("recovered");
        require(attempt_count.load() == 3 && read_count.load() == 1 && read_bytes.load() == 4096,
                "short-read recovery did not observe two real short reads and one complete read");
      }
      if (replace_path) {
        const auto calls_before = read_count.load(std::memory_order_relaxed);
        const auto steps_before = runtime->snapshot().successful_steps;
        require(calls_before == 0 && steps_before == 0 && counters->routed_launches == 0,
                "retained-FD replacement must precede prewarm/first Fault/launch");
        // This destructive operation is confined to the explicit test mode's
        // fixed temporary fixture paths. It is not a general package mutator.
        const auto manifest = std::filesystem::absolute(argv[1]);
        require(manifest.filename() == "activation.json", "replacement mode requires the controlled fixture manifest");
        const auto pack = manifest.parent_path() / "model/experts/node-a/experts.pack";
        const auto replacement = manifest.parent_path() / "replacement.pack";
        original_pack = opened_identity(pack);
        const auto replacement_identity = opened_identity(replacement);
        require(original_pack.size == 8192 && replacement_identity.size == 8192 &&
                original_pack.device == replacement_identity.device && !same_file(original_pack, replacement_identity),
                "replacement must be a different same-filesystem 8192-byte fixture file");
        std::filesystem::rename(replacement, pack);
        const auto new_path_identity = opened_identity(pack);
        require(same_file(new_path_identity, replacement_identity), "replacement pathname does not identify the replacement file");
        replacement_report = {{"old_identity", identity_json(original_pack)},
            {"new_path_identity", identity_json(new_path_identity)},
            {"direct_read_calls_before_replacement", calls_before},
            {"successful_steps_before_replacement", steps_before},
            {"routed_launches_before_replacement", counters->routed_launches}};
      }
      constexpr std::array<std::int32_t, 5> tokens{1, 1, 2, 2, 1};
      if (!cycle_sessions && !short_read && !two_live) {
        observe_reads.store(true, std::memory_order_relaxed);
        for (std::size_t step = 0; step < tokens.size(); ++step) {
          if (step == 3) {
            session.reset();
            ++resets;
            require(session.snapshot().position == 0 && !session.snapshot().poisoned, "reset did not reset position/state");
          }
          run_step(tokens[step], step);
        }
      }
      observe_reads.store(false, std::memory_order_relaxed);
      successful_steps = runtime->snapshot().successful_steps;
      failed_steps = runtime->snapshot().failed_steps;
      if (replace_path) {
        require(read_count.load() == 3, "retained-FD case did not produce three genuine Fault reads");
        for (std::size_t i = 0; i < read_count.load(); ++i)
          require(same_file(reads[i].identity, original_pack), "Expert Fault reopened the replaced pathname");
        const auto before_attempt = platform->snapshot();
        const auto attempt_fds = open_fds();
        const std::array contexts_before{counters->resident_created, counters->resident_destroyed,
                                         counters->routed_created, counters->routed_destroyed};
        bool rejected = false;
        try {
          auto unexpected = mr::activate_model_package(argv[1], registry, platform);
        } catch (const mr::ModelRuntimeError& error) {
          require(error.code() == mr::ModelRuntimeErrorCode::invalid_plan &&
                  std::string_view(error.what()) == "stale Model Binding file identity",
                  "new activation rejected replacement for a reason other than stale Binding");
          rejected = true;
          replacement_report["second_activation_error"] = error.what();
          replacement_report["second_activation_error_code"] = "invalid_plan";
        }
        const std::array contexts_after{counters->resident_created, counters->resident_destroyed,
                                        counters->routed_created, counters->routed_destroyed};
        const bool cleanup = same_resources(before_attempt, platform->snapshot()) &&
                             open_fds() == attempt_fds && contexts_before == contexts_after;
        require(rejected, "new activation accepted a replaced pack under the old Binding");
        require(cleanup, "rejected replacement activation retained partial resources");
        replacement_report["second_activation_rejected"] = rejected;
        replacement_report["second_activation_cleanup"] = cleanup;
      }
    }
    const auto owners_retained = !retired(platform->snapshot()) && counters->resident_destroyed == 0 && counters->routed_destroyed == 0;
    if (!cycle_sessions) require(owners_retained, "last live Session lost Runtime/Plugin owners");
    if (two_live) two_live_report["survivor_position_after_runtime_owner_closed"] = session.snapshot().position;
    session = {};
    if (two_live) {
      ++live_closed;
      two_live_report["sessions_created"] = live_created;
      two_live_report["sessions_closed"] = live_closed;
    }
    const auto resources_retired = retired(platform->snapshot());
    const auto retired_fds = open_fds();
    const auto fds_retired = retired_fds == before_fds;
    require(resources_retired && fds_retired && counters->resident_created == counters->resident_destroyed &&
            counters->routed_created == counters->routed_destroyed, "PARTIAL ACTIVATION RESOURCE LEAK");
    require(counters->routed_launches == expected_steps && read_count.load() <= reads.size() &&
            attempt_count.load() <= attempts.size(), "incomplete/overflowed trace");
    nlohmann::json report{{"successful_steps", successful_steps}, {"failed_steps", failed_steps},
        {"resets", resets}, {"router_launches", counters->router_launches}, {"routed_launches", counters->routed_launches},
        {"resident_contexts", {counters->resident_created, counters->resident_destroyed}},
        {"routed_contexts", {counters->routed_created, counters->routed_destroyed}},
        {"platform_resources_retired", resources_retired},
        {"fds_retired", fds_retired}, {"io_mode", "direct-pread"},
        {"official_target_numerics_qualified", false}};
    if (cycle_sessions) {
      report.update(cycles_report);
      report["retired_platform"] = platform_json(platform->snapshot());
      report["retired_fd_count"] = retired_fds;
    } else {
      report["last_session_retained_owners"] = owners_retained;
    }
    if (replace_path) report["replacement"] = replacement_report;
    if (two_live) {
      report["two_live_sessions"] = two_live_report;
      report["initial_fd_count"] = before_fds;
      report["activation_fd_count"] = two_live_fds;
      report["activation_platform"] = platform_json(two_live_platform);
      report["activation_reserved_session_bytes"] = two_live_reserved;
      report["retired_platform"] = platform_json(platform->snapshot());
      report["retired_fd_count"] = retired_fds;
    }
    if (short_read) {
      report["short_read_recovery"] = short_read_report;
      report["initial_fd_count"] = before_fds;
      report["activation_fd_count"] = short_read_fds;
      report["activation_platform"] = platform_json(short_read_platform);
      report["activation_reserved_session_bytes"] = short_read_reserved;
      report["retired_platform"] = platform_json(platform->snapshot());
      report["retired_fd_count"] = retired_fds;
      for (std::size_t i = 0; i < attempt_count.load(); ++i) {
        const auto& attempt = attempts[i];
        report["direct_read_attempts"].push_back({{"fd", attempt.fd}, {"fd_flags", attempt.fd_flags},
            {"offset", attempt.offset}, {"requested_bytes", attempt.requested_bytes},
            {"result_bytes", attempt.result_bytes}, {"error_number", attempt.error_number},
            {"identity", identity_json(attempt.identity)}});
      }
    }
    for (std::size_t i = 0; i < expected_steps; ++i) {
      const auto& trace = counters->traces[i];
      report["outputs"].push_back(outputs[i]);
      report["direct_read_calls_after_step"].push_back(cumulative_calls[i]);
      report["direct_read_bytes_after_step"].push_back(cumulative_bytes[i]);
      report["expert_ids"].push_back(trace.expert_id);
      report["positions"].push_back(trace.position);
      report["generations"].push_back(trace.generation);
      report["page_indices"].push_back(trace.page);
      report["block_addresses"].push_back(trace.address);
    }
    for (std::size_t i = 0; i < read_count.load(); ++i) {
      report["direct_read_fds"].push_back(reads[i].fd);
      report["direct_read_offsets"].push_back(reads[i].offset);
      report["direct_read_bytes"].push_back(reads[i].bytes);
      report["direct_read_identities"].push_back(identity_json(reads[i].identity));
    }
    std::cout << "routed-package-tracer=" << report.dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    observe_reads.store(false, std::memory_order_relaxed);
    std::cerr << error.what() << '\n';
    if ((platform && !retired(platform->snapshot())) || counters->resident_created != counters->resident_destroyed ||
        counters->routed_created != counters->routed_destroyed || (before_fds >= 0 && open_fds() != before_fds)) {
      std::cerr << "PARTIAL ACTIVATION RESOURCE LEAK\n";
      return 3;
    }
    return 1;
  }
}
