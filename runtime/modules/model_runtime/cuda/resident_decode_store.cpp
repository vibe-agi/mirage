#include "resident_decode_store.hpp"

#include "package_runtime_adapter.hpp"
// Accounting only: use the existing owned-receipt type sizes, not guessed
// copies. No RuntimeState object/private field is accessed by this adapter.
#include "../../../src/runtime_state.hpp"
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mirage::model_runtime_candidate::cuda {
namespace {

[[noreturn]] void reject(const char* message) {
  throw ExpertStoreError(ExpertStoreErrorCode::unsupported_contract, message);
}
std::size_t add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a)
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted, "resident-store payload sum overflows");
  return a + b;
}
std::size_t multiply(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a)
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted, "resident-store payload product overflows");
  return a * b;
}
std::size_t string_bytes(const std::string& value) {
  if (value.empty() || value.find('\0') != std::string::npos) reject("resident-store metadata name is invalid");
  return add(value.size(), 1);
}
RoutedDomainDescriptorV1 descriptor(const RoutedDomainSpec& domain) noexcept {
  return {domain.layer_id, domain.expert_id_start, domain.expert_count, domain.top_k};
}
bool same_domain(const RoutedDomainDescriptorV1& a, const RoutedDomainDescriptorV1& b) noexcept {
  return a.layer_id == b.layer_id && a.expert_id_start == b.expert_id_start &&
      a.expert_count == b.expert_count && a.top_k == b.top_k;
}

// Descriptor arrays are temporary constructor storage. Their string pointers
// may borrow Plan here; validate_routed_node owns its deep receipt, and Window
// create is forbidden from retaining these host metadata views.
struct NodeDescriptor {
  std::vector<RuntimeTensorDescriptorV1> inputs, outputs, state;
  std::vector<ResidentOperandDescriptorV1> operands;
  ResidentNodeDescriptorV1 value{};
  NodeDescriptor(const PlanSpec&, const NodeSpec&);
};
struct WindowEntry {
  RoutedDomainDescriptorV1 domain;
  ResidentExpertWindow window;
};
struct SessionState {
  StreamHandle stream{};
  bool begun{}, used_window{}, failed{};
};

// CUDA ownership cleanup cannot continue after a failed context switch or
// drain. The retained owner outlives every native release in this scope.
struct ContextScope {
  std::shared_ptr<const void> owner;
  CUcontext expected{};
  bool pushed{};
  explicit ContextScope(const ResidentDecodeStoreContext& context) noexcept
      : owner(context.context_owner), expected(static_cast<CUcontext>(context.expected_context)) {
    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS) std::terminate();
    pushed = current != expected;
    if (pushed && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
  }
  ~ContextScope() noexcept {
    CUcontext popped{};
    if (pushed && (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != expected)) std::terminate();
  }
};
void cuda_success(CUresult status, const char* operation) {
  if (status != CUDA_SUCCESS) throw ExpertStoreError(ExpertStoreErrorCode::launch_failure, operation);
}

class ResidentDecodeStore final : public ExpertStorePort {
 public:
  explicit ResidentDecodeStore(ResidentDecodeStoreContext context) noexcept;
  ~ResidentDecodeStore() override;
  void prepare(std::unique_ptr<PackageRuntime>, const PlanSpec&, std::size_t,
               std::span<const std::size_t>, std::size_t);
  ExpertStoreContract contract() const noexcept override;
  void validate_routed_node(const ResidentNodeDescriptorV1&, const RoutedDomainDescriptorV1&) const override;
  void begin_step(std::size_t, StreamHandle, bool) override;
  bool try_dispatch_resident(std::size_t, const ResidentLaunchV1&, const RoutedDomainDescriptorV1&,
                            const std::atomic_bool&) override;
  void complete_step(std::size_t) override;
  void dispatch_routed(std::size_t, const RoutedDispatch&, const std::atomic_bool&) override;
  void release(std::size_t) noexcept override;
  void shutdown() noexcept override;
 private:
  SessionState& session(std::size_t);
  void require_current() const;
  void prepare_status();
  ResidentDecodeStoreContext context_;
  // Own an incoming pool even if preparation fails before fallback construction.
  std::unique_ptr<PackageRuntime> pending_pool_;
  std::unique_ptr<PackageRuntimeExpertStore> fallback_;
  CUdeviceptr status_{};
  std::vector<SessionState> sessions_;
  std::vector<WindowEntry> windows_;
  std::atomic_bool shutting_down_{false};
};

// Check only the typed metadata this module traverses; complete graph/Package
// admission remains the Loader's responsibility, not a second Plan compiler.
std::size_t validate_selection(const PlanSpec& plan, std::size_t pool,
                               std::span<const std::size_t> selected) {
  if (plan.kernel_plugin_abi != kernel_plugin_abi_v1 || !plan.max_sessions)
    reject("resident-store Plan ABI/session capacity is invalid");
  (void)string_bytes(plan.target_sm);
  std::size_t count = 0;
  for (std::size_t i = 0; i < plan.routed_domains.size(); ++i) {
    const auto& domain = plan.routed_domains[i];
    if (domain.expert_pool != pool) continue;
    ++count;
    if (domain.expert_node >= plan.nodes.size() || !domain.expert_count || !domain.top_k ||
        domain.top_k > domain.expert_count ||
        static_cast<std::uint64_t>(domain.expert_id_start) + domain.expert_count > (std::uint64_t{1} << 32))
      reject("resident-store domain/node extent is invalid");
    const auto& node = plan.nodes[domain.expert_node];
    if (node.kind != NodeKind::routed_expert || node.kernel_id != domain.expert_kernel_id)
      reject("resident-store domain does not select its routed node");
    (void)string_bytes(node.operation_id);
    (void)string_bytes(node.kernel_id);
    (void)string_bytes(domain.quantization_id);
    for (std::size_t j = 0; j < i; ++j) {
      const auto& previous = plan.routed_domains[j];
      if (previous.expert_pool == pool &&
          (previous.expert_node == domain.expert_node || same_domain(descriptor(previous), descriptor(domain))))
        reject("resident-store pool repeats a routed node/domain");
    }
    for (const auto* ports : {&node.inputs, &node.outputs, &node.mutable_state})
      for (const auto index : *ports) {
        if (index >= plan.buffers.size()) reject("resident-store buffer index is invalid");
        (void)string_bytes(plan.buffers[index].buffer_id);
      }
    for (const auto index : node.resident_operands) {
      if (index >= plan.resident_operands.size()) reject("resident-store operand index is invalid");
      (void)string_bytes(plan.resident_operands[index].view_id);
    }
  }
  if (!count) reject("resident-store pool is absent from Plan");
  for (std::size_t i = 0; i < selected.size(); ++i) {
    if (selected[i] >= plan.routed_domains.size() || plan.routed_domains[selected[i]].expert_pool != pool ||
        std::find(selected.begin(), selected.begin() + i, selected[i]) != selected.begin() + i)
      reject("resident-store Window selection is duplicated, outside Plan or belongs to another pool");
  }
  return count;
}

NodeDescriptor::NodeDescriptor(const PlanSpec& plan, const NodeSpec& source) {
  const auto tensors = [&](const std::vector<std::size_t>& indices,
                           std::vector<RuntimeTensorDescriptorV1>& destination) {
    destination.reserve(indices.size());
    for (const auto index : indices) {
      const auto& spec = plan.buffers[index];
      RuntimeTensorDescriptorV1 tensor{spec.buffer_id.c_str(), spec.bytes, spec.dtype, spec.rank, {}, {}};
      std::copy(spec.shape.begin(), spec.shape.end(), tensor.shape);
      std::copy(spec.element_strides.begin(), spec.element_strides.end(), tensor.element_strides);
      destination.push_back(tensor);
    }
  };
  tensors(source.inputs, inputs);
  tensors(source.outputs, outputs);
  tensors(source.mutable_state, state);
  operands.reserve(source.resident_operands.size());
  for (const auto index : source.resident_operands) {
    const auto& spec = plan.resident_operands[index];
    ResidentOperandDescriptorV1 operand{spec.view_id.c_str(), spec.offset, spec.bytes, spec.dtype, spec.rank, {}, {}};
    std::copy(spec.shape.begin(), spec.shape.end(), operand.shape);
    std::copy(spec.element_strides.begin(), spec.element_strides.end(), operand.element_strides);
    operands.push_back(operand);
  }
  value = {source.operation_id.c_str(), source.kernel_id.c_str(), plan.target_sm.c_str(),
      source.workspace_bytes, source.workspace_alignment, inputs.data(), inputs.size(),
      outputs.data(), outputs.size(), state.data(), state.size(), operands.data(), operands.size()};
}

ResidentDecodeStore::ResidentDecodeStore(ResidentDecodeStoreContext context) noexcept
    : context_(std::move(context)) {}

ResidentDecodeStore::~ResidentDecodeStore() {
  shutting_down_.store(true, std::memory_order_release);
  if (windows_.empty() && !status_ && !fallback_ && !pending_pool_) return;
  const ContextScope context(context_);
  // ModelRuntime has already drained its borrowed streams; those handles may
  // themselves have been destroyed before the Store's final shared owner.
  // Do not try to synchronize stale borrowed handles here.
  windows_.clear();
  if (status_ && cuMemFree(status_) != CUDA_SUCCESS) std::terminate();
  status_ = 0;
  fallback_.reset();
  pending_pool_.reset();
}

void ResidentDecodeStore::require_current() const {
  CUcontext current{};
  cuda_success(cuCtxGetCurrent(&current), "resident-store current-context query failed");
  if (current != context_.expected_context)
    throw ExpertStoreError(ExpertStoreErrorCode::launch_failure, "resident-store CUDA context differs");
}

void ResidentDecodeStore::prepare_status() {
  const auto bytes = multiply(sessions_.size(), sizeof(std::uint32_t));
  cuda_success(cuMemAlloc(&status_, bytes), "resident-store device status allocation failed");
  if (!status_ || bytes > std::numeric_limits<CUdeviceptr>::max() - status_)
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted, "resident-store device status extent is invalid");
  struct PreparationStream {
    CUstream value{};
    ~PreparationStream() noexcept {
      if (value && (cuStreamSynchronize(value) != CUDA_SUCCESS || cuStreamDestroy(value) != CUDA_SUCCESS))
        std::terminate();
    }
  } stream;
  cuda_success(cuStreamCreate(&stream.value, CU_STREAM_NON_BLOCKING), "resident-store status warmup stream failed");
  cuda_success(cuMemsetD8Async(status_, 0, bytes, stream.value), "resident-store status warmup clear failed");
  cuda_success(cuStreamSynchronize(stream.value), "resident-store status warmup completion failed");
  std::uint32_t observed = 1;
  cuda_success(cuMemcpyDtoH(&observed, status_, sizeof(observed)), "resident-store status warmup read failed");
  if (observed != 0) throw ExpertStoreError(ExpertStoreErrorCode::launch_failure, "resident-store status warmup differs");
}

void ResidentDecodeStore::prepare(std::unique_ptr<PackageRuntime> runtime, const PlanSpec& plan,
                                 std::size_t pool, std::span<const std::size_t> selected,
                                 std::size_t window_budget) {
  pending_pool_ = std::move(runtime);
  if (!pending_pool_) reject("resident-store requires the real owned PackageRuntime");
  (void)resident_decode_store_allocation_bound(plan, pool, selected, window_budget);
  require_current();
  const auto required_slots = add(selected.size(), plan.max_sessions);
  if (pending_pool_->snapshot().demand_slots < required_slots)
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                          "resident-store demand slots cannot cover all Windows and fallback sessions");
  const auto contract = pending_pool_->contract();
  for (const auto& domain : plan.routed_domains) {
    if (domain.expert_pool != pool) continue;
    if (domain.expert_kernel_id != contract.kernel_id || domain.quantization_id != contract.quantization_id ||
        plan.target_sm != contract.target_sm)
      reject("resident-store Plan differs from the owned pool contract");
  }
  auto* const package = pending_pool_.get();
  fallback_ = std::make_unique<PackageRuntimeExpertStore>(std::move(pending_pool_), plan.max_sessions);
  sessions_.resize(plan.max_sessions);
  windows_.reserve(selected.size());
  try {
    // First complete every node receipt. A first Window acquire seals this
    // table, including nodes that will continue to take normal exact demand.
    for (const auto& domain : plan.routed_domains) {
      if (domain.expert_pool != pool) continue;
      NodeDescriptor node(plan, plan.nodes[domain.expert_node]);
      package->validate_routed_node(node.value, descriptor(domain));
    }
    if (!selected.empty()) {
      prepare_status();
      package->wait_prewarm();  // Windows need a resident domain; prewarm is asynchronous
    }
    for (const auto index : selected) {
      const auto& domain = plan.routed_domains[index];
      NodeDescriptor node(plan, plan.nodes[domain.expert_node]);
      WindowEntry entry{descriptor(domain), {}};
      entry.window = package->prepare_resident_window(node.value, entry.domain, window_budget);
      windows_.push_back(std::move(entry));
    }
  } catch (const RuntimeError& error) {
    throw translate_package_runtime_error(error);
  }
}

ExpertStoreContract ResidentDecodeStore::contract() const noexcept { return fallback_->contract(); }

void ResidentDecodeStore::validate_routed_node(const ResidentNodeDescriptorV1& node,
                                             const RoutedDomainDescriptorV1& domain) const {
  fallback_->validate_routed_node(node, domain);
}

SessionState& ResidentDecodeStore::session(std::size_t index) {
  if (index >= sessions_.size())
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted, "resident-store session slot is outside its bound");
  return sessions_[index];
}

void ResidentDecodeStore::begin_step(std::size_t index, StreamHandle stream, bool graph_replay) {
  auto& state = session(index);
  if (shutting_down_.load(std::memory_order_acquire))
    throw ExpertStoreError(ExpertStoreErrorCode::shutting_down, "resident-store is shutting down");
  if (stream <= 2) reject("resident-store step requires an explicit CUDA stream");
  // Caller has already retired the previous step, including failed/cancelled
  // work. No GPU operation here: ordinary fallback-only steps do not clear or
  // read an otherwise unused device status word.
  // The prepared graph already contains the first status clear and all selected
  // Window launches. Replay must still check its status without re-enqueuing them.
  state = SessionState{stream, true, graph_replay && !windows_.empty(), false};
}

bool ResidentDecodeStore::try_dispatch_resident(std::size_t index, const ResidentLaunchV1& launch,
                                               const RoutedDomainDescriptorV1& domain,
                                               const std::atomic_bool& cancelled) {
  if (launch.tokens != 1) return false;
  const auto found = std::find_if(windows_.begin(), windows_.end(),
      [&](const auto& entry) { return same_domain(entry.domain, domain); });
  if (found == windows_.end()) return false;
  auto& state = session(index);
  try {
    if (!state.begun || state.failed || reinterpret_cast<StreamHandle>(launch.stream) != state.stream)
      reject("resident-store Window does not belong to a valid same-stream step");
    if (shutting_down_.load(std::memory_order_acquire))
      throw ExpertStoreError(ExpertStoreErrorCode::shutting_down, "resident-store is shutting down");
    if (cancelled.load(std::memory_order_acquire))
      throw ExpertStoreError(ExpertStoreErrorCode::cancelled, "resident-store Window dispatch was cancelled");
    require_current();
    const auto status = status_ + index * sizeof(std::uint32_t);
    if (!state.used_window) {
      // Latch before a possibly partial enqueue. No later Window may erase
      // this step's failure, even if a caller catches an API error.
      state.used_window = true;
      cuda_success(cuMemsetD8Async(status, 0, sizeof(std::uint32_t),
                                   reinterpret_cast<CUstream>(state.stream)),
                   "resident-store step status clear failed");
    }
    found->window.launch(launch, reinterpret_cast<void*>(status));
    return true;
  } catch (const RuntimeError& error) {
    state.failed = true;
    throw translate_package_runtime_error(error);
  } catch (...) {
    state.failed = true;
    throw;
  }
}

void ResidentDecodeStore::complete_step(std::size_t index) {
  auto& state = session(index);
  if (!state.begun) reject("resident-store completion has no begun step");
  if (state.failed)
    throw ExpertStoreError(ExpertStoreErrorCode::launch_failure, "resident-store step previously failed");
  if (!state.used_window) return;
  try {
    require_current();
    std::uint32_t observed{};
    cuda_success(cuMemcpyDtoH(&observed, status_ + index * sizeof(observed), sizeof(observed)),
                 "resident-store completed status read failed");
    if (observed)
      throw ExpertStoreError(ExpertStoreErrorCode::launch_failure, "resident device routing reported a failed step");
  } catch (...) {
    state.failed = true;
    throw;
  }
  // Keep the sticky device word and host ownership through any subsequent
  // same-step CPU fallback boundary. Only the next begin_step starts anew.
}

void ResidentDecodeStore::dispatch_routed(std::size_t index, const RoutedDispatch& request,
                                        const std::atomic_bool& cancelled) {
  fallback_->dispatch_routed(index, request, cancelled);
}
void ResidentDecodeStore::release(std::size_t index) noexcept {
  // release is also called between nodes. It must not end/reset a GPU step.
  fallback_->release(index);
}
void ResidentDecodeStore::shutdown() noexcept {
  shutting_down_.store(true, std::memory_order_release);
  if (fallback_) fallback_->shutdown();
}

}  // namespace

std::size_t resident_decode_store_allocation_bound(
    const PlanSpec& plan, std::size_t pool_index,
    std::span<const std::size_t> domain_indices, std::size_t per_window_additional_bytes) {
  const auto pool_domains = validate_selection(plan, pool_index, domain_indices);
  if (!domain_indices.empty() && !per_window_additional_bytes)
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted, "resident-store Window budget must be positive");
  auto bytes = add(sizeof(ResidentDecodeStore), sizeof(PackageRuntimeExpertStore));
  bytes = add(bytes, multiply(plan.max_sessions, sizeof(SessionState) + sizeof(ExpertLeaseSet)));
  if (!domain_indices.empty()) bytes = add(bytes, multiply(plan.max_sessions, sizeof(std::uint32_t)));
  bytes = add(bytes, multiply(domain_indices.size(), add(sizeof(WindowEntry), per_window_additional_bytes)));
  // Conservatively charge receipts even if this pool already validated a node.
  // This counts live payload, not standard-library allocator/capacity overhead.
  bytes = add(bytes, multiply(pool_domains, sizeof(mirage::detail::ValidatedRoutedNodeV1)));
  std::size_t temporary = 0;
  for (const auto& domain : plan.routed_domains) {
    if (domain.expert_pool != pool_index) continue;
    const auto& node = plan.nodes[domain.expert_node];
    auto scratch = sizeof(NodeDescriptor);
    bytes = add(bytes, add(add(string_bytes(node.operation_id), string_bytes(node.kernel_id)),
                           string_bytes(plan.target_sm)));
    // The fallback copies its genuine pool contract strings. Summing the same
    // declared identities over all pool domains is a conservative reservation.
    bytes = add(bytes, add(add(string_bytes(domain.expert_kernel_id), string_bytes(domain.quantization_id)),
                           string_bytes(plan.target_sm)));
    for (const auto* ports : {&node.inputs, &node.outputs, &node.mutable_state}) {
      scratch = add(scratch, multiply(ports->size(), sizeof(RuntimeTensorDescriptorV1)));
      bytes = add(bytes, multiply(ports->size(), sizeof(mirage::detail::OwnedRuntimeTensorDescriptorV1)));
      for (const auto index : *ports) bytes = add(bytes, string_bytes(plan.buffers[index].buffer_id));
    }
    scratch = add(scratch, multiply(node.resident_operands.size(), sizeof(ResidentOperandDescriptorV1)));
    bytes = add(bytes, multiply(node.resident_operands.size(), sizeof(mirage::detail::OwnedResidentOperandDescriptorV1)));
    for (const auto index : node.resident_operands)
      bytes = add(bytes, string_bytes(plan.resident_operands[index].view_id));
    temporary = std::max(temporary, scratch);
  }
  return add(bytes, temporary);
}

std::shared_ptr<ExpertStorePort> make_resident_decode_store(
    std::unique_ptr<PackageRuntime> runtime, const PlanSpec& plan, std::size_t pool_index,
    std::span<const std::size_t> domain_indices, std::size_t per_window_additional_bytes,
    ResidentDecodeStoreContext context) {
  if (!runtime || !context.expected_context || !context.context_owner.use_count())
    reject("resident-store factory requires its real pool and an owned CUDA context");
  const ContextScope current(context);
  try {
    auto store = std::make_unique<ResidentDecodeStore>(context);
    store->prepare(std::move(runtime), plan, pool_index, domain_indices, per_window_additional_bytes);
    return std::shared_ptr<ExpertStorePort>(std::move(store));
  } catch (...) {
    // Covers allocation failure before the wrapper could take pool ownership.
    // All nested cleanup still runs under the actual retained CUDA context.
    runtime.reset();
    throw;
  }
}

}  // namespace mirage::model_runtime_candidate::cuda
