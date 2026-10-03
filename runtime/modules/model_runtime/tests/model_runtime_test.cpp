#include "model_runtime.hpp"
#include "local_routed_dispatch.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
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
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), bytes) == 0) {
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

namespace candidate = mirage::model_runtime_candidate;
using candidate::ActivatedModel;
using candidate::BufferSpec;
using candidate::BufferStorage;
using candidate::ExpertStoreError;
using candidate::ExpertStoreErrorCode;
using candidate::ExpertStorePort;
using candidate::MemoryKind;
using candidate::MemoryRegion;
using candidate::ModelRuntime;
using candidate::ModelRuntimeError;
using candidate::ModelRuntimeErrorCode;
using candidate::NodeKind;
using candidate::NodeSpec;
using candidate::PlanSpec;
using candidate::ResidentImage;
using candidate::ResidentOperandSpec;
using candidate::RoutedDomainSpec;
using candidate::WaitResult;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void require_runtime_error(Function&& function,
                           const ModelRuntimeErrorCode expected,
                           const char* message,
                           const std::string_view expected_message = {}) {
  try {
    function();
  } catch (const ModelRuntimeError& error) {
    require(error.code() == expected &&
                (expected_message.empty() ||
                 std::string_view(error.what()).find(expected_message) !=
                     std::string_view::npos),
            message);
    return;
  }
  throw std::runtime_error(message);
}

struct Trace {
  void clear() noexcept { count = 0; }
  void push(const int value) noexcept {
    if (count < entries.size()) entries[count++] = value;
  }

  std::array<int, 64> entries{};
  std::size_t count{0};
};

class SyntheticPlatform final : public candidate::ExecutionPlatform {
 public:
  ~SyntheticPlatform() override {
    for (auto& record : allocations_) {
      if (record.pointer != nullptr) std::free(record.pointer);
    }
  }

  MemoryRegion allocate(const MemoryKind kind, const std::size_t bytes,
                        const std::size_t alignment) override {
    if (bytes == 0) return {};
    ++allocation_attempts_;
    if (fail_allocation_attempt_ != 0 &&
        allocation_attempts_ == fail_allocation_attempt_) {
      throw candidate::PlatformError("injected synthetic allocation failure");
    }
    const auto actual_alignment =
        std::max(alignment, static_cast<std::size_t>(alignof(std::max_align_t)));
    void* pointer = nullptr;
    if (::posix_memalign(&pointer, actual_alignment, bytes) != 0) {
      throw candidate::PlatformError("synthetic allocation failed");
    }
    allocations_.push_back(AllocationRecord{pointer, bytes});
    ++allocation_calls_;
    ++active_allocations_;
    active_bytes_ += bytes;
    peak_bytes_ = std::max(peak_bytes_, active_bytes_);
    return MemoryRegion{pointer,
                        kind == MemoryKind::host_mapped ? pointer : nullptr,
                        oversized_region_ ? SIZE_MAX : bytes,
                        actual_alignment,
                        reinterpret_cast<std::uintptr_t>(pointer)};
  }

  void release(const MemoryRegion region) noexcept override {
    if (region.handle == 0) return;
    for (auto& record : allocations_) {
      if (reinterpret_cast<std::uintptr_t>(record.pointer) == region.handle) {
        std::free(record.pointer);
        record.pointer = nullptr;
        --active_allocations_;
        active_bytes_ -= record.bytes;
        return;
      }
    }
    std::terminate();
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
    if (device == nullptr || fail_zero_.exchange(false)) {
      throw candidate::PlatformError("synthetic zero failed");
    }
    std::memset(device, 0, bytes);
  }

  void record(candidate::EventHandle, candidate::StreamHandle) override {
    if (fail_record_.exchange(false)) {
      throw candidate::PlatformError("synthetic record failed");
    }
    ++records_;
  }

  WaitResult wait(candidate::EventHandle,
                  const std::atomic_bool& cancelled) override {
    if (fail_wait_.exchange(false)) return WaitResult::failure;
    if (!flush_launches()) return WaitResult::failure;
    if (!block_wait_.load(std::memory_order_acquire)) {
      return cancelled.load(std::memory_order_acquire) ? WaitResult::cancelled
                                                       : WaitResult::complete;
    }
    std::unique_lock lock(wait_mutex_);
    wait_entered_ = true;
    wait_changed_.notify_all();
    while (!cancelled.load(std::memory_order_acquire) && !release_wait_) {
      wait_changed_.wait_for(lock, std::chrono::milliseconds(1));
    }
    return cancelled.load(std::memory_order_acquire) ? WaitResult::cancelled
                                                     : WaitResult::complete;
  }

  void quiesce(candidate::StreamHandle) noexcept override {
    ++quiesces_;
    if (!flush_launches()) std::terminate();
  }
  std::size_t quiesces() const noexcept { return quiesces_; }
  std::size_t records() const noexcept { return records_; }
  std::size_t pending_launches() const noexcept { return queued_count_; }
  std::size_t peak_pending_launches() const noexcept { return queued_peak_; }

  bool graph_enabled{false}, fail_graph_finish{false}, fail_graph_launch{false};
  bool capturing{false};
  std::size_t graph_count{}, graph_launches{}, graph_destroys{}, graph_aborts{};
  bool supports_graphs() const noexcept override { return graph_enabled; }
  void begin_graph(candidate::StreamHandle) override {
    require(graph_enabled && !capturing && !queued_count_,"invalid synthetic capture begin");
    capturing=true;
  }
  candidate::GraphHandle finish_graph(candidate::StreamHandle) override {
    require(capturing,"synthetic capture was not begun");capturing=false;
    if(fail_graph_finish){queued_count_=0;throw candidate::PlatformError("injected graph instantiate failure");}
    require(!graph_count,"synthetic graph capacity");
    captured_=queued_;captured_count_=std::exchange(queued_count_,0);
    graph_count=1;return 999;
  }
  void abort_graph(candidate::StreamHandle) noexcept override {
    if(!capturing)std::terminate();
    capturing=false;queued_count_=0;++graph_aborts;
  }
  void launch_graph(candidate::GraphHandle graph,candidate::StreamHandle) override {
    require(graph==999 && graph_count==1 && !queued_count_,"invalid synthetic graph replay");
    if(fail_graph_launch)throw candidate::PlatformError("injected graph launch failure");
    // CUDA captures argument values, not the mutable host launch descriptor.
    queued_=captured_;queued_count_=captured_count_;
    for(std::size_t i=0;i<queued_count_;++i){
      auto& q=queued_[i];q.expected.inputs=q.inputs.data();q.expected.outputs=q.outputs.data();
      q.expected.mutable_state=q.state.data();q.expected.resident_operands=q.operands.data();
      q.borrowed=&q.expected;
    }
    ++graph_launches;
  }
  void destroy_graph(candidate::GraphHandle graph) noexcept override {
    if(graph!=999 || graph_count!=1 || queued_count_)std::terminate();
    graph_count=0;captured_count_=0;++graph_destroys;
  }

  // Fake device work deliberately borrows the launch and its pointer arrays
  // until the completion fence, rather than copying away a lifetime bug.
  std::int32_t enqueue(void* instance, const mirage::ResidentLaunchV1* launch,
                       mirage::LaunchResidentV1 callback) noexcept {
    const auto& d = *launch->descriptor;
    if (queued_count_ == queued_.size() || d.input_count > 4 ||
        d.output_count > 4 || d.mutable_state_count > 4 ||
        d.resident_operand_count > 4) return 1;
    auto& q = queued_[queued_count_++];
    q = {};
    q.instance = instance; q.borrowed = launch; q.expected = *launch;
    q.callback = callback;
    std::copy_n(launch->inputs, d.input_count, q.inputs.begin());
    std::copy_n(launch->outputs, d.output_count, q.outputs.begin());
    std::copy_n(launch->mutable_state, d.mutable_state_count, q.state.begin());
    std::copy_n(launch->resident_operands, d.resident_operand_count, q.operands.begin());
    queued_peak_ = std::max(queued_peak_, queued_count_);
    return 0;
  }

  bool enqueue_action(void* context, bool (*action)(void*) noexcept) noexcept {
    if (queued_count_ == queued_.size()) return false;
    auto& q = queued_[queued_count_++];
    q = {};
    q.instance = context;
    q.action = action;
    queued_peak_ = std::max(queued_peak_, queued_count_);
    return true;
  }

  void fail_next_wait() noexcept { fail_wait_.store(true); }
  void fail_next_record() noexcept { fail_record_.store(true); }
  void fail_next_zero() noexcept { fail_zero_.store(true); }
  void fail_allocation(const std::size_t attempt) noexcept {
    fail_allocation_attempt_ = attempt;
  }
  void oversized_region() noexcept { oversized_region_ = true; }
  void block_wait() noexcept {
    std::lock_guard lock(wait_mutex_);
    wait_entered_ = false;
    release_wait_ = false;
    block_wait_.store(true, std::memory_order_release);
  }
  void wait_until_blocked() {
    std::unique_lock lock(wait_mutex_);
    wait_changed_.wait(lock, [&] { return wait_entered_; });
  }
  void unblock_wait() noexcept {
    std::lock_guard lock(wait_mutex_);
    release_wait_ = true;
    block_wait_.store(false, std::memory_order_release);
    wait_changed_.notify_all();
  }

  [[nodiscard]] std::size_t allocation_calls() const noexcept {
    return allocation_calls_;
  }
  [[nodiscard]] std::size_t active_allocations() const noexcept {
    return active_allocations_;
  }
  [[nodiscard]] std::size_t active_streams() const noexcept {
    return active_streams_;
  }
  [[nodiscard]] std::size_t active_events() const noexcept {
    return active_events_;
  }
  [[nodiscard]] std::size_t active_bytes() const noexcept {
    return active_bytes_;
  }

 private:
  struct QueuedLaunch {
    void* instance{};
    bool (*action)(void*) noexcept{};
    const mirage::ResidentLaunchV1* borrowed{};
    mirage::ResidentLaunchV1 expected{};
    mirage::LaunchResidentV1 callback{};
    std::array<const void*, 4> inputs{}, operands{};
    std::array<void*, 4> outputs{}, state{};
  };
  bool flush_launches() noexcept {
    bool valid = true;
    const auto count = std::exchange(queued_count_, 0);
    for (std::size_t i = 0; i < count; ++i) {
      const auto& q = queued_[i];
      if (q.action) {
        if (!q.action(q.instance)) valid = false;
        continue;
      }
      const auto& actual = *q.borrowed;
      const auto& expected = q.expected;
      const auto& d = *expected.descriptor;
      valid = valid && actual.descriptor == expected.descriptor &&
          actual.inputs == expected.inputs && actual.outputs == expected.outputs &&
          actual.mutable_state == expected.mutable_state &&
          actual.resident_operands == expected.resident_operands &&
          actual.workspace == expected.workspace && actual.tokens == expected.tokens &&
          actual.session_id == expected.session_id && actual.position == expected.position &&
          actual.stream == expected.stream && actual.device_position == expected.device_position &&
          std::equal(q.inputs.begin(), q.inputs.begin() + d.input_count, actual.inputs) &&
          std::equal(q.outputs.begin(), q.outputs.begin() + d.output_count, actual.outputs) &&
          std::equal(q.state.begin(), q.state.begin() + d.mutable_state_count, actual.mutable_state) &&
          std::equal(q.operands.begin(), q.operands.begin() + d.resident_operand_count, actual.resident_operands);
      if (valid && q.callback(q.instance, q.borrowed) != 0) valid = false;
    }
    return valid;
  }
  std::array<QueuedLaunch, 16> queued_{};
  std::array<QueuedLaunch, 16> captured_{};
  std::size_t captured_count_{};
  std::size_t queued_count_{0}, queued_peak_{0};
  struct AllocationRecord {
    void* pointer;
    std::size_t bytes;
  };

  std::vector<AllocationRecord> allocations_;
  std::size_t allocation_calls_{0};
  std::size_t allocation_attempts_{0};
  std::size_t fail_allocation_attempt_{0};
  bool oversized_region_{false};
  std::size_t active_allocations_{0};
  std::size_t active_streams_{0};
  std::size_t active_events_{0};
  std::size_t active_bytes_{0};
  std::size_t peak_bytes_{0};
  std::size_t records_{0};
  std::size_t quiesces_{0};
  candidate::StreamHandle next_handle_{0};
  std::atomic_bool fail_wait_{false};
  std::atomic_bool fail_record_{false};
  std::atomic_bool fail_zero_{false};
  std::atomic_bool block_wait_{false};
  std::mutex wait_mutex_;
  std::condition_variable wait_changed_;
  bool wait_entered_{false};
  bool release_wait_{false};
};

enum class StoreFailure : std::uint8_t {
  none,
  no_victim,
  io,
  stale,
  launch,
  diagnostic_oom,
};

class SyntheticExpertStore final : public ExpertStorePort {
 public:
  bool device_route_mode{false}, device_first_domain_only{false}, device_semantic_failure{false};
  SyntheticPlatform* device_platform{nullptr};
  std::size_t device_begins{}, device_completions{}, device_dispatches{};
  void (*completion_action)(void*){};
  void* completion_context{};
  void begin_step(std::size_t slot, candidate::StreamHandle, bool = false) override {
    auto& value=slots_.at(slot);value.device_count=0;value.device_error=false;++device_begins;
  }
  bool try_dispatch_resident(std::size_t slot, const mirage::ResidentLaunchV1& launch,
                             const mirage::RoutedDomainDescriptorV1& domain,
                             const std::atomic_bool&) override {
    if(!device_route_mode || launch.tokens!=1 || (device_first_domain_only && domain.layer_id!=7))return false;
    auto& value=slots_.at(slot);
    require(device_platform && value.device_count<value.device_calls.size(),"synthetic device-route capacity");
    auto& call=value.device_calls[value.device_count++];
    call={this,slot,&launch,domain};
    require(device_platform->enqueue_action(&call,[](void* raw) noexcept {
      const auto& task=*static_cast<DeviceCall*>(raw);auto& state=task.owner->slots_[task.slot];
      if(task.owner->device_semantic_failure){state.device_error=true;return true;}
      const auto* ids=static_cast<const std::uint32_t*>(task.arguments->inputs[1]);
      auto result=*static_cast<const std::int32_t*>(task.arguments->inputs[0]);
      for(std::size_t i=0;i<task.domain.top_k;++i){
        if(ids[i]<task.domain.expert_id_start || ids[i]>=task.domain.expert_id_start+task.domain.expert_count){state.device_error=true;return true;}
        result+=static_cast<std::int32_t>(ids[i]);
      }
      *static_cast<std::int32_t*>(task.arguments->outputs[0])=result;
      task.owner->trace_.push(100+static_cast<int>(task.domain.layer_id));return true;
    }),"synthetic device-route queue full");
    ++device_dispatches;return true;
  }
  void complete_step(std::size_t slot) override {
    ++device_completions;
    if(slots_.at(slot).device_error)throw ExpertStoreError(ExpertStoreErrorCode::launch_failure,"sticky device route failure");
    if(completion_action)completion_action(completion_context);
  }
  void dispatch_routed(std::size_t slot, const candidate::RoutedDispatch& request,
                       const std::atomic_bool& cancelled) override {
    candidate::dispatch_local_routed(*this, slot, request, cancelled);
  }
  SyntheticExpertStore(std::string kernel, std::string quantization,
                       const std::size_t capacity, Trace& trace)
      : kernel_(std::move(kernel)),
        quantization_(std::move(quantization)),
        slots_(capacity),
        trace_(trace) {}

  candidate::ExpertStoreContract contract() const noexcept override {
    return candidate::ExpertStoreContract{
        kernel_, "sm_test", quantization_, alignof(Block), sizeof(Block), 0, 2,
        slots_.size(), true};
  }

  void validate_routed_node(
      const mirage::ResidentNodeDescriptorV1& descriptor,
      const mirage::RoutedDomainDescriptorV1& domain) const override {
    if (reject_validation_ || descriptor.kernel_id == nullptr ||
        descriptor.target_sm == nullptr ||
        std::string_view(descriptor.kernel_id) != kernel_ ||
        std::string_view(descriptor.target_sm) != "sm_test" ||
        descriptor.input_count != 3 || descriptor.output_count != 1 ||
        descriptor.inputs == nullptr || descriptor.outputs == nullptr ||
        descriptor.inputs[1].rank != 2 ||
        descriptor.inputs[1].element_strides[0] != 2 ||
        descriptor.inputs[1].element_strides[1] != 1 || domain.top_k != 2 ||
        domain.expert_count != 2) {
      throw ExpertStoreError(ExpertStoreErrorCode::unsupported_contract,
                             "synthetic routed descriptor differs");
    }
  }

  void acquire(const std::size_t session_slot,
               const std::span<const mirage::ExpertKey> demand,
               const std::atomic_bool& cancelled) {
    require_slot(session_slot);
    if (cancelled.load(std::memory_order_acquire)) {
      throw ExpertStoreError(ExpertStoreErrorCode::cancelled,
                             "synthetic acquire cancelled");
    }
    {
      std::unique_lock lock(acquire_mutex_);
      if (block_acquire_) {
        acquire_entered_ = true;
        acquire_changed_.notify_all();
        acquire_changed_.wait(lock, [&] {
          return shutting_down_.load(std::memory_order_acquire);
        });
        block_acquire_ = false;
      }
    }
    if (cancelled.load(std::memory_order_acquire)) {
      throw ExpertStoreError(ExpertStoreErrorCode::cancelled,
                             "synthetic acquire cancelled");
    }
    require_slot(session_slot);
    const auto pending = failure_.load(std::memory_order_acquire);
    const auto failure = (pending == StoreFailure::launch ||
                          pending == StoreFailure::diagnostic_oom)
                             ? pending
                             : failure_.exchange(StoreFailure::none);
    if (failure == StoreFailure::no_victim) {
      throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                             "synthetic Arena has no victim");
    }
    if (failure == StoreFailure::io) {
      throw ExpertStoreError(ExpertStoreErrorCode::io_failure,
                             "synthetic I/O failed");
    }
    auto& slot = slots_[session_slot];
    if (slot.count != 0 || demand.empty() ||
        demand.size() > slot.experts.size()) {
      throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                             "synthetic Lease slot is invalid");
    }
    slot.count = demand.size();
    if (demand.size() == 2 &&
        ((demand[0] == mirage::ExpertKey{7, 1} &&
          demand[1] == mirage::ExpertKey{7, 2}) ||
         (demand[0] == mirage::ExpertKey{11, 3} &&
          demand[1] == mirage::ExpertKey{11, 4}))) {
      ++stable_unique_acquires_;
    }
    for (std::size_t index = 0; index < demand.size(); ++index) {
      const auto block_index = static_cast<std::size_t>(demand[index].expert_id);
      if (block_index >= blocks_.size()) {
        slot.count = 0;
        throw ExpertStoreError(ExpertStoreErrorCode::unavailable_expert,
                               "synthetic Expert Block is absent");
      }
      slot.experts[index] = mirage::LeasedExpert{
          demand[index], block_index, 1, &blocks_[block_index], sizeof(Block)};
      bool cached = false;
      for (std::size_t prior = 0; prior < cached_count_; ++prior) {
        if (cache_[prior] == demand[index]) {
          cached = true;
          break;
        }
      }
      if (cached) {
        ++hits_;
      } else {
        if (cached_count_ == cache_.size()) {
          slot.count = 0;
          throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                                 "synthetic cache is full");
        }
        cache_[cached_count_++] = demand[index];
        ++faults_;
      }
    }
    if (slot.count == 2) {
      std::swap(slot.experts[0], slot.experts[1]);
    }
    if (failure == StoreFailure::stale) {
      ++slot.experts[0].generation;
    }
    active_leases_ += slot.count;
  }

  std::span<const mirage::LeasedExpert> experts(
      const std::size_t session_slot) const noexcept {
    if (session_slot >= slots_.size()) return {};
    const auto& slot = slots_[session_slot];
    return {slot.experts.data(), slot.count};
  }

  void launch_routed(
      const std::size_t session_slot,
      const mirage::RoutedExpertLaunchV1& launch) {
    if (deferred_platform) {
      auto& slot = slots_.at(session_slot);
      require(!slot.pending, "queued Expert storage reused before completion");
      slot.owner = this;
      slot.session_slot = session_slot;
      slot.launch = launch; // Borrow all pointed-to bindings/operands until fence.
      slot.pending = true;
      require(deferred_platform->enqueue_action(&slot, [](void* raw) noexcept {
        auto& current = *static_cast<LeaseSlot*>(raw);
        current.pending = false;
        try { current.owner->execute_routed(current.session_slot, current.launch); return true; }
        catch (...) { return false; }
      }), "synthetic stream queue overflow");
      return;
    }
    execute_routed(session_slot, launch);
  }

  void execute_routed(const std::size_t session_slot,
                       const mirage::RoutedExpertLaunchV1& launch) {
    require_slot(session_slot);
    auto& slot = slots_[session_slot];
    if (launch.descriptor == nullptr || launch.domain == nullptr ||
        launch.routes == nullptr || launch.inputs == nullptr ||
        launch.outputs == nullptr || launch.tokens == 0 ||
        launch.route_count != launch.tokens * launch.domain->top_k ||
        launch.descriptor->input_count != 3 ||
        launch.descriptor->output_count != 1 || launch.inputs[0] == nullptr ||
        launch.inputs[1] == nullptr || launch.inputs[2] == nullptr ||
        launch.outputs[0] == nullptr || launch.workspace == nullptr ||
        launch.workspace_bytes != launch.descriptor->workspace_bytes) {
      throw ExpertStoreError(ExpertStoreErrorCode::launch_failure,
                             "synthetic routed launch is invalid");
    }
    const auto failure = failure_.exchange(StoreFailure::none);
    if (failure == StoreFailure::diagnostic_oom) {
      // The store error already exists. Fail only allocations made while the
      // caller translates it, after this session has acquired its Leases.
      forbid_heap.store(true, std::memory_order_release);
      throw preallocated_error_;
    }
    if (failure == StoreFailure::launch) {
      throw ExpertStoreError(ExpertStoreErrorCode::launch_failure,
                             "synthetic Expert kernel failed");
    }
    for (std::size_t route_index = 0; route_index < launch.route_count;
         ++route_index) {
      const auto& route = launch.routes[route_index];
      std::size_t matches = 0;
      for (std::size_t expert_index = 0; expert_index < slot.count;
           ++expert_index) {
        const auto& expert = slot.experts[expert_index];
        if (expert.key.layer_id == route.layer_id &&
            expert.key.expert_id == route.expert_id &&
            expert.page_index == route.page_index &&
            expert.generation == route.expected_generation &&
            route.expected_generation == 1 &&
            expert.device_block == route.device_block &&
            expert.block_bytes == route.block_bytes) {
          ++matches;
        }
      }
      if (matches != 1) {
        throw ExpertStoreError(ExpertStoreErrorCode::stale_generation,
                               "synthetic route binding is stale");
      }
    }
    auto* result = static_cast<std::int32_t*>(launch.outputs[0]);
    const auto* input = static_cast<const std::int32_t*>(launch.inputs[0]);
    for (std::size_t token = 0; token < launch.tokens; ++token) {
      result[token] = input[token];
      for (std::size_t selected = 0; selected < launch.domain->top_k;
           ++selected) {
        result[token] += static_cast<std::int32_t>(
            launch.routes[token * launch.domain->top_k + selected].expert_id);
      }
    }
    if (launch.tokens > 1 && launch.route_count >= 4 &&
        launch.routes[0].expert_id == launch.routes[3].expert_id &&
        launch.routes[1].expert_id == launch.routes[2].expert_id) {
      observed_cross_token_reuse_ = true;
    }
    trace_.push(100 + static_cast<int>(launch.domain->layer_id));
    ++launches_;
  }

  void release(const std::size_t session_slot) noexcept override {
    if (session_slot >= slots_.size()) return;
    {
      std::unique_lock lock(release_mutex_);
      if (block_release_) {
        release_entered_ = true;
        release_changed_.notify_all();
        release_changed_.wait(lock, [&] { return release_allowed_; });
        block_release_ = false;
      }
    }
    auto& slot = slots_[session_slot];
    if (slot.pending) early_release_detected = true;
    active_leases_ -= slot.count;
    slot.count = 0;
  }

  void shutdown() noexcept override {
    shutting_down_.store(true, std::memory_order_release);
    std::lock_guard lock(acquire_mutex_);
    acquire_changed_.notify_all();
  }

  void block_next_acquire() {
    std::lock_guard lock(acquire_mutex_);
    block_acquire_ = true;
    acquire_entered_ = false;
  }

  void wait_until_acquire_blocked() {
    std::unique_lock lock(acquire_mutex_);
    acquire_changed_.wait(lock, [&] { return acquire_entered_; });
  }

  void block_next_release() {
    std::lock_guard lock(release_mutex_);
    block_release_ = true;
    release_entered_ = false;
    release_allowed_ = false;
  }

  void wait_until_release_blocked() {
    std::unique_lock lock(release_mutex_);
    release_changed_.wait(lock, [&] { return release_entered_; });
  }

  void allow_release() {
    std::lock_guard lock(release_mutex_);
    release_allowed_ = true;
    release_changed_.notify_all();
  }

  void fail_next(const StoreFailure failure) noexcept { failure_.store(failure); }
  void reject_node_validation() noexcept { reject_validation_ = true; }
  std::size_t faults() const noexcept { return faults_; }
  std::size_t hits() const noexcept { return hits_; }
  std::size_t launches() const noexcept { return launches_; }
  std::size_t active_leases() const noexcept { return active_leases_; }
  bool observed_cross_token_reuse() const noexcept {
    return observed_cross_token_reuse_;
  }
  std::size_t stable_unique_acquires() const noexcept {
    return stable_unique_acquires_;
  }
  SyntheticPlatform* deferred_platform{nullptr};
  bool early_release_detected{false};

 private:
  struct DeviceCall {
    SyntheticExpertStore* owner{};
    std::size_t slot{};
    const mirage::ResidentLaunchV1* arguments{};
    mirage::RoutedDomainDescriptorV1 domain{};
  };
  struct alignas(16) Block {
    std::array<std::byte, 16> bytes{};
  };

  struct LeaseSlot {
    std::array<mirage::LeasedExpert, 16> experts{};
    std::size_t count{0};
    SyntheticExpertStore* owner{};
    std::size_t session_slot{};
    mirage::RoutedExpertLaunchV1 launch{};
    bool pending{false};
    std::array<DeviceCall,2> device_calls{};
    std::size_t device_count{};
    bool device_error{false};
  };

  void require_slot(const std::size_t slot) const {
    if (slot >= slots_.size() ||
        shutting_down_.load(std::memory_order_acquire)) {
      throw ExpertStoreError(ExpertStoreErrorCode::shutting_down,
                             "synthetic Expert store is unavailable");
    }
  }

  std::string kernel_;
  std::string quantization_;
  std::vector<LeaseSlot> slots_;
  Trace& trace_;
  std::array<Block, 64> blocks_{};
  std::array<mirage::ExpertKey, 64> cache_{};
  std::size_t cached_count_{0};
  std::size_t faults_{0};
  std::size_t hits_{0};
  std::size_t launches_{0};
  std::size_t active_leases_{0};
  std::size_t stable_unique_acquires_{0};
  bool observed_cross_token_reuse_{false};
  bool reject_validation_{false};
  std::atomic<StoreFailure> failure_{StoreFailure::none};
  const ExpertStoreError preallocated_error_{
      ExpertStoreErrorCode::launch_failure,
      "preallocated Expert launch error with a non-SSO diagnostic message"};
  std::atomic_bool shutting_down_{false};
  std::mutex acquire_mutex_;
  std::condition_variable acquire_changed_;
  bool block_acquire_{false};
  bool acquire_entered_{false};
  std::mutex release_mutex_;
  std::condition_variable release_changed_;
  bool block_release_{false};
  bool release_entered_{false};
  bool release_allowed_{false};
};

struct PluginContext {
  Trace* trace{nullptr};
  SyntheticPlatform* deferred_platform{nullptr};
  mutable bool fail_resident{false};
  enum class RouteFailure : std::uint8_t { none, duplicate, outside };
  mutable RouteFailure route_failure{RouteFailure::none};
  mutable std::int32_t resident_status{
      static_cast<std::int32_t>(mirage::KernelStatusV1::success)};
  mutable std::size_t created{0};
  mutable std::size_t destroyed{0};
  mutable std::size_t selected_nodes{0};
  bool reject_activation{false};
  mutable std::array<std::uint64_t,16> observed_positions{};
  mutable std::size_t observed_position_count{};
};

struct PluginInstance { const PluginContext* context; };

bool validate_resident(const mirage::ResidentNodeDescriptorV1* descriptor,
                       const char** reason) {
  const auto valid = descriptor != nullptr && descriptor->operation_id != nullptr &&
                     descriptor->kernel_id != nullptr &&
                     descriptor->target_sm != nullptr &&
                     std::string_view(descriptor->target_sm) == "sm_test" &&
                     descriptor->workspace_alignment == 16;
  if (!valid && reason != nullptr) *reason = "synthetic descriptor differs";
  return valid;
}

void* create_resident(const void* input,
                      const mirage::ResidentNodeDescriptorV1* const* nodes,
                      const std::size_t count, const char** reason) {
  const auto* context = static_cast<const PluginContext*>(input);
  if (context == nullptr || context->reject_activation || count == 0) {
    if (reason != nullptr) *reason = "synthetic activation input rejected";
    return nullptr;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (!validate_resident(nodes[i], reason)) return nullptr;
  }
  auto instance = std::make_unique<PluginInstance>(PluginInstance{context});
  ++context->created;
  context->selected_nodes = count;
  return instance.release();
}

void destroy_resident(void* input) noexcept {
  auto* instance = static_cast<PluginInstance*>(input);
  if(instance->context->deferred_platform && instance->context->deferred_platform->graph_count)std::terminate();
  ++instance->context->destroyed;
  delete instance;
}

std::int32_t execute_resident(void* input, const mirage::ResidentLaunchV1* launch) {
  const auto* instance = static_cast<const PluginInstance*>(input);
  const auto* plugin_context = instance == nullptr ? nullptr : instance->context;
  if (launch == nullptr || launch->descriptor == nullptr ||
      plugin_context == nullptr || launch->workspace == nullptr) {
    return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
  }
  const std::string_view operation(launch->descriptor->operation_id);
  if (plugin_context->fail_resident && operation == "test.copy.second") {
    plugin_context->fail_resident = false;
    return static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure);
  }
  if (operation == "test.copy.second" &&
      plugin_context->resident_status !=
          static_cast<std::int32_t>(mirage::KernelStatusV1::success)) {
    const auto result = plugin_context->resident_status;
    plugin_context->resident_status =
        static_cast<std::int32_t>(mirage::KernelStatusV1::success);
    return result;
  }
  if (operation == "test.copy.first") {
    if(launch->device_position && plugin_context->observed_position_count<plugin_context->observed_positions.size()){
      plugin_context->observed_positions[plugin_context->observed_position_count++]=
          *static_cast<const std::uint64_t*>(launch->device_position);
    }
    if (launch->descriptor->input_count != 1 ||
        launch->descriptor->output_count != 1 ||
        launch->descriptor->mutable_state_count != 1 ||
        launch->descriptor->resident_operand_count != 1) {
      return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
    }
    auto* state = static_cast<std::int32_t*>(launch->mutable_state[0]);
    const auto bias = *static_cast<const std::int32_t*>(launch->resident_operands[0]);
    auto* output = static_cast<std::int32_t*>(launch->outputs[0]);
    const auto* input = static_cast<const std::int32_t*>(launch->inputs[0]);
    for (std::size_t token = 0; token < launch->tokens; ++token) {
      output[token] = input[token] + bias + *state;
    }
    ++*state;
    plugin_context->trace->push(10);
  } else if (operation == "test.route.first") {
    if (launch->session_id == 0 ||
        launch->descriptor->resident_operand_count != 1 ||
        *static_cast<const std::int32_t*>(launch->resident_operands[0]) != 1) {
      return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
    }
    auto* ids = static_cast<std::uint32_t*>(launch->outputs[0]);
    auto* weights = static_cast<float*>(launch->outputs[1]);
    for (std::size_t token = 0; token < launch->tokens; ++token) {
      const auto first = token % 2 == 0 ? 1U : 2U;
      const auto second = token % 2 == 0 ? 2U : 1U;
      ids[token * 2] = first;
      ids[token * 2 + 1] = second;
      weights[token * 2] = 0.75F;
      weights[token * 2 + 1] = 0.25F;
    }
    if (plugin_context->route_failure == PluginContext::RouteFailure::duplicate) {
      ids[1] = ids[0];
    } else if (plugin_context->route_failure ==
               PluginContext::RouteFailure::outside) {
      ids[1] = 99;
    }
    plugin_context->route_failure = PluginContext::RouteFailure::none;
    plugin_context->trace->push(20);
  } else if (operation == "test.copy.second") {
    const auto bias = *static_cast<const std::int32_t*>(launch->resident_operands[0]);
    auto* output = static_cast<std::int32_t*>(launch->outputs[0]);
    const auto* input = static_cast<const std::int32_t*>(launch->inputs[0]);
    for (std::size_t token = 0; token < launch->tokens; ++token) {
      output[token] = input[token] + bias;
    }
    plugin_context->trace->push(30);
  } else if (operation == "test.route.second") {
    if (launch->session_id == 0 ||
        launch->descriptor->resident_operand_count != 1 ||
        *static_cast<const std::int32_t*>(launch->resident_operands[0]) != 1) {
      return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
    }
    auto* ids = static_cast<std::uint32_t*>(launch->outputs[0]);
    auto* weights = static_cast<float*>(launch->outputs[1]);
    for (std::size_t token = 0; token < launch->tokens; ++token) {
      ids[token * 2] = token % 2 == 0 ? 3U : 4U;
      ids[token * 2 + 1] = token % 2 == 0 ? 4U : 3U;
      weights[token * 2] = 0.6F;
      weights[token * 2 + 1] = 0.4F;
    }
    plugin_context->trace->push(40);
  } else if (operation == "test.finish") {
    auto* output = static_cast<std::int32_t*>(launch->outputs[0]);
    const auto* input = static_cast<const std::int32_t*>(launch->inputs[0]);
    for (std::size_t token = 0; token < launch->tokens; ++token) {
      output[token] = input[token];
    }
    plugin_context->trace->push(50);
  } else {
    return static_cast<std::int32_t>(
        mirage::KernelStatusV1::incompatible_descriptor);
  }
  return static_cast<std::int32_t>(mirage::KernelStatusV1::success);
}

std::int32_t launch_resident(void* input, const mirage::ResidentLaunchV1* launch) {
  const auto* instance = static_cast<const PluginInstance*>(input);
  if (instance != nullptr && instance->context->deferred_platform != nullptr) {
    return instance->context->deferred_platform->enqueue(input, launch,
                                                        execute_resident);
  }
  return execute_resident(input, launch);
}

BufferSpec buffer(std::string id, const BufferStorage storage,
                  const mirage::ScalarType dtype, const std::size_t bytes,
                  const std::int64_t extent, const std::size_t through) {
  return BufferSpec{std::move(id),
                    storage,
                    dtype,
                    1,
                    {extent, 0, 0, 0},
                    {1, 0, 0, 0},
                    bytes,
                    4,
                    0,
                    through};
}

BufferSpec routed_buffer(std::string id, const mirage::ScalarType dtype,
                         const std::size_t through) {
  return BufferSpec{std::move(id),
                    BufferStorage::scratch,
                    dtype,
                    2,
                    {2, 2, 0, 0},
                    {2, 1, 0, 0},
                    4 * sizeof(std::uint32_t),
                    4,
                    0,
                    through};
}

NodeSpec node(std::string id, const NodeKind kind, std::string operation,
              std::string kernel, std::vector<std::size_t> dependencies,
              std::vector<std::size_t> inputs,
              std::vector<std::size_t> outputs,
              std::vector<std::size_t> state = {},
              std::vector<std::size_t> operands = {}) {
  return NodeSpec{std::move(id),
                  kind,
                  std::move(operation),
                  std::move(kernel),
                  std::move(dependencies),
                  std::move(inputs),
                  std::move(outputs),
                  std::move(state),
                  std::move(operands),
                  32,
                  16};
}

ActivatedModel make_model() {
  auto resident = std::make_shared<std::array<std::int32_t, 1>>();
  (*resident)[0] = 1;
  PlanSpec plan;
  plan.target_sm = "sm_test";
  plan.max_sessions = 2;
  plan.max_positions = 4;
  plan.buffers = {
      buffer("test.input", BufferStorage::input, mirage::ScalarType::int32, 8, 2,
             0),
      buffer("test.state", BufferStorage::session_state,
             mirage::ScalarType::int32, 4, 1, 6),
      buffer("test.hidden.0", BufferStorage::scratch,
             mirage::ScalarType::int32, 8, 2, 2),
      routed_buffer("test.ids.0", mirage::ScalarType::int32, 2),
      routed_buffer("test.weights.0", mirage::ScalarType::fp32, 2),
      buffer("test.hidden.1", BufferStorage::scratch,
             mirage::ScalarType::int32, 8, 2, 3),
      buffer("test.hidden.2", BufferStorage::scratch,
             mirage::ScalarType::int32, 8, 2, 5),
      routed_buffer("test.ids.1", mirage::ScalarType::int32, 5),
      routed_buffer("test.weights.1", mirage::ScalarType::fp32, 5),
      buffer("test.hidden.3", BufferStorage::scratch,
             mirage::ScalarType::int32, 8, 2, 6),
      buffer("test.output", BufferStorage::output, mirage::ScalarType::int32, 8,
             2, 7),
  };
  plan.resident_operands = {ResidentOperandSpec{
      "test.bias", 0, sizeof(std::int32_t), mirage::ScalarType::int32, 1,
      {1, 0, 0, 0}, {1, 0, 0, 0}}};
  plan.nodes = {
      node("test.node.0", NodeKind::resident, "test.copy.first",
           "test.kernel.resident", {}, {0}, {2}, {1}, {0}),
      node("test.node.1", NodeKind::router, "test.route.first",
           "test.kernel.router.0", {0}, {2}, {3, 4}, {}, {0}),
      node("test.node.2", NodeKind::routed_expert, "test.expert.first",
           "test.kernel.expert", {1}, {2, 3, 4}, {5}),
      node("test.node.3", NodeKind::resident, "test.copy.second",
           "test.kernel.resident", {2}, {5}, {6}, {}, {0}),
      node("test.node.4", NodeKind::router, "test.route.second",
           "test.kernel.router.1", {3}, {6}, {7, 8}, {}, {0}),
      node("test.node.5", NodeKind::routed_expert, "test.expert.second",
           "test.kernel.expert", {4}, {6, 7, 8}, {9}),
      node("test.node.6", NodeKind::resident, "test.finish",
           "test.kernel.finish", {5}, {9}, {10}),
  };
  plan.routed_domains = {
      RoutedDomainSpec{"test.domain.0", 7, 1, 2, 3, 4, 1, 2, 2,
                       "test.kernel.expert", "test.quantization", 0},
      RoutedDomainSpec{"test.domain.1", 11, 4, 5, 7, 8, 3, 2, 2,
                       "test.kernel.expert", "test.quantization", 0},
  };
  plan.output_buffers = {10};
  return ActivatedModel{
      std::move(plan),
      ResidentImage{resident->data(), sizeof(*resident),
                    std::shared_ptr<const void>(resident, resident->data())}};
}

struct Fixture {
  Fixture() : platform(std::make_shared<SyntheticPlatform>()),
              store(std::make_shared<SyntheticExpertStore>(
                  "test.kernel.expert", "test.quantization", 2, trace)) {
    context.trace = &trace;
    const std::array<const char*, 4> kernels{
        "test.kernel.resident", "test.kernel.router.0",
        "test.kernel.router.1", "test.kernel.finish"};
    registry.register_resident_plugin(mirage::ResidentKernelPluginV1{
        mirage::kernel_plugin_abi_v1, "test.plugin.resident", kernels.data(),
        kernels.size(), validate_resident, create_resident, destroy_resident,
        launch_resident, true}, context_owner);
  }

  std::unique_ptr<ModelRuntime> activate(ActivatedModel model = make_model()) {
    std::vector<std::shared_ptr<ExpertStorePort>> stores{store};
    return ModelRuntime::activate(std::move(model), registry, platform,
                                  std::move(stores));
  }

  Trace trace;
  std::shared_ptr<PluginContext> context_owner = std::make_shared<PluginContext>();
  PluginContext& context = *context_owner;
  std::shared_ptr<SyntheticPlatform> platform;
  std::shared_ptr<SyntheticExpertStore> store;
  mirage::KernelRegistry registry;
};

void put_input(candidate::ModelSession& session, const std::int32_t value) {
  auto view = session.input(0);
  require(view.device != nullptr && view.bytes >= sizeof(value) &&
              view.rank == 1 && view.shape[0] == 2 &&
              view.element_strides[0] == 1,
          "input view differs");
  *static_cast<std::int32_t*>(view.device) = value;
}

void put_inputs(candidate::ModelSession& session,
                const std::array<std::int32_t, 2>& values) {
  auto view = session.input(0);
  require(view.device != nullptr && view.bytes == sizeof(values),
          "batched input view differs");
  std::memcpy(view.device, values.data(), sizeof(values));
}

std::int32_t get_output(candidate::ModelSession& session) {
  auto view = session.output(0);
  require(view.device != nullptr && view.bytes >= sizeof(std::int32_t),
          "output view differs");
  return *static_cast<const std::int32_t*>(view.device);
}


std::array<std::int32_t, 2> get_outputs(candidate::ModelSession& session) {
  auto view = session.output(0);
  require(view.device != nullptr && view.bytes ==
                                      2 * sizeof(std::int32_t),
          "batched output view differs");
  std::array<std::int32_t, 2> values{};
  std::memcpy(values.data(), view.device, sizeof(values));
  return values;
}

void require_trace(const Trace& trace) {
  const std::array expected{10, 20, 107, 30, 40, 111, 50};
  require(trace.count == expected.size(), "Plan launch count differs");
  for (std::size_t index = 0; index < expected.size(); ++index) {
    require(trace.entries[index] == expected[index], "Plan order differs");
  }
}

// resident_view(): the Plan's Resident operand exactly as the Plugins get it
// (image base + offset, descriptor fields); an unknown view id is rejected.
void test_resident_view_resolves_plan_operands() {
  Fixture fixture;
  auto runtime = fixture.activate();
  const auto view = runtime->resident_view("test.bias");
  require(view.device != nullptr && view.host == nullptr && view.bytes == sizeof(std::int32_t) &&
              view.dtype == mirage::ScalarType::int32 && view.rank == 1 && view.shape[0] == 1 &&
              view.element_strides[0] == 1 && *static_cast<const std::int32_t*>(view.device) == 1,
          "resident_view differs from the Plan operand");
  require_runtime_error([&] { static_cast<void>(runtime->resident_view("test.missing")); },
                        ModelRuntimeErrorCode::invalid_plan, "resident_view accepted an unknown view",
                        "test.missing");
}

void test_multi_token_route_order_and_stable_unique_demand() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  put_inputs(session, {10, 20});
  forbid_heap.store(true, std::memory_order_release);
  session.run(2);
  forbid_heap.store(false, std::memory_order_release);
  require(get_outputs(session) == std::array<std::int32_t, 2>{22, 32},
          "multi-token routed output differs");
  require_trace(fixture.trace);
  require(fixture.store->faults() == 4 && fixture.store->hits() == 0 &&
              fixture.store->launches() == 2 &&
              fixture.store->stable_unique_acquires() == 2 &&
              fixture.store->observed_cross_token_reuse() &&
              fixture.store->active_leases() == 0,
          "route-order/stable-unique batch contract differs");
  require(session.snapshot().position == 2,
          "multi-token position advancement differs");
}

void test_state_only_prefix_keeps_routed_state_and_skips_output_suffix() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  require(session.supports_state_only(),
          "Plan output-only suffix was not admitted");
  put_inputs(session, {10, 20});
  forbid_heap.store(true, std::memory_order_release);
  session.run_state_only(2);
  forbid_heap.store(false, std::memory_order_release);
  const std::array prefix{10, 20, 107, 30, 40, 111};
  require(fixture.trace.count == prefix.size() &&
              session.snapshot().position == 2 &&
              fixture.store->launches() == 2,
          "state-only step skipped routed state or committed an output node");
  for (std::size_t index = 0; index < prefix.size(); ++index)
    require(fixture.trace.entries[index] == prefix[index],
            "state-only Plan prefix differs");
  fixture.trace.clear();
  put_inputs(session, {10, 20});
  session.run(2);
  require(session.snapshot().position == 4 &&
              fixture.store->launches() == 4,
          "full step after state-only Prefill differs");
  require_trace(fixture.trace);
}

void test_state_only_chunk_commits_positions_after_one_prefix() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  put_inputs(session, {10, 20});
  session.run_state_only_chunk(3);
  const std::array prefix{10, 20, 107, 30, 40, 111};
  require(fixture.trace.count == prefix.size() && session.snapshot().position == 3 &&
              fixture.store->launches() == 2,
          "chunk step did not run the one-token state-only prefix once");
  for (std::size_t index = 0; index < prefix.size(); ++index)
    require(fixture.trace.entries[index] == prefix[index], "chunk Plan prefix differs");
  require_runtime_error([&] { session.run_state_only_chunk(2); },
                        ModelRuntimeErrorCode::position_overflow,
                        "chunk commit beyond the maximum position was admitted");
  require(session.snapshot().position == 3 && session.snapshot().poisoned,
          "rejected chunk changed the committed position");
  session.reset();
  require_runtime_error([&] { session.run_state_only_chunk(0); },
                        ModelRuntimeErrorCode::position_overflow,
                        "an empty chunk commit was admitted");
}

void test_state_only_rejects_cross_step_output_dependency() {
  Fixture fixture;
  auto model = make_model();
  model.plan.nodes[0].inputs.push_back(10);
  auto runtime = fixture.activate(std::move(model));
  auto session = runtime->open_session();
  require(!session.supports_state_only(),
          "cross-step output read was misclassified as a terminal suffix");
  require_runtime_error([&] { session.run_state_only(1); },
                        ModelRuntimeErrorCode::invalid_plan,
                        "state-only execution admitted a prior-step output dependency");
  require(session.snapshot().position == 0 && !session.snapshot().poisoned,
          "rejected state-only call changed Session state");
}

void test_two_layer_cold_and_warm_lifecycle() {
  Fixture fixture;
  auto runtime = fixture.activate();
  const auto allocation_calls = fixture.platform->allocation_calls();
  const auto activation = runtime->snapshot();
  require(activation.max_sessions == 2 && activation.active_sessions == 0 &&
              activation.reserved_session_bytes > 0,
          "Runtime activation snapshot differs");
  auto session = runtime->open_session();
  put_input(session, 10);
  forbid_heap.store(true, std::memory_order_release);
  session.run(1);
  forbid_heap.store(false, std::memory_order_release);
  require(get_output(session) == 22, "cold execution output differs");
  require_trace(fixture.trace);
  require(fixture.store->faults() == 4 && fixture.store->hits() == 0 &&
              fixture.store->active_leases() == 0,
          "cold Expert Fault accounting differs");
  require(session.snapshot().position == 1 && !session.snapshot().poisoned,
          "cold session state differs");

  fixture.trace.clear();
  put_input(session, 10);
  forbid_heap.store(true, std::memory_order_release);
  session.run(1);
  forbid_heap.store(false, std::memory_order_release);
  require(get_output(session) == 23, "warm execution output differs");
  require_trace(fixture.trace);
  require(fixture.store->faults() == 4 && fixture.store->hits() == 4 &&
              fixture.store->active_leases() == 0,
          "warm Expert hit accounting differs");
  require(fixture.platform->allocation_calls() == allocation_calls,
          "online execution allocated platform memory");

  session.reset();
  fixture.trace.clear();
  put_input(session, 10);
  session.run(1);
  require(get_output(session) == 22 && session.snapshot().position == 1,
          "session reset did not clear state/position");
}

void test_multiple_opaque_expert_pools() {
  Fixture fixture;
  auto second_store = std::make_shared<SyntheticExpertStore>(
      "test.kernel.expert.alternate", "test.quantization.alternate", 2,
      fixture.trace);
  auto model = make_model();
  model.plan.nodes[5].kernel_id = "test.kernel.expert.alternate";
  model.plan.routed_domains[1].expert_kernel_id =
      "test.kernel.expert.alternate";
  model.plan.routed_domains[1].quantization_id =
      "test.quantization.alternate";
  model.plan.routed_domains[1].expert_pool = 1;
  std::vector<std::shared_ptr<ExpertStorePort>> stores{fixture.store,
                                                       second_store};
  auto runtime = ModelRuntime::activate(std::move(model), fixture.registry,
                                        fixture.platform, std::move(stores));
  auto session = runtime->open_session();
  put_input(session, 10);
  session.run(1);
  require_trace(fixture.trace);
  require(fixture.store->faults() == 2 && second_store->faults() == 2 &&
              fixture.store->active_leases() == 0 &&
              second_store->active_leases() == 0,
          "opaque Expert-pool dispatch differs");
}

void test_same_contract_independent_expert_pools() {
  Fixture fixture;
  auto second_store = std::make_shared<SyntheticExpertStore>(
      "test.kernel.expert", "test.quantization", 2, fixture.trace);
  auto model = make_model();
  model.plan.routed_domains[1].expert_pool = 1;
  std::vector<std::shared_ptr<ExpertStorePort>> stores{fixture.store,
                                                       second_store};
  auto runtime = ModelRuntime::activate(std::move(model), fixture.registry,
                                        fixture.platform, std::move(stores));
  auto session = runtime->open_session();
  put_input(session, 10);
  session.run(1);
  require_trace(fixture.trace);
  require(fixture.store->faults() == 2 && second_store->faults() == 2 &&
              fixture.store->launches() == 1 &&
              second_store->launches() == 1 &&
              fixture.store->active_leases() == 0 &&
              second_store->active_leases() == 0,
          "same-contract Expert pools were not independently dispatched");
}

void test_session_capacity_and_repeated_lifetime() {
  auto platform = std::shared_ptr<SyntheticPlatform>();
  {
    Fixture fixture;
    platform = fixture.platform;
    auto runtime = fixture.activate();
    const auto allocation_calls = platform->allocation_calls();
    const auto active_allocations = platform->active_allocations();
    {
      auto first = runtime->open_session();
      auto second = runtime->open_session();
      require_runtime_error(
          [&] { static_cast<void>(runtime->open_session()); },
          ModelRuntimeErrorCode::resource_exhausted,
          "session capacity exhaustion did not fail closed");
    }
    for (std::size_t iteration = 0; iteration < 1000; ++iteration) {
      auto session = runtime->open_session();
      if (iteration == 0) {
        put_input(session, 1);
        session.run(1);
      }
    }
    require(runtime->snapshot().active_sessions == 0,
            "session slots leaked across lifetimes");
    require(platform->allocation_calls() == allocation_calls &&
                platform->active_allocations() == active_allocations &&
                fixture.store->active_leases() == 0,
            "session lifecycle grew bounded resources");
  }
  require(platform->active_allocations() == 0 && platform->active_bytes() == 0 &&
              platform->active_streams() == 0 && platform->active_events() == 0,
          "Runtime destruction leaked platform resources");
}

void test_reset_resource_stability() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  put_input(session, 1);

  const auto allocation_calls = fixture.platform->allocation_calls();
  const auto active_allocations = fixture.platform->active_allocations();
  const auto active_bytes = fixture.platform->active_bytes();
  const auto active_streams = fixture.platform->active_streams();
  const auto active_events = fixture.platform->active_events();

  for (std::size_t iteration = 0; iteration < 1000; ++iteration) {
    forbid_heap.store(true, std::memory_order_release);
    session.reset();
    forbid_heap.store(false, std::memory_order_release);
  }

  for (std::size_t iteration = 0; iteration < 1000; ++iteration) {
    fixture.store->fail_next(StoreFailure::launch);
    require_runtime_error([&] { session.run(1); },
                          ModelRuntimeErrorCode::launch_failure,
                          "repeated injected run failure mapped incorrectly");
    require(session.snapshot().poisoned &&
                fixture.store->active_leases() == 0,
            "repeated failed run retained a Lease or reusable session");
    forbid_heap.store(true, std::memory_order_release);
    session.reset();
    forbid_heap.store(false, std::memory_order_release);
  }

  fixture.platform->fail_next_zero();
  require_runtime_error([&] { session.reset(); },
                        ModelRuntimeErrorCode::launch_failure,
                        "failed reset mapped incorrectly");
  require(session.snapshot().poisoned &&
              fixture.store->active_leases() == 0,
          "failed reset left a reusable session or active Lease");
  forbid_heap.store(true, std::memory_order_release);
  session.reset();
  forbid_heap.store(false, std::memory_order_release);

  require(fixture.platform->allocation_calls() == allocation_calls &&
              fixture.platform->active_allocations() == active_allocations &&
              fixture.platform->active_bytes() == active_bytes &&
              fixture.platform->active_streams() == active_streams &&
              fixture.platform->active_events() == active_events &&
              fixture.store->active_leases() == 0,
          "reset or failure-reset grew bounded Runtime resources");
  require(!session.snapshot().poisoned && session.snapshot().position == 0,
          "failed reset did not recover to a clean bounded session");
  const auto metrics = runtime->snapshot();
  require(metrics.failed_steps == 1000 && metrics.cancellations == 0,
          "failure-reset loop produced inconsistent Runtime metrics");
}

void test_activation_and_session_publication_are_atomic() {
  {
    Fixture fixture;
    fixture.platform->fail_allocation(2);
    require_runtime_error([&] { static_cast<void>(fixture.activate()); },
                          ModelRuntimeErrorCode::resource_exhausted,
                          "partial activation allocation was published");
    require(fixture.platform->active_allocations() == 0 &&
                fixture.platform->active_streams() == 0 &&
                fixture.platform->active_events() == 0,
            "partial activation resources were not rolled back");
  }
  {
    Fixture fixture;
    auto runtime = fixture.activate();
    fixture.platform->fail_next_zero();
    require_runtime_error([&] { static_cast<void>(runtime->open_session()); },
                          ModelRuntimeErrorCode::launch_failure,
                          "failed state initialization published a session");
    require(runtime->snapshot().active_sessions == 0,
            "failed session publication retained its slot");
    auto session = runtime->open_session();
    require(session.snapshot().position == 0 && !session.snapshot().poisoned,
            "session slot did not recover after initialization failure");
  }
}

void test_shutdown_cannot_publish_an_initializing_session() {
  Fixture fixture;
  auto model = make_model();
  model.plan.buffers[1].storage = BufferStorage::scratch;
  model.plan.nodes[0].mutable_state.clear();
  auto runtime = fixture.activate(std::move(model));
  fixture.store->block_next_release();

  bool opened = false;
  std::exception_ptr result;
  std::thread opener([&] {
    try {
      auto session = runtime->open_session();
      opened = true;
    } catch (...) {
      result = std::current_exception();
    }
  });
  fixture.store->wait_until_release_blocked();
  require(runtime->snapshot().active_sessions == 0,
          "initializing ModelSession was visible before publication");
  runtime->shutdown();
  fixture.store->allow_release();
  opener.join();

  require(!opened && result != nullptr,
          "shutdown published an initializing ModelSession");
  try {
    std::rethrow_exception(result);
  } catch (const ModelRuntimeError& error) {
    require(error.code() == ModelRuntimeErrorCode::shutting_down,
            "initializing-session shutdown returned the wrong error");
  }
  require(runtime->snapshot().active_sessions == 0,
          "shutdown retained a partially published ModelSession");
}

void test_store_failures_poison_and_release() {
  const std::array cases{
      std::pair{StoreFailure::no_victim,
                ModelRuntimeErrorCode::resource_exhausted},
      std::pair{StoreFailure::io, ModelRuntimeErrorCode::io_failure},
      std::pair{StoreFailure::stale, ModelRuntimeErrorCode::stale_generation},
      std::pair{StoreFailure::launch, ModelRuntimeErrorCode::launch_failure},
  };
  for (const auto& [failure, expected] : cases) {
    Fixture fixture;
    auto runtime = fixture.activate();
    auto session = runtime->open_session();
    put_input(session, 4);
    fixture.store->fail_next(failure);
    require_runtime_error([&] { session.run(1); }, expected,
                          "Expert failure mapping differs");
    require(session.snapshot().position == 0 && session.snapshot().poisoned &&
                fixture.store->active_leases() == 0,
            "Expert failure did not poison/rollback the session");
    require_runtime_error([&] { session.run(1); },
                          ModelRuntimeErrorCode::poisoned_session,
                          "poisoned session was reused");
    session.reset();
    put_input(session, 4);
    session.run(1);
    require(session.snapshot().position == 1,
            "reset session did not recover from Expert failure");
  }
}

void test_error_translation_oom_still_retires_leases() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  put_input(session, 4);
  const auto quiesces = fixture.platform->quiesces();
  fixture.store->fail_next(StoreFailure::diagnostic_oom);
  bool allocation_failed = false;
  try {
    session.run(1);
  } catch (const std::bad_alloc&) {
    allocation_failed = true;
  }
  forbid_heap.store(false, std::memory_order_release);
  require(allocation_failed, "diagnostic allocation failure was not injected");
  require(session.snapshot().position == 0 && session.snapshot().poisoned &&
              fixture.store->active_leases() == 0 &&
              fixture.platform->quiesces() == quiesces + 1 &&
              runtime->snapshot().failed_steps == 1,
          "error translation OOM skipped quiesce, Lease retirement or poisoning");
  require_runtime_error([&] { session.run(1); },
                        ModelRuntimeErrorCode::poisoned_session,
                        "diagnostic OOM left a reusable session");
  session.reset();
  put_input(session, 4);
  session.run(1);
  require(get_output(session) == 16 && session.snapshot().position == 1,
          "reset failed to recover after diagnostic OOM");
}

void test_platform_and_plugin_failures() {
  {
    Fixture fixture;
    auto runtime = fixture.activate();
    auto session = runtime->open_session();
    fixture.context.fail_resident = true;
    put_input(session, 2);
    require_runtime_error([&] { session.run(1); },
                          ModelRuntimeErrorCode::launch_failure,
                          "Resident launch failure mapping differs",
                          "node=test.node.3, operation=test.copy.second, "
                          "kernel=test.kernel.resident");
    require(session.snapshot().position == 0 && session.snapshot().poisoned &&
                fixture.store->active_leases() == 0,
            "Resident launch failure did not fail closed");
  }
  {
    Fixture fixture;
    auto runtime = fixture.activate();
    auto session = runtime->open_session();
    fixture.platform->fail_next_wait();
    put_input(session, 2);
    require_runtime_error([&] { session.run(1); },
                          ModelRuntimeErrorCode::launch_failure,
                          "completion failure mapping differs");
    require(session.snapshot().position == 0 && session.snapshot().poisoned,
            "completion failure advanced a session");
  }
}

void test_resident_plugin_status_mapping() {
  const std::array cases{
      std::pair{static_cast<std::int32_t>(
                    mirage::KernelStatusV1::invalid_launch),
                ModelRuntimeErrorCode::unsupported_plugin},
      std::pair{static_cast<std::int32_t>(
                    mirage::KernelStatusV1::incompatible_descriptor),
                ModelRuntimeErrorCode::unsupported_plugin},
      std::pair{static_cast<std::int32_t>(
                    mirage::KernelStatusV1::launch_failure),
                ModelRuntimeErrorCode::launch_failure},
      std::pair{std::int32_t{99}, ModelRuntimeErrorCode::unsupported_plugin},
  };
  for (const auto& [status, expected] : cases) {
    Fixture fixture;
    auto runtime = fixture.activate();
    auto session = runtime->open_session();
    fixture.context.resident_status = status;
    put_input(session, 2);
    require_runtime_error([&] { session.run(1); }, expected,
                          "Resident Plugin status mapping differs");
    require(session.snapshot().position == 0 && session.snapshot().poisoned &&
                fixture.store->active_leases() == 0,
            "Resident Plugin status did not fail closed");
  }
}

void test_invalid_routes_fail_before_acquire() {
  const std::array failures{PluginContext::RouteFailure::duplicate,
                            PluginContext::RouteFailure::outside};
  for (const auto failure : failures) {
    Fixture fixture;
    auto runtime = fixture.activate();
    auto session = runtime->open_session();
    fixture.context.route_failure = failure;
    put_input(session, 2);
    require_runtime_error([&] { session.run(1); },
                          ModelRuntimeErrorCode::invalid_route,
                          "invalid Router Demand Set was accepted");
    require(session.snapshot().position == 0 && session.snapshot().poisoned &&
                fixture.store->faults() == 0 &&
                fixture.store->active_leases() == 0,
            "invalid Router output reached Expert acquisition");
  }
}

void test_cancellation_and_shutdown() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  put_input(session, 3);
  fixture.platform->block_wait();
  std::exception_ptr result;
  std::thread runner([&] {
    try {
      session.run(1);
    } catch (...) {
      result = std::current_exception();
    }
  });
  fixture.platform->wait_until_blocked();
  session.cancel();
  runner.join();
  fixture.platform->unblock_wait();
  require(result != nullptr, "cancelled run returned success");
  try {
    std::rethrow_exception(result);
  } catch (const ModelRuntimeError& error) {
    require(error.code() == ModelRuntimeErrorCode::cancelled,
            "cancelled run returned the wrong error");
  }
  require(session.snapshot().position == 0 && session.snapshot().poisoned &&
              fixture.store->active_leases() == 0,
          "cancelled run retained state or Leases");
  require(runtime->snapshot().cancellations == 1,
          "cancellation metric differs");

  runtime->shutdown();
  require_runtime_error([&] { session.reset(); },
                        ModelRuntimeErrorCode::shutting_down,
                        "session reset ignored Runtime shutdown");
  require_runtime_error([&] { static_cast<void>(runtime->open_session()); },
                        ModelRuntimeErrorCode::shutting_down,
                        "Runtime shutdown accepted a new session");
}

void test_shutdown_precedes_cancel_for_an_active_run() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  put_input(session, 3);
  fixture.platform->block_wait();

  std::exception_ptr result;
  std::thread runner([&] {
    try {
      session.run(1);
    } catch (...) {
      result = std::current_exception();
    }
  });
  fixture.platform->wait_until_blocked();
  runtime->shutdown();
  runner.join();
  fixture.platform->unblock_wait();

  require(result != nullptr, "shutdown-interrupted run returned success");
  try {
    std::rethrow_exception(result);
  } catch (const ModelRuntimeError& error) {
    require(error.code() == ModelRuntimeErrorCode::shutting_down,
            "shutdown did not take precedence over session cancellation");
  }
  const auto runtime_state = runtime->snapshot();
  require(runtime_state.failed_steps == 1 &&
              runtime_state.cancellations == 0,
          "shutdown-interrupted run used cancellation metrics");
  require(session.snapshot().position == 0 && session.snapshot().poisoned &&
              fixture.store->active_leases() == 0,
          "shutdown-interrupted run retained state or Leases");
}

void test_shutdown_precedes_store_cancellation() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  put_input(session, 3);
  fixture.store->block_next_acquire();

  std::exception_ptr result;
  std::thread runner([&] {
    try {
      session.run(1);
    } catch (...) {
      result = std::current_exception();
    }
  });
  fixture.store->wait_until_acquire_blocked();
  runtime->shutdown();
  runner.join();

  require(result != nullptr,
          "shutdown-interrupted Expert acquisition returned success");
  try {
    std::rethrow_exception(result);
  } catch (const ModelRuntimeError& error) {
    require(error.code() == ModelRuntimeErrorCode::shutting_down,
            "Expert cancellation took precedence over Runtime shutdown");
  }
  const auto runtime_state = runtime->snapshot();
  require(runtime_state.failed_steps == 1 &&
              runtime_state.cancellations == 0 &&
              fixture.store->active_leases() == 0,
          "shutdown-interrupted Expert acquisition used inconsistent cleanup");
}

void test_runtime_restart_and_session_outlives_handle() {
  std::shared_ptr<SyntheticPlatform> first_platform;
  candidate::ModelSession retained_session;
  {
    Fixture fixture;
    first_platform = fixture.platform;
    {
      auto runtime = fixture.activate();
      retained_session = runtime->open_session();
      put_input(retained_session, 3);
    }
    require(first_platform->active_allocations() != 0,
            "live ModelSession did not retain Runtime resources");
    require_runtime_error([&] { retained_session.run(1); },
                          ModelRuntimeErrorCode::shutting_down,
                          "orphaned session ignored Runtime shutdown");
    retained_session = candidate::ModelSession{};
    require(first_platform->active_allocations() == 0 &&
                first_platform->active_streams() == 0 &&
                first_platform->active_events() == 0,
            "last session did not retire Runtime resources");
  }

  Fixture restarted;
  auto runtime = restarted.activate();
  auto session = runtime->open_session();
  put_input(session, 3);
  session.run(1);
  require(get_output(session) == 15,
          "clean Runtime reactivation produced a different result");
}

void test_plugin_and_routed_contract_gaps_fail_closed() {
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.nodes[0].kernel_id = "test.kernel.missing";
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::unsupported_plugin,
                          "missing Resident Plugin was accepted");
    require(fixture.platform->active_allocations() == 0,
            "Plugin rejection occurred after resource publication");
  }
  {
    Fixture fixture;
    fixture.store->reject_node_validation();
    require_runtime_error([&] { static_cast<void>(fixture.activate()); },
                          ModelRuntimeErrorCode::unsupported_plugin,
                          "routed Expert Plugin rejection was ignored");
    require(fixture.platform->active_allocations() == 0,
            "routed Plugin rejection occurred after resource publication");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.nodes[2].inputs = {2};
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "routed-node route inputs were silently dropped");
    require(fixture.platform->active_allocations() == 0,
            "routed contract rejection occurred after resource publication");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.buffers[3].element_strides[0] = 1;
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "non-row-major route-ID view was accepted");
    require(fixture.platform->active_allocations() == 0,
            "stride rejection occurred after resource publication");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.buffers[3].dtype = mirage::ScalarType::fp32;
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "non-int32 route IDs were accepted");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.buffers[4].dtype = mirage::ScalarType::int32;
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "non-fp32 route weights were accepted");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.buffers[3].bytes -= sizeof(std::uint32_t);
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "undersized route-ID payload was accepted");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.buffers[4].bytes -= sizeof(float);
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "undersized route-weight payload was accepted");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.routed_domains[1].domain_id =
        model.plan.routed_domains[0].domain_id;
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "duplicate routed domain ID was accepted");
  }
}

void test_generic_physical_view_bounds_fail_closed() {
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.buffers[0].dtype = mirage::ScalarType::unknown;
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "unknown buffer scalar type was accepted");
    require(fixture.platform->active_allocations() == 0,
            "unknown buffer dtype was rejected after allocation");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.resident_operands[0].dtype = mirage::ScalarType::unknown;
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "unknown Resident scalar type was accepted");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.buffers[0].element_strides[0] = 2;
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "undersized strided buffer was accepted");
  }
  {
    Fixture fixture;
    auto model = make_model();
    auto& operand = model.plan.resident_operands[0];
    operand.shape[0] = 2;
    operand.element_strides[0] = 2;
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "undersized strided Resident view was accepted");
  }
  {
    Fixture fixture;
    auto model = make_model();
    auto& buffer = model.plan.buffers[0];
    buffer.shape[0] = std::numeric_limits<std::int64_t>::max();
    buffer.element_strides[0] = std::numeric_limits<std::int64_t>::max();
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "physical-span multiplication overflow was accepted");
  }
  {
    Fixture fixture;
    auto model = make_model();
    auto& operand = model.plan.resident_operands[0];
    operand.rank = 2;
    operand.shape = {3, 2, 0, 0};
    operand.element_strides = {
        std::numeric_limits<std::int64_t>::max(), 2, 0, 0};
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "physical-span addition overflow was accepted");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.buffers.push_back(
        buffer("test.packed", BufferStorage::scratch,
               mirage::ScalarType::int4_packed, 2, 3, model.plan.nodes.size()));
    auto runtime = fixture.activate(std::move(model));
    require(runtime != nullptr, "valid odd-width packed int4 view was rejected");
  }
  {
    Fixture fixture;
    auto model = make_model();
    model.plan.buffers.push_back(
        buffer("test.packed", BufferStorage::scratch,
               mirage::ScalarType::nvfp4_packed, 1, 3,
               model.plan.nodes.size()));
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "undersized odd-width packed FP4 view was accepted");
  }
}

void test_resident_image_requires_retained_ownership() {
  Fixture fixture;
  auto model = make_model();
  const auto resident_owner = std::move(model.resident.owner);
  model.resident.owner = std::shared_ptr<const void>(
      std::shared_ptr<const void>{}, resident_owner.get());
  require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                        ModelRuntimeErrorCode::invalid_plan,
                        "Resident image accepted an alias without ownership");
  require(fixture.platform->active_allocations() == 0 && fixture.context.created == 0,
          "Unowned Resident image reached native activation");

  auto valid = make_model();
  valid.resident.owner = std::shared_ptr<const void>(valid.resident.owner, nullptr);
  auto runtime = fixture.activate(std::move(valid));
  auto session = runtime->open_session();
  put_input(session, 3);
  session.run(1);
  require(get_output(session) == 15,
          "Owning null alias failed to retain Resident storage");
}

void test_pointer_extent_wrap_is_rejected_before_slicing() {
  {
    Fixture fixture;
    auto model = make_model();
    // Keep a genuinely allocated pointer and owner. Lying only about the
    // extent exercises admission without making a deliberately invalid span
    // or dereferencing an invented near-UINTPTR_MAX address in the RED test.
    model.resident.bytes = SIZE_MAX;
    require_runtime_error([&] { static_cast<void>(fixture.activate(std::move(model))); },
                          ModelRuntimeErrorCode::invalid_plan,
                          "Resident pointer extent wrap was admitted");
    require(fixture.platform->active_allocations() == 0 && fixture.context.created == 0,
            "wrapped Resident image reached activation");
  }
  {
    Fixture fixture;
    fixture.platform->oversized_region();
    require_runtime_error([&] { static_cast<void>(fixture.activate()); },
                          ModelRuntimeErrorCode::resource_exhausted,
                          "session pointer extent wrap was admitted");
    require(fixture.platform->active_allocations() == 0 && fixture.platform->active_bytes() == 0,
            "wrapped session allocation leaked its real owner");
  }
}

void test_activation_owner_and_single_native_instance() {
  Fixture fixture;
  std::weak_ptr<PluginContext> owner = fixture.context_owner;
  auto runtime = fixture.activate();
  require(fixture.context.created == 1 && fixture.context.selected_nodes == 5,
          "Resident activation did not receive all five selected nodes once");
  fixture.registry = mirage::KernelRegistry{};
  fixture.context_owner.reset();
  require(!owner.expired(), "ModelRuntime borrowed Registry activation input");
  auto session = runtime->open_session();
  put_input(session, 3);
  session.run(1);
  require(get_output(session) == 15, "bound Resident instance did not execute");
  runtime.reset();
  require(!owner.expired() && fixture.context.destroyed == 0,
          "native instance retired before its final Session");
  session = candidate::ModelSession{};
  require(owner.expired(), "native activation input leaked after final Session");
  require(fixture.platform->active_allocations() == 0,
          "native activation lifetime leaked execution storage");
}

void test_independent_native_activations_and_rejection() {
  Fixture first;
  Fixture second;
  auto left = first.activate();
  auto right = second.activate();
  {
    auto a = left->open_session();
    auto b = right->open_session();
    put_input(a, 3);
    put_input(b, 3);
    a.run(1);
    require(first.trace.count != 0 && second.trace.count == 0,
            "same kernel ID shared a mutable activation selector");
    b.run(1);
    require(get_output(a) == 15 && get_output(b) == 15,
            "independent bound Plugins disagreed on synthetic output");
  }
  left.reset();
  right.reset();
  require(first.context.created == 1 && first.context.destroyed == 1 &&
              second.context.created == 1 && second.context.destroyed == 1,
          "native instances were not created/destroyed exactly once");
  Fixture rejected;
  rejected.context.reject_activation = true;
  require_runtime_error([&] { static_cast<void>(rejected.activate()); },
                        ModelRuntimeErrorCode::unsupported_plugin,
                        "native factory rejection was ignored");
  require(rejected.context.created == 0 &&
              rejected.platform->active_allocations() == 0,
          "failed native activation published execution resources");
}

void test_position_failure_requires_reset() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  put_input(session, 1);
  session.run(1);
  require_runtime_error([&] { session.run(3); },
                        ModelRuntimeErrorCode::position_overflow,
                        "compiled route-buffer token capacity was exceeded");
  require(session.snapshot().position == 1 && session.snapshot().poisoned,
          "position failure advanced or left session reusable");
  session.reset();
  put_inputs(session, {1, 2});
  session.run(2);
  session.run(2);
  require_runtime_error([&] { session.run(1); },
                        ModelRuntimeErrorCode::position_overflow,
                        "maximum session position was exceeded");
  require(session.snapshot().position == 4 && session.snapshot().poisoned,
          "position overflow changed the committed position");
}

void test_deferred_resident_arguments_and_completion_boundaries() {
  Fixture fixture;
  fixture.context.deferred_platform = fixture.platform.get();
  fixture.store->deferred_platform = fixture.platform.get();
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  const auto records = fixture.platform->records();
  put_inputs(session, {10, 20});
  forbid_heap.store(true, std::memory_order_release);
  session.run(2);
  forbid_heap.store(false, std::memory_order_release);
  require(get_outputs(session) == std::array<std::int32_t, 2>{22, 32},
          "deferred execution borrowed mutated arguments or returned before output");
  require_trace(fixture.trace);
  // Completions only where the host reads Router IDs and at return: a routed
  // node's Leases are released at the next completion, so the first Expert
  // launch stays queued behind the following Resident and Router nodes.
  require(fixture.platform->records() - records == 3 &&
              fixture.platform->peak_pending_launches() == 3 &&
              fixture.platform->pending_launches() == 0 &&
              !fixture.store->early_release_detected &&
              fixture.store->active_leases() == 0,
          "Resident fences were not coalesced at Router-read/return boundaries");

  session.reset();
  put_input(session, 5);
  fixture.platform->fail_next_record();
  const auto quiesces = fixture.platform->quiesces();
  require_runtime_error([&] { session.run(1); },
                        ModelRuntimeErrorCode::launch_failure,
                        "pending Resident completion error escaped");
  require(session.snapshot().poisoned && session.snapshot().position == 0 &&
              fixture.platform->quiesces() == quiesces + 1 &&
              fixture.platform->pending_launches() == 0 &&
              fixture.store->active_leases() == 0,
          "record failure freed still-borrowed launch storage");
  session.reset();
  put_input(session, 10);
  session.run(1);
  require(get_output(session) == 22 && fixture.platform->pending_launches() == 0,
          "reset reused launch storage before drain");

  session.reset();
  put_input(session, 10);
  const auto launches = fixture.store->launches();
  const auto drains = fixture.platform->quiesces();
  fixture.context.fail_resident = true; // Executes after the first queued Expert.
  require_runtime_error([&] { session.run(1); },
                        ModelRuntimeErrorCode::launch_failure,
                        "Resident failure after queued Expert was accepted");
  require(session.snapshot().poisoned && session.snapshot().position == 0 &&
              fixture.store->launches() == launches + 1 &&
              fixture.platform->quiesces() == drains + 1 &&
              fixture.platform->pending_launches() == 0 &&
              fixture.store->active_leases() == 0 && !fixture.store->early_release_detected,
          "post-Expert failure did not quiesce before releasing its Lease");
  session.reset();
  put_input(session, 10);
  session.run(1);
  require(get_output(session) == 22 && fixture.store->active_leases() == 0,
          "post-Expert failure contaminated reset");
}

void test_deferred_dense_tail_completes_without_caller_sync() {
  Fixture fixture;
  fixture.context.deferred_platform = fixture.platform.get();
  auto model = make_model();
  model.plan.nodes = {
      node("dense.first", NodeKind::resident, "test.copy.first",
           "test.kernel.resident", {}, {0}, {2}, {1}, {0}),
      node("dense.second", NodeKind::resident, "test.copy.second",
           "test.kernel.resident", {0}, {2}, {6}, {}, {0}),
      node("dense.last", NodeKind::resident, "test.finish",
           "test.kernel.finish", {1}, {6}, {10})};
  model.plan.routed_domains.clear();
  for (auto& buffer : model.plan.buffers) {
    buffer.live_from = 0;
    buffer.live_through = model.plan.nodes.size();
  }
  auto runtime = ModelRuntime::activate(std::move(model), fixture.registry,
                                        fixture.platform, {});
  auto session = runtime->open_session();
  put_inputs(session, {10, 20});
  const auto records = fixture.platform->records();
  forbid_heap.store(true, std::memory_order_release);
  session.run(2);
  forbid_heap.store(false, std::memory_order_release);
  require(get_outputs(session) == std::array<std::int32_t, 2>{12, 22} &&
              fixture.platform->records() == records + 1 &&
              fixture.platform->peak_pending_launches() == 3 &&
              fixture.platform->pending_launches() == 0,
          "dense-only run relies on the caller to complete its final region");
  session.reset();
  put_input(session, 10);
  fixture.platform->fail_next_wait();
  const auto quiesces = fixture.platform->quiesces();
  require_runtime_error([&] { session.run(1); },
                        ModelRuntimeErrorCode::launch_failure,
                        "dense final wait failure returned a successful result");
  require(session.snapshot().poisoned && session.snapshot().position == 0 &&
              fixture.platform->quiesces() == quiesces + 1 &&
              fixture.platform->pending_launches() == 0,
          "dense final failure did not drain every borrowed launch");
}

void test_device_route_region_consumes_deferred_router_and_checks_completion() {
  Fixture fixture;
  fixture.context.deferred_platform=fixture.platform.get();
  fixture.store->device_route_mode=true;fixture.store->device_platform=fixture.platform.get();
  auto runtime=fixture.activate();auto session=runtime->open_session();
  put_input(session,10);
  const auto records=fixture.platform->records();
  forbid_heap=true;session.run(1);forbid_heap=false;
  require(get_output(session)==22 && fixture.store->device_dispatches==2 &&
              fixture.store->device_completions==1 && fixture.platform->records()==records+1 &&
              fixture.store->faults()==0 && fixture.platform->pending_launches()==0,
          "prepared device routes were read on host or returned before device completion");
  require_trace(fixture.trace);
  session.reset();put_input(session,10);
  fixture.store->device_first_domain_only=true;fixture.store->device_semantic_failure=true;
  require_runtime_error([&]{session.run(1);},ModelRuntimeErrorCode::launch_failure,
                        "mixed legacy release discarded an earlier sticky device error");
  require(session.snapshot().poisoned && session.snapshot().position==0 &&
              fixture.platform->pending_launches()==0 && fixture.store->active_leases()==0,
          "device semantic failure committed state or retained in-flight work");
  session.reset();put_input(session,10);fixture.store->device_semantic_failure=false;
  session.run(1);require(get_output(session)==22,"reset did not recover device completion state");
  session.reset();put_inputs(session,{10,20});
  const auto dispatches=fixture.store->device_dispatches;
  session.run(2);
  require(get_outputs(session)==std::array<std::int32_t,2>{22,32} && fixture.store->device_dispatches==dispatches,
          "noneligible token shape failed to use normal exact demand");
}

void test_cancel_during_store_completion_cannot_commit_position() {
  Fixture fixture;
  auto runtime=fixture.activate();auto session=runtime->open_session();
  fixture.store->completion_context=&session;
  fixture.store->completion_action=[](void* p){static_cast<candidate::ModelSession*>(p)->cancel();};
  put_input(session,10);
  require_runtime_error([&]{session.run(1);},ModelRuntimeErrorCode::cancelled,
                        "cancellation during store completion committed a successful step");
  require(session.snapshot().position==0 && session.snapshot().poisoned &&
              runtime->snapshot().successful_steps==0,"completion cancellation advanced state");
  fixture.store->completion_action=nullptr;
  session.reset();put_input(session,10);session.run(1);
  require(get_output(session)==22,"cancelled store completion did not recover after reset");
  Fixture stopped;
  auto other=stopped.activate();auto child=other->open_session();
  stopped.store->completion_context=other.get();
  stopped.store->completion_action=[](void* p){static_cast<ModelRuntime*>(p)->shutdown();};
  put_input(child,10);
  require_runtime_error([&]{child.run(1);},ModelRuntimeErrorCode::shutting_down,
                        "shutdown during store completion committed a successful step");
  require(child.snapshot().position==0 && child.snapshot().poisoned,"completion shutdown advanced state");
}

void test_graph_preparation_rejects_unsupported_platform_without_mutation() {
  Fixture fixture;auto runtime=fixture.activate();auto session=runtime->open_session();
  const auto allocations=fixture.platform->allocation_calls();
  require_runtime_error([&]{session.prepare_device_graph();},ModelRuntimeErrorCode::unsupported_plugin,
                        "unsupported platform accepted native graph preparation");
  require(session.snapshot().position==0 && !session.snapshot().poisoned &&
              fixture.platform->allocation_calls()==allocations && runtime->snapshot().successful_steps==0,
          "rejected graph preparation mutated or allocated inference state");
  put_input(session,10);session.run(1);require(get_output(session)==22,"unsupported graph broke ordinary execution");
}

std::unique_ptr<ModelRuntime> graph_runtime(Fixture& fixture) {
  fixture.platform->graph_enabled=true;
  fixture.context.deferred_platform=fixture.platform.get();
  auto model=make_model();
  model.plan.nodes={
      node("dense.first",NodeKind::resident,"test.copy.first","test.kernel.resident",{}, {0},{2},{1},{0}),
      node("dense.second",NodeKind::resident,"test.copy.second","test.kernel.resident",{0},{2},{6},{},{0}),
      node("dense.last",NodeKind::resident,"test.finish","test.kernel.finish",{1},{6},{10})};
  model.plan.routed_domains.clear();
  for(auto& b:model.plan.buffers){b.live_from=0;b.live_through=model.plan.nodes.size();}
  return ModelRuntime::activate(std::move(model),fixture.registry,fixture.platform,{});
}

void test_graph_capture_replay_position_reset_and_lifetime() {
  Fixture fixture;auto runtime=graph_runtime(fixture);auto session=runtime->open_session();
  const auto allocations=fixture.platform->active_allocations();
  session.prepare_device_graph();
  require(session.snapshot().position==0 && runtime->snapshot().successful_steps==0 &&
              fixture.trace.count==0 && fixture.platform->graph_count==1 &&
              fixture.platform->active_allocations()==allocations+1,
          "capture executed a model step or failed to own its separate cursor");
  put_inputs(session,{10,20});session.run(2); // ordinary prefill must not corrupt captured arguments
  require(get_outputs(session)==std::array<std::int32_t,2>{12,22},"graph changed prefill");
  put_input(session,30);forbid_heap=true;session.run(1);forbid_heap=false;
  require(get_output(session)==33 && fixture.context.observed_positions[0]==2,
          "graph replay froze the first position or borrowed the prefill launch shape");
  put_input(session,40);session.run(1);
  require(get_output(session)==44 && fixture.context.observed_positions[1]==3,"second graph step lost KV position");
  session.reset();put_input(session,10);session.run(1);
  require(get_output(session)==12 && fixture.context.observed_positions[2]==0 &&
              fixture.platform->graph_launches==3,"reset did not reuse the graph with fresh state");
  runtime.reset();require(fixture.platform->graph_count==1 && fixture.context.destroyed==0,
                         "Runtime handle destruction retired an active Session graph");
  session=candidate::ModelSession{};
  require(fixture.platform->graph_count==0 && fixture.platform->graph_destroys==1 &&
              fixture.platform->active_allocations()==0 && fixture.context.destroyed==1,
          "Graph/cursor/modules did not retire in dependency order");
}

void test_graph_failure_cleanup_and_recovery() {
  {
    Fixture f;auto runtime=graph_runtime(f);auto session=runtime->open_session();
    const auto allocations=f.platform->active_allocations();f.platform->fail_graph_finish=true;
    require_runtime_error([&]{session.prepare_device_graph();},ModelRuntimeErrorCode::launch_failure,
                          "failed instantiate published a graph");
    require(!f.platform->capturing && !f.platform->graph_count &&
                f.platform->active_allocations()==allocations && session.snapshot().poisoned,
            "failed instantiate leaked capture or cursor");
    session.reset();f.platform->fail_graph_finish=false;session.prepare_device_graph();
    f.platform->fail_graph_launch=true;put_input(session,10);
    require_runtime_error([&]{session.run(1);},ModelRuntimeErrorCode::launch_failure,"failed graph launch committed");
    require(session.snapshot().position==0 && session.snapshot().poisoned,"failed graph launch advanced position");
    f.platform->fail_graph_launch=false;session.reset();put_input(session,10);session.run(1);
    require(get_output(session)==12,"reset did not recover graph launch failure");
    session.cancel();require_runtime_error([&]{session.run(1);},ModelRuntimeErrorCode::cancelled,
                                         "cancelled graph launched");
    require(f.platform->graph_launches==1,"cancellation enqueued another graph");
  }
  {
    Fixture f;f.platform->graph_enabled=true;f.context.deferred_platform=f.platform.get();
    auto runtime=f.activate();auto session=runtime->open_session();
    const auto allocations=f.platform->active_allocations();
    require_runtime_error([&]{session.prepare_device_graph();},ModelRuntimeErrorCode::unsupported_plugin,
                          "capture performed a CPU routed fallback");
    require(f.platform->graph_aborts==1 && !f.platform->capturing && f.store->faults()==0 &&
                f.platform->active_allocations()==allocations && f.trace.count==0,
            "rejected routed capture performed IO/work or leaked capture storage");
  }
}

void test_session_exposes_admitted_position_capacity() {
  Fixture fixture;
  auto model = make_model();
  model.plan.max_positions = 7;
  auto runtime = fixture.activate(std::move(model));
  auto session = runtime->open_session();
  require(session.snapshot().max_positions == 7,
          "session did not expose the admitted position capacity");
  put_input(session, 1);
  session.run(1);
  require(session.snapshot().position == 1 &&
              session.snapshot().max_positions == 7,
          "execution changed the admitted capacity");
  session.reset();
  require(session.snapshot().position == 0 &&
              session.snapshot().max_positions == 7,
          "reset lost the admitted capacity");
  auto moved = std::move(session);
  require(session.snapshot().max_positions == 0 &&
              moved.snapshot().max_positions == 7,
          "moved session advertised an incorrect capacity");
}

// Session-state views and set_position: the caller-owned snapshot/restore
// seam used for exact rollback (restore position-dependent bytes, then set the
// position) and for several logical histories on one Session.
void test_state_views_and_set_position_restore_a_snapshot() {
  Fixture fixture;
  auto runtime = fixture.activate();
  auto session = runtime->open_session();
  require(session.state_count() == 1 && session.state_id(0) == "test.state",
          "session-state enumeration differs");
  const auto view = session.state(0);
  require(view.device != nullptr && view.bytes == 4 &&
              view.dtype == mirage::ScalarType::int32 && view.rank == 1,
          "session-state view differs");
  require_runtime_error([&] { static_cast<void>(session.state(1)); },
                        ModelRuntimeErrorCode::invalid_plan,
                        "an out-of-range state ordinal was admitted");
  require_runtime_error([&] { static_cast<void>(session.state_id(1)); },
                        ModelRuntimeErrorCode::invalid_plan,
                        "an out-of-range state ID ordinal was admitted");
  auto* counter = static_cast<std::int32_t*>(view.device);
  require(*counter == 0, "open_session did not zero the state");
  put_input(session, 10);
  session.run(1);
  const auto snapshot = *counter;
  const auto first = get_output(session);
  put_input(session, 20);
  session.run(1);
  const auto second = get_output(session);
  require(session.snapshot().position == 2 && *counter == snapshot + 1,
          "state did not advance");
  // Roll back to position 1: restore the bytes, then the position.
  *counter = snapshot;
  session.set_position(1);
  require(session.snapshot().position == 1 && !session.snapshot().poisoned,
          "set_position differs");
  put_input(session, 20);
  session.run(1);
  require(get_output(session) == second && session.snapshot().position == 2,
          "restored snapshot did not reproduce the step");
  // Forward to a previously saved (position, bytes) pair works the same way.
  *counter = 0;
  session.set_position(0);
  put_input(session, 10);
  session.run(1);
  require(get_output(session) == first, "rewound session differs from the first step");
  session.set_position(4);
  require_runtime_error([&] { session.set_position(5); },
                        ModelRuntimeErrorCode::position_overflow,
                        "set_position beyond the maximum position was admitted");
  require(session.snapshot().position == 4 && !session.snapshot().poisoned,
          "a rejected set_position changed the Session");
  put_input(session, 1);
  require_runtime_error([&] { session.run(1); }, ModelRuntimeErrorCode::position_overflow,
                        "a step beyond the maximum position was admitted");
  require_runtime_error([&] { session.set_position(0); },
                        ModelRuntimeErrorCode::poisoned_session,
                        "set_position on a poisoned Session was admitted");
  session.reset();
  session.set_position(1);
  require(session.snapshot().position == 1, "set_position after reset differs");
  candidate::ModelSession closed;
  require(closed.state_count() == 0, "a closed Session exposed state");
  require_runtime_error([&] { closed.set_position(0); },
                        ModelRuntimeErrorCode::poisoned_session,
                        "set_position on a closed Session was admitted");
  // A prepared graph replays at the position set by the caller.
  Fixture graph_fixture;
  auto graph = graph_runtime(graph_fixture);
  auto replayed = graph->open_session();
  replayed.prepare_device_graph();
  replayed.set_position(3);
  put_input(replayed, 30);
  replayed.run(1);
  require(graph_fixture.context.observed_positions[0] == 3 &&
              replayed.snapshot().position == 4,
          "graph replay ignored set_position");
}

}  // namespace

int main() {
  try {
    test_device_route_region_consumes_deferred_router_and_checks_completion();
    test_cancel_during_store_completion_cannot_commit_position();
    test_graph_preparation_rejects_unsupported_platform_without_mutation();
    test_graph_capture_replay_position_reset_and_lifetime();
    test_graph_failure_cleanup_and_recovery();
    test_deferred_resident_arguments_and_completion_boundaries();
    test_deferred_dense_tail_completes_without_caller_sync();
    test_pointer_extent_wrap_is_rejected_before_slicing();
    test_resident_image_requires_retained_ownership();
    test_activation_owner_and_single_native_instance();
    test_independent_native_activations_and_rejection();
    test_two_layer_cold_and_warm_lifecycle();
    test_resident_view_resolves_plan_operands();
    test_multi_token_route_order_and_stable_unique_demand();
    test_state_only_prefix_keeps_routed_state_and_skips_output_suffix();
    test_state_only_chunk_commits_positions_after_one_prefix();
    test_state_only_rejects_cross_step_output_dependency();
    test_multiple_opaque_expert_pools();
    test_same_contract_independent_expert_pools();
    test_session_capacity_and_repeated_lifetime();
    test_reset_resource_stability();
    test_activation_and_session_publication_are_atomic();
    test_shutdown_cannot_publish_an_initializing_session();
    test_store_failures_poison_and_release();
    test_error_translation_oom_still_retires_leases();
    test_platform_and_plugin_failures();
    test_resident_plugin_status_mapping();
    test_invalid_routes_fail_before_acquire();
    test_cancellation_and_shutdown();
    test_shutdown_precedes_cancel_for_an_active_run();
    test_shutdown_precedes_store_cancellation();
    test_runtime_restart_and_session_outlives_handle();
    test_plugin_and_routed_contract_gaps_fail_closed();
    test_generic_physical_view_bounds_fail_closed();
    test_position_failure_requires_reset();
    test_session_exposes_admitted_position_capacity();
    test_state_views_and_set_position_restore_a_snapshot();
    forbid_heap.store(false, std::memory_order_release);
    std::cout << "mirage_model_runtime_candidate_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    forbid_heap.store(false, std::memory_order_release);
    std::cerr << "mirage_model_runtime_candidate_test: FAIL: " << error.what()
              << '\n';
    return EXIT_FAILURE;
  }
}
