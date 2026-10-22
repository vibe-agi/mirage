#include "model_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace mirage::model_runtime_candidate {
namespace {

// Opt-in host-side step attribution (MIRAGE_RUNTIME_STEP_TIMING=1). Plan
// execution drains the stream before each routed node, so host intervals
// split a step into Resident enqueue, waits for unhidden GPU work, route
// parsing and routed dispatch (including any synchronization inside the
// routed store). Reported to stderr every 64 single-token steps.
struct StepTiming {
  using Clock = std::chrono::steady_clock;
  // 1: per-step phases. 2: also drain after every Resident node and charge the
  // wait to its kernel ID (perturbs overlap; for ranking, not absolute time).
  int level{[] {
    const char* value = std::getenv("MIRAGE_RUNTIME_STEP_TIMING");
    if (value == nullptr || value[1] != '\0') return 0;
    return value[0] == '1' ? 1 : value[0] == '2' ? 2 : 0;
  }()};
  bool enabled{level != 0};
  std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> nodes;  // kernel -> (ns, launches)
  std::uint64_t steps{}, enqueue_ns{}, drain_ns{}, route_ns{}, dispatch_ns{}, total_ns{};
  static std::uint64_t since(Clock::time_point begin) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
  }
  void report() {
    if (++steps % 64 != 0) return;
    const double n = static_cast<double>(steps) * 1e6;
    std::fprintf(stderr,
                 "[runtime-step-timing] steps=%llu total_ms=%.3f enqueue_ms=%.3f drain_ms=%.3f "
                 "route_ms=%.3f dispatch_ms=%.3f other_ms=%.3f (per step, cumulative mean)\n",
                 static_cast<unsigned long long>(steps), total_ns / n, enqueue_ns / n, drain_ns / n,
                 route_ns / n, dispatch_ns / n,
                 (static_cast<double>(total_ns) - enqueue_ns - drain_ns - route_ns - dispatch_ns) / n);
    if (level == 2 && steps % 256 == 0) {
      std::vector<std::pair<std::uint64_t, std::string>> order;
      for (const auto& [kernel, value] : nodes) order.emplace_back(value.first, kernel);
      std::sort(order.rbegin(), order.rend());
      for (std::size_t i = 0; i < order.size() && i < 24; ++i)
        std::fprintf(stderr, "[runtime-node-timing] %s ms_per_step=%.3f launches_per_step=%.1f\n",
                     order[i].second.c_str(), order[i].first / n,
                     static_cast<double>(nodes[order[i].second].second) / static_cast<double>(steps));
    }
  }
};

constexpr std::size_t no_index = std::numeric_limits<std::size_t>::max();

[[nodiscard]] bool is_power_of_two(const std::size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

[[nodiscard]] std::size_t checked_add(const std::size_t left,
                                      const std::size_t right,
                                      const char* context) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            std::string(context) + " overflows size_t");
  }
  return left + right;
}

[[nodiscard]] std::size_t checked_product(const std::size_t left,
                                          const std::size_t right,
                                          const char* context) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            std::string(context) + " overflows size_t");
  }
  return left * right;
}

[[nodiscard]] std::size_t scalar_bits(const ScalarType dtype) {
  switch (dtype) {
    case ScalarType::int4_packed:
    case ScalarType::nvfp4_packed:
      return 4;
    case ScalarType::fp8_e4m3:
    case ScalarType::fp8_e5m2:
    case ScalarType::int8:
    case ScalarType::uint8:
      return 8;
    case ScalarType::bf16:
    case ScalarType::fp16:
      return 16;
    case ScalarType::fp32:
    case ScalarType::int32:
      return 32;
    case ScalarType::int64:
      return 64;
    case ScalarType::unknown:
      break;
  }
  throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                          "Model Plan scalar type is unknown");
}

void validate_physical_span(const ScalarType dtype, const std::uint32_t rank,
                            const std::array<std::int64_t, 4>& shape,
                            const std::array<std::int64_t, 4>& strides,
                            const std::size_t declared_bytes,
                            const char* context) {
  std::size_t maximum_element_offset = 0;
  for (std::size_t dimension = 0; dimension < rank; ++dimension) {
    const auto extent = static_cast<std::size_t>(shape[dimension]);
    const auto stride = static_cast<std::size_t>(strides[dimension]);
    maximum_element_offset = checked_add(
        maximum_element_offset,
        checked_product(extent - 1, stride, context), context);
  }
  const auto addressed_elements =
      checked_add(maximum_element_offset, 1, context);
  const auto addressed_bits =
      checked_product(addressed_elements, scalar_bits(dtype), context);
  const auto required_bytes = checked_add(addressed_bits, 7, context) / 8;
  if (required_bytes > declared_bytes) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            std::string(context) +
                                " physical span exceeds declared bytes");
  }
}

[[nodiscard]] std::size_t align_up(const std::size_t value,
                                   const std::size_t alignment,
                                   const char* context) {
  if (!is_power_of_two(alignment)) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            std::string(context) + " alignment is invalid");
  }
  const auto mask = alignment - 1;
  return checked_add(value, mask, context) & ~mask;
}

[[nodiscard]] void* add_bytes(void* base, const std::size_t offset) noexcept {
  return static_cast<void*>(static_cast<std::byte*>(base) + offset);
}

[[nodiscard]] const void* add_bytes(const void* base,
                                    const std::size_t offset) noexcept {
  return static_cast<const void*>(static_cast<const std::byte*>(base) + offset);
}

[[nodiscard]] ModelRuntimeErrorCode translate(
    const ExpertStoreErrorCode error) noexcept {
  ModelRuntimeErrorCode code = ModelRuntimeErrorCode::launch_failure;
  switch (error) {
    case ExpertStoreErrorCode::unsupported_contract:
      code = ModelRuntimeErrorCode::unsupported_plugin;
      break;
    case ExpertStoreErrorCode::resource_exhausted:
      code = ModelRuntimeErrorCode::resource_exhausted;
      break;
    case ExpertStoreErrorCode::unavailable_expert:
      code = ModelRuntimeErrorCode::unavailable_expert;
      break;
    case ExpertStoreErrorCode::io_failure:
      code = ModelRuntimeErrorCode::io_failure;
      break;
    case ExpertStoreErrorCode::stale_generation:
      code = ModelRuntimeErrorCode::stale_generation;
      break;
    case ExpertStoreErrorCode::launch_failure:
      code = ModelRuntimeErrorCode::launch_failure;
      break;
    case ExpertStoreErrorCode::cancelled:
      code = ModelRuntimeErrorCode::cancelled;
      break;
    case ExpertStoreErrorCode::shutting_down:
      code = ModelRuntimeErrorCode::shutting_down;
      break;
  }
  return code;
}

struct BufferLocation {
  MemoryKind kind{MemoryKind::device};
  bool persistent{false}; // Fits the existing location alignment padding.
  std::size_t offset{0};
};

struct CompiledNode {
  NodeKind kind{NodeKind::resident};
  std::size_t domain{no_index};
  LaunchResidentV1 launch_resident{nullptr};
  bool supports_device_position{false};
  std::size_t resident_activation{no_index};
  ResidentNodeDescriptorV1 descriptor{};
  RoutedDomainDescriptorV1 routed_domain{};
  std::vector<RuntimeTensorDescriptorV1> inputs;
  std::vector<RuntimeTensorDescriptorV1> outputs;
  std::vector<RuntimeTensorDescriptorV1> mutable_state;
  std::vector<ResidentOperandDescriptorV1> resident_operands;
};

struct ResidentActivation {
  std::shared_ptr<const void> input_owner;
  std::unique_ptr<void, DestroyResidentKernelV1> instance{nullptr, nullptr};
};

// Nonzero process-local identities never wrap or collide with another bank,
// including reopened Sessions and reset generations. They are not wire IDs.
std::atomic<std::uint64_t> next_bank_identity{1};
std::uint64_t reserve_bank_identities(std::size_t count) {
  auto first = next_bank_identity.load(std::memory_order_relaxed);
  for (;;) {
    if (count > UINT64_MAX - first) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                              "conversation identity space is exhausted");
    }
    if (next_bank_identity.compare_exchange_weak(first, first + count,
                                                std::memory_order_relaxed)) return first;
  }
}

struct ConversationSlot {
  MemoryRegion device_arena;
  MemoryRegion mapped_arena;
  ConversationStateHandle handle;
  std::uint64_t position{0};
  std::uint64_t session_id{0};
};

struct SessionSlot {
  mutable std::mutex mutex;
  bool in_use{false};
  bool poisoned{false};
  std::atomic_bool cancelled{false};
  std::uint64_t position{0};
  std::uint64_t session_id{0};
  MemoryRegion device_arena;
  MemoryRegion mapped_arena;
  std::vector<ConversationSlot> conversations;
  std::size_t active_conversation{0};
  MemoryRegion workspace;
  StreamHandle stream{0};
  EventHandle event{0};
  GraphHandle graph{0};
  MemoryRegion graph_cursor;
  // Side forks (ModelRuntime::enable_side_forks): the side stream, its fork
  // and join events, its workspace, and each forked node's launch on them.
  StreamHandle side_stream{0};
  EventHandle fork_event{0};
  EventHandle side_event{0};
  MemoryRegion side_workspace;
  std::vector<ResidentLaunchV1> side_launches;
  // Node-local host metadata may be borrowed until the next observed stream
  // completion. Never recycle one node's arrays while a successor is queued.
  std::vector<ResidentLaunchV1> launches;
  std::vector<const void*> input_pointers;
  std::vector<void*> output_pointers;
  std::vector<void*> mutable_pointers;
  std::vector<const void*> operand_pointers;
  std::vector<ExpertKey> demand;
  std::vector<std::uint32_t> route_snapshot;
  std::vector<RoutedExpertBindingV1> route_bindings;
  std::vector<std::size_t> expert_lookup;
};

[[nodiscard]] RuntimeTensorDescriptorV1 tensor_descriptor(
    const BufferSpec& buffer) noexcept {
  RuntimeTensorDescriptorV1 result{
      buffer.buffer_id.c_str(), buffer.bytes, buffer.dtype, buffer.rank, {}, {}};
  std::copy(buffer.shape.begin(), buffer.shape.end(), result.shape);
  std::copy(buffer.element_strides.begin(), buffer.element_strides.end(),
            result.element_strides);
  return result;
}

[[nodiscard]] ResidentOperandDescriptorV1 operand_descriptor(
    const ResidentOperandSpec& operand) noexcept {
  ResidentOperandDescriptorV1 result{operand.view_id.c_str(),
                                     operand.offset,
                                     operand.bytes,
                                     operand.dtype,
                                     operand.rank,
                                     {},
                                     {}};
  std::copy(operand.shape.begin(), operand.shape.end(), result.shape);
  std::copy(operand.element_strides.begin(), operand.element_strides.end(),
            result.element_strides);
  return result;
}

void require_index(const std::size_t index, const std::size_t count,
                   const char* context) {
  if (index >= count) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            std::string(context) + " index is out of range");
  }
}

void validate_unique_indices(const std::vector<std::size_t>& values,
                             const char* context) {
  for (std::size_t left = 0; left < values.size(); ++left) {
    for (std::size_t right = left + 1; right < values.size(); ++right) {
      if (values[left] == values[right]) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                std::string(context) + " contains duplicates");
      }
    }
  }
}

}  // namespace

struct detail::ModelRuntimeState {
  ModelRuntimeState(
      ActivatedModel value, std::shared_ptr<ExecutionPlatform> input_platform,
      std::vector<std::shared_ptr<ExpertStorePort>> input_stores)
      : model(std::move(value)),
        platform(std::move(input_platform)),
        stores(std::move(input_stores)) {}

  ~ModelRuntimeState() noexcept {
    shutting_down.store(true, std::memory_order_release);
    for (const auto& store : stores) {
      if (store != nullptr) store->shutdown();
    }
    for (std::size_t slot_index = 0; slot_index < slots.size(); ++slot_index) {
      const auto& slot_ptr = slots[slot_index];
      if (slot_ptr == nullptr) continue;
      auto& slot = *slot_ptr;
      quiesce_slot(slot);
      if (slot.graph != 0) platform->destroy_graph(slot.graph);
      slot.graph = 0;
      for (const auto& store : stores) {
        if (store != nullptr) store->release(slot_index);
      }
    }
    // No native module can be unloaded while another Session still references
    // it. Drain every stream before retiring any instance; keep factory owners
    // alive through native destruction and release of all execution storage.
    for (auto& activation : resident_activations) activation.instance.reset();
    for (const auto& slot_ptr : slots) {
      if (slot_ptr == nullptr) continue;
      auto& slot = *slot_ptr;
      if (slot.event != 0) platform->destroy_event(slot.event);
      if (slot.stream != 0) platform->destroy_stream(slot.stream);
      if (slot.side_event != 0) platform->destroy_event(slot.side_event);
      if (slot.fork_event != 0) platform->destroy_event(slot.fork_event);
      if (slot.side_stream != 0) platform->destroy_stream(slot.side_stream);
      platform->release(slot.side_workspace);
      platform->release(slot.workspace);
      platform->release(slot.mapped_arena);
      platform->release(slot.device_arena);
      platform->release(slot.graph_cursor);
      for (const auto& conversation : slot.conversations) {
        platform->release(conversation.device_arena);
        platform->release(conversation.mapped_arena);
      }
    }
  }

  // One Resident (or Router) node on the stream and workspace of `launch`.
  void launch_resident_node(std::size_t node_index, ResidentLaunchV1& launch) {
    const auto& source = model.plan.nodes[node_index];
    const auto& node = nodes[node_index];
    const auto status = node.launch_resident(
        resident_activations[node.resident_activation].instance.get(), &launch);
    if (status == static_cast<std::int32_t>(KernelStatusV1::invalid_launch) ||
        status == static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor)) {
      throw ModelRuntimeError(
          ModelRuntimeErrorCode::unsupported_plugin,
          "Resident Plugin rejected its compiled launch descriptor: node=" +
              source.node_id + ", operation=" + source.operation_id +
              ", kernel=" + source.kernel_id);
    }
    if (status == static_cast<std::int32_t>(KernelStatusV1::launch_failure)) {
      throw ModelRuntimeError(
          ModelRuntimeErrorCode::launch_failure,
          "Resident Plugin launch failed: node=" + source.node_id +
              ", operation=" + source.operation_id + ", kernel=" + source.kernel_id);
    }
    if (status != static_cast<std::int32_t>(KernelStatusV1::success)) {
      throw ModelRuntimeError(
          ModelRuntimeErrorCode::unsupported_plugin,
          "Resident Plugin returned an unknown launch status: node=" + source.node_id +
              ", operation=" + source.operation_id + ", kernel=" + source.kernel_id);
    }
  }

  void emit_nodes(SessionSlot& slot, std::size_t slot_index, std::size_t tokens,
                  std::uint64_t position, bool device_only,
                  std::size_t node_limit) {
    auto* state = this;
    bool pending_resident = false;
    // A dispatched routed node's Leases stay held until the stream's next
    // completion (the next routed node's route read, or the end of run()):
    // the following Resident nodes are enqueued while its Experts still run,
    // and the release still follows the completion of every launch that
    // uses them. A failed step releases all demands after quiescing.
    ExpertStorePort* pending_release = nullptr;
    // A node launched early on the side stream; the session stream waits for
    // it when the loop reaches the node's own position.
    std::size_t forked = no_index;
    static thread_local StepTiming timing;
    const bool timed = timing.enabled && tokens == 1;
    const auto step_begin = timed ? StepTiming::Clock::now() : StepTiming::Clock::time_point{};
    auto mark = [&] { return timed ? StepTiming::Clock::now() : StepTiming::Clock::time_point{}; };
    for (std::size_t node_index = 0; node_index < node_limit;
         ++node_index) {
      if (state->shutting_down.load(std::memory_order_acquire)) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                                "ModelRuntime stopped before the next Plan node");
      }
      if (slot.cancelled.load(std::memory_order_acquire)) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::cancelled,
                                "ModelSession stopped before the next Plan node");
      }
      if (node_index == forked) {
        state->platform->stream_wait(slot.stream, slot.side_event);
        forked = no_index;
        pending_resident = true;
        continue;
      }
      const auto& source = state->model.plan.nodes[node_index];
      const auto& node = state->nodes[node_index];
      auto& launch = slot.launches[node_index];
      launch.tokens = tokens;
      launch.session_id = slot.session_id;
      launch.position = position;
      launch.device_position = device_only ? slot.graph_cursor.device : nullptr;
      if (node.kind == NodeKind::resident || node.kind == NodeKind::router) {
        const auto enqueue_begin = mark();
        state->launch_resident_node(node_index, launch);
        if (timed) timing.enqueue_ns += StepTiming::since(enqueue_begin);
        if (timed && timing.level == 2) {
          const auto node_begin = StepTiming::Clock::now();
          state->complete(slot);
          auto& entry = timing.nodes[source.kernel_id + "/" + source.operation_id];
          entry.first += StepTiming::since(enqueue_begin);  // this node's enqueue + drain
          ++entry.second;
          timing.drain_ns += StepTiming::since(node_begin);
        }
        // v1 Plugins enqueue only on this stream. Device buffer/workspace
        // dependencies follow stream order; the host arguments above are
        // unique to this node and survive until completion or error drain.
        pending_resident = true;
        continue;
      }

      // Side fork: the next node runs on the side stream from here (after the
      // Router in stream order) while the host reads the Router IDs and
      // dispatches this routed node on the session stream.
      if (const auto side = state->fork_node.empty() ? no_index : state->fork_node[node_index];
          side != no_index && side < node_limit && !device_only) {
        auto& side_launch = slot.side_launches[side];
        side_launch.tokens = tokens;
        side_launch.session_id = slot.session_id;
        side_launch.position = position;
        side_launch.device_position = nullptr;
        state->platform->record(slot.fork_event, slot.stream);
        state->platform->stream_wait(slot.side_stream, slot.fork_event);
        state->launch_resident_node(side, side_launch);
        state->platform->record(slot.side_event, slot.side_stream);
        forked = side;
      }

      // Real Router IDs are the first host consumer of the queued region.
      // Include any intervening Resident nodes before touching mapped memory.
      const auto& domain = state->model.plan.routed_domains[node.domain];
      auto& store = *state->stores[domain.expert_pool];
      // A fixed-rows domain routes its buffers' rows; the Expert node (and the
      // store's Window) see that count as their tokens.
      const auto rows = domain.fixed_rows != 0 ? domain.fixed_rows : tokens;
      launch.tokens = rows;
      const auto window_begin = mark();
      if (store.try_dispatch_resident(slot_index, launch, node.routed_domain, slot.cancelled)) {
        // A prepared Window already owns all possible Blocks and validates
        // the actual device routes. Do not read/snapshot unfinished Router IDs.
        if (timed) timing.dispatch_ns += StepTiming::since(window_begin);
        if (timed && timing.level == 2) {  // the Window's enqueue + its drain, charged to the layer
          const auto node_begin = StepTiming::Clock::now();
          state->complete(slot);
          auto& entry = timing.nodes["routed-window/" + source.operation_id.substr(0, source.operation_id.find('.', 6))];
          entry.first += StepTiming::since(window_begin);
          ++entry.second;
          timing.drain_ns += StepTiming::since(node_begin);
        }
        pending_resident = true;
        continue;
      }
      if (device_only) throw ModelRuntimeError(ModelRuntimeErrorCode::unsupported_plugin,
          "graph capture requires a prepared device route for every Expert node");
      const auto drain_begin = mark();
      if (pending_resident) {
        state->complete(slot);
        pending_resident = false;
      }
      if (pending_release != nullptr) {
        pending_release->release(slot_index);
        pending_release = nullptr;
      }
      if (timed) timing.drain_ns += StepTiming::since(drain_begin);
      const auto route_begin = mark();
      const auto route_count = checked_product(domain.top_k, rows, "demand");
      const auto* route_bytes = static_cast<const std::byte*>(
          state->buffer_host(slot, domain.route_ids_buffer));
      if (route_bytes == nullptr) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "route-ID buffer is not host-visible");
      }
      std::fill_n(slot.expert_lookup.data(), domain.expert_count, no_index);
      std::size_t unique = 0;
      for (std::size_t index = 0; index < route_count; ++index) {
        std::uint32_t expert_id = 0;
        std::memcpy(&expert_id, route_bytes + index * sizeof(expert_id),
                    sizeof(expert_id));
        slot.route_snapshot[index] = expert_id;
        const auto end = static_cast<std::uint64_t>(domain.expert_id_start) +
                         domain.expert_count;
        if (expert_id < domain.expert_id_start || expert_id >= end) {
          throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_route,
                                  "Router emitted an Expert outside its domain");
        }
        const ExpertKey candidate{domain.layer_id, expert_id};
        const auto row_begin = (index / domain.top_k) * domain.top_k;
        for (std::size_t prior = row_begin; prior < index; ++prior) {
          if (slot.route_snapshot[prior] == expert_id) {
            throw ModelRuntimeError(
                ModelRuntimeErrorCode::invalid_route,
                "Router emitted a duplicate Expert within one token Top-K");
          }
        }
        const auto relative = static_cast<std::size_t>(
            expert_id - domain.expert_id_start);
        if (slot.expert_lookup[relative] == no_index) {
          slot.expert_lookup[relative] = unique;
          slot.demand[unique++] = candidate;
        }
      }

      if (timed) timing.route_ns += StepTiming::since(route_begin);
      const auto dispatch_begin = mark();
      store.dispatch_routed(slot_index,
          {launch, &node.routed_domain,
           std::span<const std::uint32_t>(slot.route_snapshot.data(), route_count),
           std::span<const ExpertKey>(slot.demand.data(), unique),
           std::span<RoutedExpertBindingV1>(slot.route_bindings.data(), route_count),
           std::span<std::size_t>(slot.expert_lookup.data(), domain.expert_count),
           source.workspace_bytes}, slot.cancelled);
      if (timed) timing.dispatch_ns += StepTiming::since(dispatch_begin);
      if (timed && timing.level == 2) {  // work the routed store enqueued after its own sync
        const auto after_begin = StepTiming::Clock::now();
        state->complete(slot);
        auto& entry = timing.nodes["routed-dispatch-tail/" + source.operation_id.substr(0, source.operation_id.find('.', 6))];
        entry.first += StepTiming::since(after_begin);
        ++entry.second;
        timing.drain_ns += StepTiming::since(after_begin);
      }
      pending_resident = true;
      pending_release = &store;
    }

    if (forked != no_index) {  // defensive: a fork is always joined before return
      state->platform->stream_wait(slot.stream, slot.side_event);
      pending_resident = true;
    }
    // run() itself owns the completion guarantee. A caller's eventual output
    // copy, capture hook, reset or destructor must not be required to supply it.
    const auto final_begin = mark();
    if (pending_resident && !device_only) state->complete(slot);
    if (pending_release != nullptr) pending_release->release(slot_index);
    if (timed) {
      timing.drain_ns += StepTiming::since(final_begin);
      timing.total_ns += StepTiming::since(step_begin);
      timing.report();
    }
  }

  // Failure and teardown drain: the session stream and, with side forks, the
  // side stream (a fork that failed before its join is not ordered after it).
  void quiesce_slot(SessionSlot& slot) noexcept {
    if (slot.side_stream != 0) platform->quiesce(slot.side_stream);
    if (slot.stream != 0) platform->quiesce(slot.stream);
  }

  [[nodiscard]] void* buffer_device(SessionSlot& slot,
                                    const std::size_t index) const noexcept {
    const auto& location = locations[index];
    const auto& device = location.persistent
        ? slot.conversations[slot.active_conversation].device_arena : slot.device_arena;
    const auto& mapped = location.persistent
        ? slot.conversations[slot.active_conversation].mapped_arena : slot.mapped_arena;
    const auto base = location.kind == MemoryKind::host_mapped ? mapped.device : device.device;
    return add_bytes(base, location.offset);
  }

  [[nodiscard]] void* buffer_host(SessionSlot& slot,
                                  const std::size_t index) const noexcept {
    const auto& location = locations[index];
    if (location.kind != MemoryKind::host_mapped) return nullptr;
    const auto& mapped = location.persistent
        ? slot.conversations[slot.active_conversation].mapped_arena : slot.mapped_arena;
    return add_bytes(mapped.host, location.offset);
  }

  // Both ordinary and side launches borrow these same preallocated arrays.
  // The caller holds slot.mutex after completion of every prior launch.
  void bind_pointers(SessionSlot& slot) noexcept {
    std::size_t input = 0, output = 0, state = 0;
    for (const auto& node : model.plan.nodes) {
      for (const auto buffer : node.inputs)
        slot.input_pointers[input++] = buffer_device(slot, buffer);
      for (const auto buffer : node.outputs)
        slot.output_pointers[output++] = buffer_device(slot, buffer);
      for (const auto buffer : node.mutable_state)
        slot.mutable_pointers[state++] = buffer_device(slot, buffer);
    }
  }

  void commit_position(SessionSlot& slot, std::uint64_t position) noexcept {
    slot.position = position;
    if (!slot.conversations.empty())
      slot.conversations[slot.active_conversation].position = position;
  }

  void complete(SessionSlot& slot) {
    platform->record(slot.event, slot.stream);
    switch (platform->wait(slot.event, slot.cancelled)) {
      case WaitResult::complete:
        return;
      case WaitResult::cancelled:
        if (shutting_down.load(std::memory_order_acquire)) {
          throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                                  "ModelRuntime shut down during execution");
        }
        throw ModelRuntimeError(ModelRuntimeErrorCode::cancelled,
                                "ModelSession execution was cancelled");
      case WaitResult::failure:
        throw ModelRuntimeError(ModelRuntimeErrorCode::launch_failure,
                                "execution completion event failed");
    }
    throw ModelRuntimeError(ModelRuntimeErrorCode::launch_failure,
                            "execution platform returned an invalid wait result");
  }

  void zero_session_state(SessionSlot& slot) {
    bool submitted = false;
    for (std::size_t index = 0; index < model.plan.buffers.size(); ++index) {
      if (model.plan.buffers[index].storage != BufferStorage::session_state) {
        continue;
      }
      platform->zero(buffer_device(slot, index), model.plan.buffers[index].bytes,
                     slot.stream);
      submitted = true;
    }
    if (submitted) complete(slot);
  }

  void release_all_demands(const std::size_t slot_index) noexcept {
    for (const auto& store : stores) {
      if (store != nullptr) store->release(slot_index);
    }
  }

  ActivatedModel model;
  std::shared_ptr<ExecutionPlatform> platform;
  std::vector<std::shared_ptr<ExpertStorePort>> stores;
  // Per Plan operand, the pointer the Plugins receive (bind_operands).
  std::vector<const void*> operand_pointers;
  std::vector<BufferLocation> locations;
  std::vector<CompiledNode> nodes;
  std::vector<ResidentActivation> resident_activations;
  // Side forks (enable_side_forks): per routed node, the Resident node forked
  // there (no_index: none); empty when disabled.
  std::vector<std::size_t> fork_node;
  std::vector<std::size_t> input_buffers;
  std::vector<std::size_t> state_buffers;
  StateBankMemory bank_memory;
  std::size_t bank_budget{0};
  std::size_t persistent_device_bytes{0};
  std::size_t persistent_device_alignment{1};
  std::size_t persistent_mapped_bytes{0};
  std::size_t persistent_mapped_alignment{1};
  std::size_t device_bytes{0};
  std::size_t device_alignment{1};
  std::size_t mapped_bytes{0};
  std::size_t mapped_alignment{1};
  std::size_t workspace_bytes{0};
  std::size_t workspace_alignment{1};
  std::size_t total_node_inputs{0};
  std::size_t total_node_outputs{0};
  std::size_t total_node_state{0};
  std::size_t total_node_operands{0};
  std::size_t maximum_demand{0};
  std::size_t maximum_routes{0};
  std::size_t maximum_domain_experts{0};
  std::size_t maximum_step_tokens{0};
  std::size_t terminal_output_start{0};
  std::size_t reserved_session_bytes{0};
  std::size_t all_reserved_session_bytes{0};
  std::vector<std::unique_ptr<SessionSlot>> slots;
  mutable std::mutex slots_mutex;
  std::atomic_bool shutting_down{false};
  std::size_t active_sessions{0};
  std::uint64_t next_session_id{1};
  std::atomic<std::uint64_t> successful_steps{0};
  std::atomic<std::uint64_t> failed_steps{0};
  std::atomic<std::uint64_t> cancellations{0};
};

namespace {

void validate_plan_shape(const ActivatedModel& model,
                         const std::vector<std::shared_ptr<ExpertStorePort>>& stores) {
  const auto& plan = model.plan;
  if (plan.kernel_plugin_abi != kernel_plugin_abi_v1 || plan.target_sm.empty() ||
      plan.max_sessions == 0 || plan.max_positions == 0 ||
      plan.buffers.empty() || plan.nodes.empty()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "activated Model Plan header is invalid");
  }
  if (stores.empty() && !plan.routed_domains.empty()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "routed domains have no Expert store");
  }
  for (std::size_t index = 0; index < stores.size(); ++index) {
    if (stores[index] == nullptr) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "Expert store contract is incomplete");
    }
    const auto contract = stores[index]->contract();
    if (contract.kernel_id.empty() || contract.target_sm.empty() ||
        contract.quantization_id.empty() ||
        !is_power_of_two(contract.block_alignment) ||
        contract.block_bytes == 0 ||
        contract.block_bytes % contract.block_alignment != 0 ||
        contract.workspace_max_tokens == 0 ||
        contract.session_capacity < plan.max_sessions ||
        !contract.supports_routed_launch) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "Expert store contract is incomplete");
    }
  }

  for (std::size_t index = 0; index < plan.buffers.size(); ++index) {
    const auto& buffer = plan.buffers[index];
    if (buffer.buffer_id.empty() || buffer.bytes == 0 || buffer.rank == 0 ||
        buffer.rank > 4 || !is_power_of_two(buffer.alignment) ||
        buffer.live_from > buffer.live_through ||
        buffer.live_through > plan.nodes.size()) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "Model Plan buffer descriptor is invalid");
    }
    for (std::size_t extent = 0; extent < buffer.rank; ++extent) {
      if (buffer.shape[extent] <= 0 || buffer.element_strides[extent] <= 0) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "Model Plan buffer shape/stride is invalid");
      }
    }
    for (std::size_t extent = buffer.rank; extent < buffer.shape.size();
         ++extent) {
      if (buffer.shape[extent] != 0 || buffer.element_strides[extent] != 0) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "Model Plan buffer has trailing dimensions");
      }
    }
    validate_physical_span(buffer.dtype, buffer.rank, buffer.shape,
                           buffer.element_strides, buffer.bytes,
                           "Model Plan buffer");
    for (std::size_t other = index + 1; other < plan.buffers.size(); ++other) {
      if (buffer.buffer_id == plan.buffers[other].buffer_id) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "Model Plan repeats a buffer ID");
      }
    }
  }

  std::vector<bool> binding_used(model.shared_operands.size(), false);
  for (std::size_t index = 0; index < plan.resident_operands.size(); ++index) {
    const auto& operand = plan.resident_operands[index];
    if (operand.view_id.empty() || operand.bytes == 0 || operand.rank == 0 ||
        operand.rank > 4 ||
        (operand.shared ? operand.offset != 0
                        : checked_add(operand.offset, operand.bytes, "Resident operand") >
                              model.resident.bytes)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "Resident operand descriptor is invalid");
    }
    if (operand.shared) {
      // Exactly one binding, equal field for field, with live bytes.
      std::size_t matches = 0;
      for (std::size_t slot = 0; slot < model.shared_operands.size(); ++slot) {
        const auto& binding = model.shared_operands[slot];
        if (binding.view_id != operand.view_id) continue;
        if (binding_used[slot] || binding.device == nullptr || binding.owner.use_count() == 0 ||
            binding.bytes != operand.bytes || binding.dtype != operand.dtype ||
            binding.rank != operand.rank || binding.shape != operand.shape ||
            binding.element_strides != operand.element_strides ||
            binding.bytes > UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(binding.device)) {
          throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                  "shared operand binding differs from its Plan operand: " +
                                      operand.view_id);
        }
        binding_used[slot] = true;
        ++matches;
      }
      if (matches != 1) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                (matches == 0 ? "shared operand has no binding: "
                                              : "shared operand has several bindings: ") +
                                    operand.view_id);
      }
    }
    for (std::size_t extent = 0; extent < operand.rank; ++extent) {
      if (operand.shape[extent] <= 0 || operand.element_strides[extent] <= 0) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "Resident operand shape/stride is invalid");
      }
    }
    for (std::size_t extent = operand.rank; extent < operand.shape.size();
         ++extent) {
      if (operand.shape[extent] != 0 ||
          operand.element_strides[extent] != 0) {
        throw ModelRuntimeError(
            ModelRuntimeErrorCode::invalid_plan,
            "Resident operand has trailing dimensions");
      }
    }
    validate_physical_span(operand.dtype, operand.rank, operand.shape,
                           operand.element_strides, operand.bytes,
                           "Resident operand");
    for (std::size_t other = index + 1;
         other < plan.resident_operands.size(); ++other) {
      const auto& candidate = plan.resident_operands[other];
      if (operand.view_id == candidate.view_id) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "Model Plan repeats a Resident view ID");
      }
      if (operand.shared || candidate.shared) continue;  // not in this image
      const auto operand_end = operand.offset + operand.bytes;
      const auto candidate_end =
          checked_add(candidate.offset, candidate.bytes, "Resident operand");
      if (std::max(operand.offset, candidate.offset) <
          std::min(operand_end, candidate_end)) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "Resident operand views overlap");
      }
    }
  }
  if (std::find(binding_used.begin(), binding_used.end(), false) != binding_used.end()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "shared operand binding is unused by the Plan");
  }
  if (model.resident.bytes != 0 &&
      (model.resident.device_base == nullptr || model.resident.owner.use_count() == 0)) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "Resident image has no retained owner");
  }
  if (model.resident.bytes >
      UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(model.resident.device_base)) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "Resident image pointer extent wraps");
  }

  for (std::size_t index = 0; index < plan.nodes.size(); ++index) {
    const auto& node = plan.nodes[index];
    if (node.node_id.empty() || node.operation_id.empty() ||
        node.kernel_id.empty() || !is_power_of_two(node.workspace_alignment)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "Model Plan node descriptor is invalid");
    }
    validate_unique_indices(node.dependencies, "node dependencies");
    validate_unique_indices(node.inputs, "node inputs");
    validate_unique_indices(node.outputs, "node outputs");
    validate_unique_indices(node.mutable_state, "node mutable state");
    validate_unique_indices(node.resident_operands, "node Resident operands");
    for (std::size_t other = index + 1; other < plan.nodes.size(); ++other) {
      if (node.node_id == plan.nodes[other].node_id) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "Model Plan repeats a node ID");
      }
    }
    for (const auto dependency : node.dependencies) {
      if (dependency >= index) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "node dependency is not earlier in Plan order");
      }
    }
    for (const auto buffer : node.inputs) {
      require_index(buffer, plan.buffers.size(), "node input");
    }
    for (const auto buffer : node.outputs) {
      require_index(buffer, plan.buffers.size(), "node output");
    }
    for (const auto buffer : node.mutable_state) {
      require_index(buffer, plan.buffers.size(), "node mutable state");
      if (plan.buffers[buffer].storage != BufferStorage::session_state) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "node mutates a non-session buffer");
      }
    }
    for (const auto operand : node.resident_operands) {
      require_index(operand, plan.resident_operands.size(),
                    "node Resident operand");
    }
    for (const auto input : node.inputs) {
      if (std::find(node.outputs.begin(), node.outputs.end(), input) !=
              node.outputs.end() ||
          std::find(node.mutable_state.begin(), node.mutable_state.end(), input) !=
              node.mutable_state.end()) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "node buffer roles overlap");
      }
    }
    for (const auto output : node.outputs) {
      if (std::find(node.mutable_state.begin(), node.mutable_state.end(), output) !=
          node.mutable_state.end()) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "node buffer roles overlap");
      }
    }
  }
  validate_unique_indices(plan.output_buffers, "Plan outputs");
  for (const auto output : plan.output_buffers) {
    require_index(output, plan.buffers.size(), "Plan output");
    if (plan.buffers[output].storage != BufferStorage::output) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "Plan output does not name output storage");
    }
  }

  std::vector<bool> router_seen(plan.nodes.size(), false);
  std::vector<bool> expert_seen(plan.nodes.size(), false);
  std::vector<bool> store_seen(stores.size(), false);
  for (std::size_t domain_index = 0;
       domain_index < plan.routed_domains.size(); ++domain_index) {
    const auto& domain = plan.routed_domains[domain_index];
    for (std::size_t other = domain_index + 1;
         other < plan.routed_domains.size(); ++other) {
      if (domain.domain_id == plan.routed_domains[other].domain_id) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "Model Plan repeats a routed domain ID");
      }
    }
    require_index(domain.router_node, plan.nodes.size(), "domain Router node");
    require_index(domain.expert_node, plan.nodes.size(), "domain Expert node");
    require_index(domain.route_ids_buffer, plan.buffers.size(),
                  "domain route-ID buffer");
    require_index(domain.route_weights_buffer, plan.buffers.size(),
                  "domain route-weight buffer");
    require_index(domain.expert_pool, stores.size(), "domain Expert pool");
    const auto store_contract = stores[domain.expert_pool]->contract();
    const auto expert_end = static_cast<std::uint64_t>(domain.expert_id_start) +
                            domain.expert_count;
    if (domain.domain_id.empty() || domain.expert_count == 0 ||
        domain.top_k == 0 || domain.top_k > domain.expert_count ||
        expert_end > (std::uint64_t{1} << 32U) ||
        domain.expert_kernel_id.empty() || domain.quantization_id.empty() ||
        plan.nodes[domain.router_node].kind != NodeKind::router ||
        plan.nodes[domain.expert_node].kind != NodeKind::routed_expert ||
        router_seen[domain.router_node] || expert_seen[domain.expert_node] ||
        store_contract.kernel_id != domain.expert_kernel_id ||
        store_contract.target_sm != plan.target_sm ||
        store_contract.quantization_id != domain.quantization_id) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "routed domain closure differs");
    }
    const auto& router = plan.nodes[domain.router_node];
    const auto& expert = plan.nodes[domain.expert_node];
    if (domain.route_ids_buffer == domain.route_weights_buffer ||
        std::find(router.outputs.begin(), router.outputs.end(),
                  domain.route_ids_buffer) == router.outputs.end() ||
        std::find(router.outputs.begin(), router.outputs.end(),
                  domain.route_weights_buffer) == router.outputs.end() ||
        std::find(expert.inputs.begin(), expert.inputs.end(),
                  domain.route_ids_buffer) == expert.inputs.end() ||
        std::find(expert.inputs.begin(), expert.inputs.end(),
                  domain.route_weights_buffer) == expert.inputs.end() ||
        std::find(expert.dependencies.begin(), expert.dependencies.end(),
                  domain.router_node) == expert.dependencies.end() ||
        expert.kernel_id != domain.expert_kernel_id) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "routed domain dataflow differs");
    }
    router_seen[domain.router_node] = true;
    expert_seen[domain.expert_node] = true;
    store_seen[domain.expert_pool] = true;
    const auto& route_ids = plan.buffers[domain.route_ids_buffer];
    const auto& route_weights = plan.buffers[domain.route_weights_buffer];
    if (route_ids.dtype != ScalarType::int32 ||
        route_weights.dtype != ScalarType::fp32) {
      throw ModelRuntimeError(
          ModelRuntimeErrorCode::invalid_plan,
          "routed buffers violate the v1 scalar-type contract");
    }
    if (route_ids.rank != 2 || route_weights.rank != 2 ||
        route_ids.shape[0] != route_weights.shape[0] ||
        route_ids.shape[1] != static_cast<std::int64_t>(domain.top_k) ||
        route_weights.shape[1] != static_cast<std::int64_t>(domain.top_k) ||
        route_ids.element_strides[0] !=
            static_cast<std::int64_t>(domain.top_k) ||
        route_ids.element_strides[1] != 1 ||
        route_weights.element_strides[0] !=
            static_cast<std::int64_t>(domain.top_k) ||
        route_weights.element_strides[1] != 1) {
      throw ModelRuntimeError(
          ModelRuntimeErrorCode::invalid_plan,
          "routed buffers are not row-major [tokens, top_k]");
    }
    const auto route_tokens = static_cast<std::size_t>(route_ids.shape[0]);
    if (domain.fixed_rows != 0 && domain.fixed_rows != route_tokens) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "fixed routed rows differ from the route buffers' rows");
    }
    const auto route_count =
        checked_product(domain.top_k, route_tokens, "maximum route count");
    const auto route_bytes = checked_product(route_count, sizeof(std::uint32_t),
                                             "route-ID staging bytes");
    const auto weight_bytes = checked_product(route_count, sizeof(float),
                                              "route-weight payload bytes");
    // The pool's workspace_max_tokens bounds the host-routed launch. A
    // fixed-rows domain runs its rows through the store's prepared Window
    // (from the node's own workspace; the Plugin validates the capacity), so
    // its rows are bounded by the route buffers alone; a host fallback of more
    // rows than the pool admits fails at the pool's launch bound (closed).
    if (route_bytes > route_ids.bytes || weight_bytes > route_weights.bytes ||
        (domain.fixed_rows == 0 && route_tokens > store_contract.workspace_max_tokens)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "routed token capacity exceeds its package bounds");
    }
  }
  if (std::find(store_seen.begin(), store_seen.end(), false) != store_seen.end()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "Expert store is unused by the Plan");
  }
  for (std::size_t index = 0; index < plan.routed_domains.size(); ++index) {
    const auto& domain = plan.routed_domains[index];
    const auto end = static_cast<std::uint64_t>(domain.expert_id_start) +
                     domain.expert_count;
    for (std::size_t other = index + 1; other < plan.routed_domains.size();
         ++other) {
      const auto& candidate = plan.routed_domains[other];
      if (domain.layer_id != candidate.layer_id) continue;
      const auto candidate_end =
          static_cast<std::uint64_t>(candidate.expert_id_start) +
          candidate.expert_count;
      if (std::max<std::uint64_t>(domain.expert_id_start,
                                  candidate.expert_id_start) <
          std::min(end, candidate_end)) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                                "same-layer Expert domains overlap");
      }
    }
  }
  for (std::size_t index = 0; index < plan.nodes.size(); ++index) {
    if ((plan.nodes[index].kind == NodeKind::router) != router_seen[index] ||
        (plan.nodes[index].kind == NodeKind::routed_expert) != expert_seen[index]) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "routed node/domain closure differs");
    }
  }
}

// The Plugins' pointer of every Resident operand: this image's base + offset,
// or the shared binding's pointer (validated above: exactly one per operand).
void bind_operands(detail::ModelRuntimeState& state) {
  const auto& plan = state.model.plan;
  state.operand_pointers.resize(plan.resident_operands.size(), nullptr);
  for (std::size_t index = 0; index < plan.resident_operands.size(); ++index) {
    const auto& operand = plan.resident_operands[index];
    if (!operand.shared) {
      state.operand_pointers[index] =
          add_bytes(state.model.resident.device_base, operand.offset);
      continue;
    }
    for (const auto& binding : state.model.shared_operands) {
      if (binding.view_id == operand.view_id) state.operand_pointers[index] = binding.device;
    }
    if (state.operand_pointers[index] == nullptr) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "shared operand has no binding: " + operand.view_id);
    }
  }
}

void build_layout(detail::ModelRuntimeState& state, const ConversationStateConfig& config) {
  const auto& plan = state.model.plan;
  if ((!config.count && (!config.lane_state_buffers.empty() || config.max_reserved_bytes)) ||
      (config.count && (!config.max_reserved_bytes || plan.max_sessions != 1))) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "conversation bank requires one lane and an explicit payload budget");
  }
  for (std::size_t i = 0; i < config.lane_state_buffers.size(); ++i) {
    const auto& id = config.lane_state_buffers[i];
    const auto buffer = std::find_if(plan.buffers.begin(), plan.buffers.end(),
                                    [&](const auto& b) { return b.buffer_id == id; });
    if (buffer == plan.buffers.end() || buffer->storage != BufferStorage::session_state ||
        std::find(config.lane_state_buffers.begin(), config.lane_state_buffers.begin() + i, id) !=
            config.lane_state_buffers.begin() + i) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "invalid or duplicate lane state buffer ID");
    }
  }
  state.bank_memory.state_count = config.count;
  state.bank_budget = config.max_reserved_bytes;
  state.maximum_step_tokens =
      plan.max_positions > std::numeric_limits<std::size_t>::max()
          ? std::numeric_limits<std::size_t>::max()
          : static_cast<std::size_t>(plan.max_positions);
  state.locations.resize(plan.buffers.size());
  std::vector<bool> host_mapped(plan.buffers.size(), false);
  for (const auto& domain : plan.routed_domains) {
    host_mapped[domain.route_ids_buffer] = true;
  }
  for (std::size_t index = 0; index < plan.buffers.size(); ++index) {
    const auto& buffer = plan.buffers[index];
    auto& location = state.locations[index];
    auto* bytes = &state.device_bytes;
    auto* alignment = &state.device_alignment;
    if (host_mapped[index]) {
      location.kind = MemoryKind::host_mapped;
      bytes = &state.mapped_bytes;
      alignment = &state.mapped_alignment;
    }
    location.persistent = config.count && buffer.storage == BufferStorage::session_state &&
        std::find(config.lane_state_buffers.begin(), config.lane_state_buffers.end(), buffer.buffer_id) ==
            config.lane_state_buffers.end();
    if (location.persistent) {
      bytes = host_mapped[index] ? &state.persistent_mapped_bytes : &state.persistent_device_bytes;
      alignment = host_mapped[index] ? &state.persistent_mapped_alignment : &state.persistent_device_alignment;
    }
    *alignment = std::max(*alignment, buffer.alignment);
    location.offset = align_up(*bytes, buffer.alignment, "session arena");
    *bytes = checked_add(location.offset, buffer.bytes, "session arena");
    if (buffer.storage == BufferStorage::input) {
      state.input_buffers.push_back(index);
    }
    if (buffer.storage == BufferStorage::session_state) {
      state.state_buffers.push_back(index);
    }
  }
  for (const auto& node : plan.nodes) {
    state.workspace_bytes = std::max(state.workspace_bytes, node.workspace_bytes);
    state.workspace_alignment =
        std::max(state.workspace_alignment, node.workspace_alignment);
    state.total_node_inputs = checked_add(
        state.total_node_inputs, node.inputs.size(), "node input pointers");
    state.total_node_outputs = checked_add(
        state.total_node_outputs, node.outputs.size(), "node output pointers");
    state.total_node_state = checked_add(
        state.total_node_state, node.mutable_state.size(), "node state pointers");
    state.total_node_operands = checked_add(
        state.total_node_operands, node.resident_operands.size(), "node operand pointers");
  }
  bool every_domain_fixed = !plan.routed_domains.empty();
  for (const auto& domain : plan.routed_domains) {
    const auto route_tokens = static_cast<std::size_t>(
        plan.buffers[domain.route_ids_buffer].shape[0]);
    const auto contract = state.stores[domain.expert_pool]->contract();
    // A fixed-rows domain routes its buffers' rows whatever the step's tokens
    // is (the pool's host-routed capacity does not bound a Window-run node),
    // so it bounds nothing but its own routes (validated against the store);
    // its scratch must hold every one of those rows' routes.
    const auto token_capacity = domain.fixed_rows != 0
                                    ? route_tokens
                                    : std::min(route_tokens, contract.workspace_max_tokens);
    if (domain.fixed_rows == 0) {
      every_domain_fixed = false;
      state.maximum_step_tokens =
          std::min(state.maximum_step_tokens, token_capacity);
    }
    const auto routes =
        checked_product(domain.top_k, token_capacity, "session routes");
    state.maximum_routes = std::max(state.maximum_routes, routes);
    state.maximum_domain_experts = std::max(
        state.maximum_domain_experts,
        static_cast<std::size_t>(domain.expert_count));
    state.maximum_demand = std::max(
        state.maximum_demand,
        std::min(routes, static_cast<std::size_t>(domain.expert_count)));
  }
  if (plan.routed_domains.empty()) {
    for (const auto buffer_index : state.input_buffers) {
      state.maximum_step_tokens = std::min(
          state.maximum_step_tokens,
          static_cast<std::size_t>(plan.buffers[buffer_index].shape[0]));
    }
  } else if (every_domain_fixed) {
    // The step's tokens is a Plugin-interpreted count (the drafter's window
    // rows) bounded by the largest input capacity; the Plugins check their own.
    std::size_t capacity = 0;
    for (const auto buffer_index : state.input_buffers) {
      capacity = std::max(capacity, static_cast<std::size_t>(plan.buffers[buffer_index].shape[0]));
    }
    state.maximum_step_tokens = std::min(state.maximum_step_tokens, capacity);
  }
  if (state.maximum_step_tokens == 0) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "Plan exposes no executable token capacity");
  }
  std::size_t host_staging_bytes = 0;
  const auto add_staging = [&](const std::size_t count,
                               const std::size_t element_bytes) {
    host_staging_bytes = checked_add(
        host_staging_bytes,
        checked_product(count, element_bytes, "session staging"),
        "session staging");
  };
  add_staging(plan.nodes.size(), sizeof(ResidentLaunchV1));
  add_staging(state.total_node_inputs, sizeof(const void*));
  add_staging(state.total_node_outputs, sizeof(void*));
  add_staging(state.total_node_state, sizeof(void*));
  add_staging(state.total_node_operands, sizeof(const void*));
  add_staging(state.maximum_demand, sizeof(ExpertKey));
  add_staging(state.maximum_routes, sizeof(std::uint32_t));
  add_staging(state.maximum_routes, sizeof(RoutedExpertBindingV1));
  add_staging(state.maximum_domain_experts, sizeof(std::size_t));
  state.reserved_session_bytes = checked_add(
      checked_add(checked_add(state.device_bytes, state.mapped_bytes,
                              "per-session reserved bytes"),
                  state.workspace_bytes, "per-session reserved bytes"),
      host_staging_bytes, "per-session reserved bytes");
  state.all_reserved_session_bytes =
      checked_product(state.reserved_session_bytes, plan.max_sessions,
                      "all-session reserved bytes");
  if (config.count) {
    auto& memory = state.bank_memory;
    memory.bytes_per_state = checked_add(state.persistent_device_bytes,
                                         state.persistent_mapped_bytes, "state arenas");
    // Match existing vector payload accounting; include the bank records and
    // fixed bank control metadata, but not allocator bookkeeping/capacity slack.
    const auto fixed = sizeof(state.bank_memory) + sizeof(state.bank_budget) +
        sizeof(state.persistent_device_bytes) + sizeof(state.persistent_device_alignment) +
        sizeof(state.persistent_mapped_bytes) + sizeof(state.persistent_mapped_alignment) +
        sizeof(SessionSlot::conversations) + sizeof(SessionSlot::active_conversation);
    memory.lane_bytes = checked_add(state.reserved_session_bytes,
        checked_add(fixed, checked_product(config.count, sizeof(ConversationSlot),
                                          "conversation metadata"), "bank metadata"),
        "bank lane bytes");
    memory.total_bytes = checked_add(memory.lane_bytes,
        checked_product(config.count, memory.bytes_per_state, "conversation arenas"),
        "bank reserved bytes");
    if (memory.total_bytes > config.max_reserved_bytes) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                              "conversation bank exceeds payload budget");
    }
    state.reserved_session_bytes = state.all_reserved_session_bytes = memory.total_bytes;
  }
}

void compile_nodes(detail::ModelRuntimeState& state, KernelRegistry& kernels) {
  const auto& plan = state.model.plan;
  state.terminal_output_start = plan.nodes.size();
  while (state.terminal_output_start != 0) {
    const auto& node = plan.nodes[state.terminal_output_start - 1];
    if (node.kind != NodeKind::resident || !node.mutable_state.empty() ||
        node.outputs.empty() ||
        !std::all_of(node.outputs.begin(), node.outputs.end(),
                     [&](std::size_t output) {
                       return plan.buffers[output].storage == BufferStorage::output;
                     })) {
      break;
    }
    --state.terminal_output_start;
  }
  // A retained node may read an output from the previous step; then the
  // apparent suffix is not actually optional across repeated steps.
  bool reads_skipped_output = false;
  for (std::size_t index = 0;
       index < state.terminal_output_start && !reads_skipped_output; ++index) {
    for (const auto input : plan.nodes[index].inputs) {
      for (std::size_t skipped = state.terminal_output_start;
           skipped < plan.nodes.size(); ++skipped) {
        const auto& outputs = plan.nodes[skipped].outputs;
        reads_skipped_output |=
            std::find(outputs.begin(), outputs.end(), input) != outputs.end();
      }
    }
  }
  if (reads_skipped_output) state.terminal_output_start = plan.nodes.size();
  struct Group {
    const ResidentKernelBinding* binding;
    std::vector<const ResidentNodeDescriptorV1*> nodes;
  };
  std::vector<Group> groups;
  std::map<const ResidentKernelBinding*, std::size_t> group_indices;
  std::vector<std::size_t> domain_by_node(plan.nodes.size(), no_index);
  for (std::size_t index = 0; index < plan.routed_domains.size(); ++index) {
    domain_by_node[plan.routed_domains[index].router_node] = index;
    domain_by_node[plan.routed_domains[index].expert_node] = index;
  }
  state.nodes.resize(plan.nodes.size());
  for (std::size_t index = 0; index < plan.nodes.size(); ++index) {
    const auto& source = plan.nodes[index];
    auto& compiled = state.nodes[index];
    compiled.kind = source.kind;
    compiled.domain = domain_by_node[index];
    compiled.inputs.reserve(source.inputs.size());
    compiled.outputs.reserve(source.outputs.size());
    compiled.mutable_state.reserve(source.mutable_state.size());
    compiled.resident_operands.reserve(source.resident_operands.size());
    for (const auto buffer : source.inputs) {
      compiled.inputs.push_back(tensor_descriptor(plan.buffers[buffer]));
    }
    for (const auto buffer : source.outputs) {
      compiled.outputs.push_back(tensor_descriptor(plan.buffers[buffer]));
    }
    for (const auto buffer : source.mutable_state) {
      compiled.mutable_state.push_back(tensor_descriptor(plan.buffers[buffer]));
    }
    for (const auto operand : source.resident_operands) {
      compiled.resident_operands.push_back(
          operand_descriptor(plan.resident_operands[operand]));
    }
    compiled.descriptor = ResidentNodeDescriptorV1{
        source.operation_id.c_str(),
        source.kernel_id.c_str(),
        plan.target_sm.c_str(),
        source.workspace_bytes,
        source.workspace_alignment,
        compiled.inputs.data(),
        compiled.inputs.size(),
        compiled.outputs.data(),
        compiled.outputs.size(),
        compiled.mutable_state.data(),
        compiled.mutable_state.size(),
        compiled.resident_operands.data(),
        compiled.resident_operands.size(),
    };

    if (source.kind == NodeKind::resident || source.kind == NodeKind::router) {
      const auto* binding = kernels.find_resident(source.kernel_id);
      const auto* plugin = binding == nullptr ? nullptr : &binding->plugin;
      const char* reason = nullptr;
      // Name the node in every rejection: an unregistered kernel ID (a Plugin
      // that forgot to advertise a new ID) was indistinguishable from a
      // validate() failure and cost a debugging round trip on the DGX.
      const auto where = ": node=" + source.node_id + ", operation=" +
                         source.operation_id + ", kernel=" + source.kernel_id;
      if (plugin == nullptr) {
        throw ModelRuntimeError(
            ModelRuntimeErrorCode::unsupported_plugin,
            "no registered Resident Plugin serves this kernel ID" + where);
      }
      if (plugin->validate == nullptr || plugin->create == nullptr ||
          plugin->destroy == nullptr || plugin->launch == nullptr) {
        throw ModelRuntimeError(
            ModelRuntimeErrorCode::unsupported_plugin,
            "Resident Plugin is missing a v1 entry point" + where);
      }
      if (!plugin->validate(&compiled.descriptor, &reason)) {
        throw ModelRuntimeError(
            ModelRuntimeErrorCode::unsupported_plugin,
            (reason == nullptr ? std::string("Resident Plugin rejected a Plan node")
                               : std::string(reason)) + where);
      }
      compiled.launch_resident = plugin->launch;
      compiled.supports_device_position = plugin->supports_device_position;
      const auto [found, inserted] = group_indices.try_emplace(binding, groups.size());
      if (inserted) groups.push_back(Group{binding, {}});
      compiled.resident_activation = found->second;
      groups[found->second].nodes.push_back(&compiled.descriptor);
      continue;
    }
    const auto& domain = plan.routed_domains[compiled.domain];
    compiled.routed_domain = RoutedDomainDescriptorV1{
        domain.layer_id, domain.expert_id_start, domain.expert_count,
        domain.top_k};
    try {
      state.stores[domain.expert_pool]->validate_routed_node(
          compiled.descriptor, compiled.routed_domain);
    } catch (const ExpertStoreError& error) {
      throw ModelRuntimeError(translate(error.code()), error.what());
    }
  }
  state.resident_activations.reserve(groups.size());
  for (const auto& group : groups) {
    const auto& binding = *group.binding;
    const char* reason = nullptr;
    ResidentActivation activation{
        binding.activation_input,
        {nullptr, binding.plugin.destroy}};
    activation.instance.reset(binding.plugin.create(
        activation.input_owner.get(), group.nodes.data(), group.nodes.size(), &reason));
    if (activation.instance == nullptr) {
      throw ModelRuntimeError(
          ModelRuntimeErrorCode::unsupported_plugin,
          reason == nullptr ? "Resident Plugin activation failed" : reason);
    }
    state.resident_activations.push_back(std::move(activation));
  }
}

void validate_region(const MemoryRegion& region, const MemoryKind kind,
                     const std::size_t bytes, const std::size_t alignment) {
  if (bytes == 0) return;
  if (region.device == nullptr || region.bytes < bytes ||
      region.bytes > UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(region.device) ||
      region.alignment < alignment || !is_power_of_two(region.alignment) ||
      reinterpret_cast<std::uintptr_t>(region.device) % alignment != 0 ||
      (kind == MemoryKind::host_mapped &&
       (region.host == nullptr ||
        region.bytes > UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(region.host) ||
        reinterpret_cast<std::uintptr_t>(region.host) % alignment != 0))) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                            "execution platform returned an invalid allocation");
  }
}

void allocate_slots(detail::ModelRuntimeState& state) {
  const auto count = state.model.plan.max_sessions;
  state.slots.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    state.slots.push_back(std::make_unique<SessionSlot>());
    auto& slot = *state.slots.back();
    slot.conversations.resize(state.bank_memory.state_count);
    for (auto& conversation : slot.conversations) {
      conversation.device_arena = state.platform->allocate(MemoryKind::device,
          state.persistent_device_bytes, state.persistent_device_alignment);
      validate_region(conversation.device_arena, MemoryKind::device,
                      state.persistent_device_bytes, state.persistent_device_alignment);
      conversation.mapped_arena = state.platform->allocate(MemoryKind::host_mapped,
          state.persistent_mapped_bytes, state.persistent_mapped_alignment);
      validate_region(conversation.mapped_arena, MemoryKind::host_mapped,
                      state.persistent_mapped_bytes, state.persistent_mapped_alignment);
    }
    slot.device_arena = state.platform->allocate(
        MemoryKind::device, state.device_bytes, state.device_alignment);
    validate_region(slot.device_arena, MemoryKind::device, state.device_bytes,
                    state.device_alignment);
    slot.mapped_arena = state.platform->allocate(
        MemoryKind::host_mapped, state.mapped_bytes, state.mapped_alignment);
    validate_region(slot.mapped_arena, MemoryKind::host_mapped,
                    state.mapped_bytes, state.mapped_alignment);
    slot.workspace = state.platform->allocate(
        MemoryKind::device, state.workspace_bytes, state.workspace_alignment);
    validate_region(slot.workspace, MemoryKind::device, state.workspace_bytes,
                    state.workspace_alignment);
    // MIRAGE_RUNTIME_STREAM_PRIORITY=1: the session stream (Plan order, the
    // routed owner and its collectives) gets the device's highest priority, so
    // SMs freed by forked side-stream work go to it first. Scheduling only.
    static const bool priority = [] {
      const char* value = std::getenv("MIRAGE_RUNTIME_STREAM_PRIORITY");
      return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    slot.stream = priority ? state.platform->create_priority_stream()
                           : state.platform->create_stream();
    slot.event = state.platform->create_event();
    if (slot.stream == 0 || slot.event == 0) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                              "execution platform returned an invalid handle");
    }
    slot.launches.resize(state.nodes.size());
    slot.input_pointers.resize(state.total_node_inputs);
    slot.output_pointers.resize(state.total_node_outputs);
    slot.mutable_pointers.resize(state.total_node_state);
    slot.operand_pointers.resize(state.total_node_operands);
    slot.demand.resize(state.maximum_demand);
    slot.route_snapshot.resize(state.maximum_routes);
    slot.route_bindings.resize(state.maximum_routes);
    slot.expert_lookup.resize(state.maximum_domain_experts);
    std::size_t inputs = 0, outputs = 0, mutable_state = 0, operands = 0;
    const auto at = [](auto& pointers, const std::size_t offset) {
      return pointers.empty() ? nullptr : pointers.data() + offset;
    };
    for (std::size_t node = 0; node < state.nodes.size(); ++node) {
      const auto& source = state.model.plan.nodes[node];
      slot.launches[node] = ResidentLaunchV1{
          &state.nodes[node].descriptor, at(slot.input_pointers, inputs),
          at(slot.output_pointers, outputs), at(slot.mutable_pointers, mutable_state),
          at(slot.operand_pointers, operands), slot.workspace.device, 0, 0, 0,
          reinterpret_cast<void*>(slot.stream)};
      for (const auto buffer : source.inputs)
        slot.input_pointers[inputs++] = state.buffer_device(slot, buffer);
      for (const auto buffer : source.outputs)
        slot.output_pointers[outputs++] = state.buffer_device(slot, buffer);
      for (const auto buffer : source.mutable_state)
        slot.mutable_pointers[mutable_state++] = state.buffer_device(slot, buffer);
      for (const auto operand : source.resident_operands)
        slot.operand_pointers[operands++] = state.operand_pointers[operand];
    }
  }
}

[[nodiscard]] BufferView buffer_view(detail::ModelRuntimeState& state,
                                     SessionSlot& slot,
                                     const std::size_t index) noexcept {
  const auto& buffer = state.model.plan.buffers[index];
  BufferView view{state.buffer_device(slot, index),
                  state.buffer_host(slot, index),
                  buffer.bytes,
                  buffer.dtype,
                  buffer.rank,
                  {},
                  {}};
  std::copy(buffer.shape.begin(), buffer.shape.end(), view.shape);
  std::copy(buffer.element_strides.begin(), buffer.element_strides.end(),
            view.element_strides);
  return view;
}

}  // namespace

ModelRuntimeError::ModelRuntimeError(const ModelRuntimeErrorCode code,
                                     std::string message)
    : std::runtime_error(std::move(message)), code_(code) {}

std::unique_ptr<ModelRuntime> ModelRuntime::activate(
    ActivatedModel model, KernelRegistry& kernels,
    std::shared_ptr<ExecutionPlatform> platform,
    std::vector<std::shared_ptr<ExpertStorePort>> expert_stores,
    ConversationStateConfig states) {
  if (platform == nullptr) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "execution platform is absent");
  }
  validate_plan_shape(model, expert_stores);
  auto state = std::make_shared<detail::ModelRuntimeState>(
      std::move(model), std::move(platform), std::move(expert_stores));
  bind_operands(*state);
  build_layout(*state, states);
  compile_nodes(*state, kernels);
  try {
    allocate_slots(*state);
  } catch (const PlatformError& error) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                            error.what());
  }
  return std::unique_ptr<ModelRuntime>(new ModelRuntime(std::move(state)));
}

ModelRuntime::ModelRuntime(
    std::shared_ptr<detail::ModelRuntimeState> state) noexcept
    : state_(std::move(state)) {}

ModelRuntime::~ModelRuntime() { shutdown(); }

ModelSession ModelRuntime::open_session() {
  auto state = state_;
  std::size_t selected = no_index;
  std::unique_lock<std::mutex> slot_lock;
  {
    std::lock_guard lock(state->slots_mutex);
    if (state->shutting_down.load(std::memory_order_acquire)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                              "ModelRuntime is shutting down");
    }
    for (std::size_t index = 0; index < state->slots.size(); ++index) {
      if (!state->slots[index]->in_use) {
        if (state->next_session_id == 0) {
          throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                                  "ModelSession identifier space is exhausted");
        }
        selected = index;
        auto& slot = *state->slots[index];
        slot.in_use = true;
        slot_lock = std::unique_lock<std::mutex>(slot.mutex);
        slot.cancelled.store(false, std::memory_order_release);
        slot.poisoned = false;
        slot.position = 0;
        break;
      }
    }
  }
  if (selected == no_index) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                            "all preallocated ModelSession slots are in use");
  }
  auto& slot = *state->slots[selected];
  try {
    state->release_all_demands(selected);
    if (slot.conversations.empty()) {
      state->zero_session_state(slot);
    } else {
      const auto first = reserve_bank_identities(slot.conversations.size());
      for (std::size_t i = 0; i < slot.conversations.size(); ++i) {
        slot.active_conversation = i;
        auto& conversation = slot.conversations[i];
        conversation.handle = {first + i, 1};
        conversation.session_id = first + i;
        conversation.position = 0;
        state->zero_session_state(slot);
      }
      slot.active_conversation = 0;
      state->bind_pointers(slot);
    }

    // Session publication linearizes here.  shutdown() changes
    // shutting_down while holding the same mutex, so an initialization that
    // overlaps an already-linearized shutdown is rolled back and never
    // becomes externally observable.
    std::lock_guard lock(state->slots_mutex);
    if (state->shutting_down.load(std::memory_order_acquire)) {
      slot.in_use = false;
      throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                              "ModelRuntime shut down during session initialization");
    }
    if (state->next_session_id == 0) {
      slot.in_use = false;
      throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                              "ModelSession identifier space is exhausted");
    }
    slot.session_id = state->next_session_id++;
    if (!slot.conversations.empty()) slot.session_id = slot.conversations[0].session_id;
    ++state->active_sessions;
  } catch (const PlatformError& error) {
    state->quiesce_slot(slot);
    state->release_all_demands(selected);
    std::lock_guard lock(state->slots_mutex);
    slot.in_use = false;
    if (state->shutting_down.load(std::memory_order_acquire)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                              "ModelRuntime shut down during session initialization");
    }
    throw ModelRuntimeError(ModelRuntimeErrorCode::launch_failure, error.what());
  } catch (...) {
    state->quiesce_slot(slot);
    state->release_all_demands(selected);
    std::lock_guard lock(state->slots_mutex);
    slot.in_use = false;
    if (state->shutting_down.load(std::memory_order_acquire)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                              "ModelRuntime shut down during session initialization");
    }
    throw;
  }
  return ModelSession(std::move(state), selected);
}

ModelRuntimeSnapshot ModelRuntime::snapshot() const noexcept {
  auto state = state_;
  std::lock_guard lock(state->slots_mutex);
  return ModelRuntimeSnapshot{
      state->slots.size(),
      state->active_sessions,
      state->all_reserved_session_bytes,
      state->successful_steps.load(std::memory_order_relaxed),
      state->failed_steps.load(std::memory_order_relaxed),
      state->cancellations.load(std::memory_order_relaxed),
      state->shutting_down.load(std::memory_order_acquire),
  };
}

StateBankMemory ModelRuntime::state_bank_memory() const noexcept {
  std::lock_guard lock(state_->slots_mutex);
  return state_->bank_memory;
}

std::size_t ModelRuntime::enable_side_forks(const std::span<const std::string> kernel_ids) {
  auto& state = *state_;
  std::lock_guard lock(state.slots_mutex);
  if (state.shutting_down.load(std::memory_order_acquire)) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down, "ModelRuntime is shutting down");
  }
  if (state.next_session_id != 1 || !state.fork_node.empty()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "side forks must be enabled once, before the first ModelSession");
  }
  if (kernel_ids.empty() || !state.platform->supports_stream_wait()) return 0;
  const auto& plan = state.model.plan;
  const auto shares = [](const std::vector<std::size_t>& left,
                         std::initializer_list<const std::vector<std::size_t>*> right) {
    for (const auto buffer : left)
      for (const auto* values : right)
        if (std::find(values->begin(), values->end(), buffer) != values->end()) return true;
    return false;
  };
  std::vector<std::size_t> forks(plan.nodes.size(), no_index);
  std::size_t count = 0, bytes = 0, alignment = 1;
  for (std::size_t routed = 0; routed + 1 < plan.nodes.size(); ++routed) {
    const auto side = routed + 1;
    const auto& r = plan.nodes[routed];
    const auto& s = plan.nodes[side];
    if (state.nodes[routed].kind != NodeKind::routed_expert ||
        state.nodes[side].kind != NodeKind::resident ||
        std::find(kernel_ids.begin(), kernel_ids.end(), s.kernel_id) == kernel_ids.end())
      continue;
    // The side node runs alongside the routed node: neither may write what
    // the other reads or writes (Plan buffers never alias in the session arena).
    if (shares(s.outputs, {&r.inputs, &r.outputs, &r.mutable_state}) ||
        shares(s.mutable_state, {&r.inputs, &r.outputs, &r.mutable_state}) ||
        shares(r.outputs, {&s.inputs}) || shares(r.mutable_state, {&s.inputs}))
      continue;
    forks[routed] = side;
    bytes = std::max(bytes, s.workspace_bytes);
    alignment = std::max(alignment, s.workspace_alignment);
    ++count;
  }
  if (count == 0) return 0;
  auto bank_memory = state.bank_memory;
  if (bank_memory.state_count) {
    const auto metadata = checked_product(plan.nodes.size(),
        sizeof(ResidentLaunchV1) + sizeof(std::size_t), "side fork metadata");
    const auto extra = checked_add(bytes, metadata, "side fork payload");
    bank_memory.lane_bytes = checked_add(bank_memory.lane_bytes, extra, "bank side lane");
    bank_memory.total_bytes = checked_add(bank_memory.total_bytes, extra, "bank side total");
    if (bank_memory.total_bytes > state.bank_budget) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                              "side forks exceed conversation bank payload budget");
    }
  }
  const auto cleanup = [&]() noexcept {
    for (const auto& slot_ptr : state.slots) {
      auto& slot = *slot_ptr;
      if (slot.side_event) state.platform->destroy_event(slot.side_event);
      if (slot.fork_event) state.platform->destroy_event(slot.fork_event);
      if (slot.side_stream) state.platform->destroy_stream(slot.side_stream);
      state.platform->release(slot.side_workspace);
      slot.side_event = slot.fork_event = 0;
      slot.side_stream = 0;
      slot.side_workspace = {};
      std::vector<ResidentLaunchV1>().swap(slot.side_launches);
    }
  };
  try {
    for (const auto& slot_ptr : state.slots) {
      auto& slot = *slot_ptr;
      slot.side_workspace = state.platform->allocate(MemoryKind::device, bytes, alignment);
      validate_region(slot.side_workspace, MemoryKind::device, bytes, alignment);
      slot.side_stream = state.platform->create_stream();
      slot.fork_event = state.platform->create_event();
      slot.side_event = state.platform->create_event();
      if (slot.side_stream == 0 || slot.fork_event == 0 || slot.side_event == 0) {
        throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                                "execution platform returned an invalid handle");
      }
      slot.side_launches = slot.launches;
      for (const auto side : forks) {
        if (side == no_index) continue;
        slot.side_launches[side].workspace = slot.side_workspace.device;
        slot.side_launches[side].stream = reinterpret_cast<void*>(slot.side_stream);
      }
    }
  } catch (const PlatformError& error) {
    cleanup();
    throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted, error.what());
  } catch (...) {
    cleanup();
    throw;
  }
  if (bank_memory.state_count) {
    state.bank_memory = bank_memory;
    state.reserved_session_bytes = state.all_reserved_session_bytes = bank_memory.total_bytes;
  }
  state.fork_node = std::move(forks);
  return count;
}

BufferView ModelRuntime::resident_view(const std::string_view view_id) const {
  const auto& plan = state_->model.plan;
  for (std::size_t index = 0; index < plan.resident_operands.size(); ++index) {
    const auto& operand = plan.resident_operands[index];
    if (operand.view_id != view_id) continue;
    BufferView view{const_cast<void*>(state_->operand_pointers[index]),
                    nullptr, operand.bytes, operand.dtype, operand.rank};
    for (std::size_t axis = 0; axis < 4; ++axis) {
      view.shape[axis] = operand.shape[axis];
      view.element_strides[axis] = operand.element_strides[axis];
    }
    return view;
  }
  throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                          "Plan has no Resident view " + std::string(view_id));
}

SharedOperandBinding ModelRuntime::export_operand(const std::string_view view_id) const {
  const auto& plan = state_->model.plan;
  for (std::size_t index = 0; index < plan.resident_operands.size(); ++index) {
    const auto& operand = plan.resident_operands[index];
    if (operand.view_id != view_id) continue;
    std::shared_ptr<const void> owner = state_->model.resident.owner;
    if (operand.shared) {
      for (const auto& binding : state_->model.shared_operands) {
        if (binding.view_id == operand.view_id) owner = binding.owner;
      }
    }
    if (owner == nullptr || state_->operand_pointers[index] == nullptr) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                              "Resident view has no retained owner: " + std::string(view_id));
    }
    return SharedOperandBinding{operand.view_id, state_->operand_pointers[index], operand.bytes,
                                operand.dtype, operand.rank, operand.shape,
                                operand.element_strides, std::move(owner)};
  }
  throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                          "Plan has no Resident view " + std::string(view_id));
}

void ModelRuntime::shutdown() noexcept {
  auto state = state_;
  if (state == nullptr) return;
  {
    std::lock_guard lock(state->slots_mutex);
    if (state->shutting_down.exchange(true, std::memory_order_acq_rel)) {
      return;
    }
    // The exchange above is the shutdown linearization point.  Cancellation
    // is published in the same critical section as the open_session()
    // publication decision, so initialization cannot clear it afterwards.
    for (const auto& slot : state->slots) {
      slot->cancelled.store(true, std::memory_order_release);
    }
  }
  for (const auto& store : state->stores) store->shutdown();
}

ModelSession::ModelSession(std::shared_ptr<detail::ModelRuntimeState> state,
                           const std::size_t slot) noexcept
    : state_(std::move(state)), slot_(slot) {}

ModelSession::~ModelSession() noexcept { close(); }

ModelSession::ModelSession(ModelSession&& other) noexcept
    : state_(std::move(other.state_)), slot_(other.slot_) {}

ModelSession& ModelSession::operator=(ModelSession&& other) noexcept {
  if (this != &other) {
    close();
    state_ = std::move(other.state_);
    slot_ = other.slot_;
  }
  return *this;
}

std::size_t ModelSession::input_count() const noexcept {
  return state_ == nullptr ? 0 : state_->input_buffers.size();
}

BufferView ModelSession::input(const std::size_t ordinal) const {
  if (state_ == nullptr || ordinal >= state_->input_buffers.size()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "ModelSession input ordinal is invalid");
  }
  auto& slot = *state_->slots[slot_];
  return buffer_view(*state_, slot, state_->input_buffers[ordinal]);
}

std::size_t ModelSession::output_count() const noexcept {
  return state_ == nullptr ? 0 : state_->model.plan.output_buffers.size();
}

BufferView ModelSession::output(const std::size_t ordinal) const {
  if (state_ == nullptr || ordinal >= state_->model.plan.output_buffers.size()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "ModelSession output ordinal is invalid");
  }
  auto& slot = *state_->slots[slot_];
  return buffer_view(*state_, slot,
                     state_->model.plan.output_buffers[ordinal]);
}

const std::string& ModelSession::input_id(const std::size_t ordinal) const {
  if (state_ == nullptr || ordinal >= state_->input_buffers.size()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "ModelSession input ordinal is invalid");
  }
  return state_->model.plan.buffers[state_->input_buffers[ordinal]].buffer_id;
}

const std::string& ModelSession::output_id(const std::size_t ordinal) const {
  if (state_ == nullptr || ordinal >= state_->model.plan.output_buffers.size()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "ModelSession output ordinal is invalid");
  }
  return state_->model.plan.buffers[state_->model.plan.output_buffers[ordinal]].buffer_id;
}

std::size_t ModelSession::state_count() const noexcept {
  return state_ == nullptr ? 0 : state_->state_buffers.size();
}

BufferView ModelSession::state(const std::size_t ordinal) const {
  if (state_ == nullptr || ordinal >= state_->state_buffers.size()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "ModelSession state ordinal is invalid");
  }
  auto& slot = *state_->slots[slot_];
  return buffer_view(*state_, slot, state_->state_buffers[ordinal]);
}

const std::string& ModelSession::state_id(const std::size_t ordinal) const {
  if (state_ == nullptr || ordinal >= state_->state_buffers.size()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "ModelSession state ordinal is invalid");
  }
  return state_->model.plan.buffers[state_->state_buffers[ordinal]].buffer_id;
}

std::size_t ModelSession::conversation_state_count() const noexcept {
  return state_ ? state_->bank_memory.state_count : 0;
}

ConversationStateSnapshot ModelSession::conversation_state(std::size_t ordinal) const {
  if (!state_) throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session, "ModelSession is closed");
  auto& slot = *state_->slots[slot_];
  std::lock_guard lock(slot.mutex);
  require_index(ordinal, slot.conversations.size(), "conversation state");
  const auto& conversation = slot.conversations[ordinal];
  return {conversation.handle, conversation.position, state_->model.plan.max_positions};
}

ConversationStateHandle ModelSession::active_state() const {
  if (!state_) throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session, "ModelSession is closed");
  auto& slot = *state_->slots[slot_];
  std::lock_guard lock(slot.mutex);
  require_index(slot.active_conversation, slot.conversations.size(), "conversation state");
  return slot.conversations[slot.active_conversation].handle;
}

void ModelSession::bind_state(ConversationStateHandle handle) {
  if (!state_) throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session, "ModelSession is closed");
  auto& slot = *state_->slots[slot_];
  std::lock_guard lock(slot.mutex);
  if (slot.conversations.empty())
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan, "conversation bank is disabled");
  if (state_->shutting_down.load(std::memory_order_acquire))
    throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down, "ModelRuntime is shutting down");
  if (slot.poisoned)
    throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session, "ModelSession must be reset after failure");
  if (slot.cancelled.load(std::memory_order_acquire))
    throw ModelRuntimeError(ModelRuntimeErrorCode::cancelled, "ModelSession execution was cancelled");
  for (std::size_t i = 0; i < slot.conversations.size(); ++i) {
    const auto& conversation = slot.conversations[i];
    if (conversation.handle != handle) continue;
    slot.active_conversation = i;
    slot.position = conversation.position;
    slot.session_id = conversation.session_id;
    state_->bind_pointers(slot);
    return;
  }
  throw ModelRuntimeError(ModelRuntimeErrorCode::stale_generation, "invalid conversation handle or generation");
}

void ModelSession::set_position(const std::uint64_t position) {
  if (state_ == nullptr) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session,
                            "ModelSession is closed");
  }
  auto state = state_;
  auto& slot = *state->slots[slot_];
  std::lock_guard lock(slot.mutex);
  if (state->shutting_down.load(std::memory_order_acquire)) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                            "ModelRuntime is shutting down");
  }
  if (slot.poisoned) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session,
                            "ModelSession must be reset after failure");
  }
  if (position > state->model.plan.max_positions) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::position_overflow,
                            "ModelSession position exceeds compiled limits");
  }
  state->commit_position(slot, position);
}

void ModelSession::prepare_device_graph() {
  if (!state_) throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session, "ModelSession is closed");
  auto state = state_;
  auto& slot = *state->slots[slot_];
  std::lock_guard lock(slot.mutex);
  if (state->bank_memory.state_count) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::unsupported_plugin,
                            "conversation banks require eager execution");
  }
  if (!state->platform->supports_graphs() ||
      std::any_of(state->nodes.begin(), state->nodes.end(), [](const auto& node) {
        return node.kind != NodeKind::routed_expert && !node.supports_device_position;
      })) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::unsupported_plugin,
                            "Plan/platform does not admit device-position graph replay");
  }
  if (slot.graph || slot.position != 0 || slot.poisoned || slot.cancelled.load() || state->shutting_down.load()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session,
                            "graph preparation requires a fresh active ModelSession");
  }
  bool capturing = false;
  GraphHandle graph = 0;
  const auto cleanup = [&]() noexcept {
    if (capturing) state->platform->abort_graph(slot.stream);
    state->quiesce_slot(slot);
    if (graph) state->platform->destroy_graph(graph);
    state->platform->release(slot.graph_cursor);
    slot.graph_cursor = {};
    for (auto& launch : slot.launches) launch.device_position = nullptr;
    state->release_all_demands(slot_);
    slot.poisoned = true;
  };
  try {
    slot.graph_cursor = state->platform->allocate(MemoryKind::host_mapped, sizeof(std::uint64_t), alignof(std::uint64_t));
    const auto& cursor = slot.graph_cursor;
    if (!cursor.host || !cursor.device || !cursor.handle || cursor.bytes < sizeof(std::uint64_t) ||
        reinterpret_cast<std::uintptr_t>(cursor.host) % alignof(std::uint64_t) ||
        reinterpret_cast<std::uintptr_t>(cursor.device) % alignof(std::uint64_t) ||
        reinterpret_cast<std::uintptr_t>(cursor.host) > UINTPTR_MAX - sizeof(std::uint64_t) ||
        reinterpret_cast<std::uintptr_t>(cursor.device) > UINTPTR_MAX - sizeof(std::uint64_t)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted, "invalid graph cursor allocation");
    }
    std::memcpy(cursor.host, &slot.position, sizeof(slot.position));
    for (const auto& store : state->stores) store->begin_step(slot_, slot.stream, false);
    state->platform->begin_graph(slot.stream);
    capturing = true;
    state->emit_nodes(slot, slot_, 1, slot.position, true, state->nodes.size());
    // finish_graph owns terminating capture, even if instantiate/upload fails.
    capturing = false;
    graph = state->platform->finish_graph(slot.stream);
    if (!graph) throw ModelRuntimeError(ModelRuntimeErrorCode::launch_failure, "empty prepared graph");
    if (state->shutting_down.load() || slot.cancelled.load()) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::cancelled, "graph preparation was cancelled");
    }
    for (const auto& store : state->stores) store->begin_step(slot_, slot.stream, false);
    for (auto& launch : slot.launches) launch.device_position = nullptr;
    slot.graph = graph;
  } catch (const ModelRuntimeError&) {
    cleanup(); throw;
  } catch (const ExpertStoreError& error) {
    cleanup(); throw ModelRuntimeError(translate(error.code()), error.what());
  } catch (const std::exception& error) {
    cleanup(); throw ModelRuntimeError(ModelRuntimeErrorCode::launch_failure, error.what());
  }
}

bool ModelSession::supports_state_only() const noexcept {
  return state_ != nullptr && state_->terminal_output_start != 0 &&
         state_->terminal_output_start < state_->nodes.size();
}

void ModelSession::run(const std::size_t tokens) { run_impl(tokens, false, tokens); }

void ModelSession::run_state_only(const std::size_t tokens) {
  run_impl(tokens, true, tokens);
}

void ModelSession::run_state_only_chunk(const std::size_t positions) {
  run_impl(1, true, positions);
}

void ModelSession::run_impl(const std::size_t tokens, const bool state_only,
                            const std::size_t commit) {
  if (state_ == nullptr) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session,
                            "ModelSession is closed");
  }
  auto state = state_;
  if (state_only && !supports_state_only()) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "Plan has no terminal output-only suffix");
  }
  auto& slot = *state->slots[slot_];
  std::lock_guard lock(slot.mutex);

  auto fail = [&](const ModelRuntimeErrorCode code) noexcept {
    state->quiesce_slot(slot);
    state->release_all_demands(slot_);
    slot.poisoned = true;
    state->failed_steps.fetch_add(1, std::memory_order_relaxed);
    if (code == ModelRuntimeErrorCode::cancelled) {
      state->cancellations.fetch_add(1, std::memory_order_relaxed);
    }
  };

  try {
    if (state->shutting_down.load(std::memory_order_acquire)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                              "ModelRuntime is shutting down");
    }
    if (slot.poisoned) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session,
                              "ModelSession must be reset after failure");
    }
    if (slot.cancelled.load(std::memory_order_acquire)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::cancelled,
                              "ModelSession execution was cancelled");
    }
    if (tokens == 0 || tokens > state->maximum_step_tokens || commit < tokens ||
        commit > state->model.plan.max_positions - slot.position) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::position_overflow,
                              "ModelSession position exceeds compiled limits");
    }

    for (const auto& store : state->stores)
      store->begin_step(slot_, slot.stream,
                        tokens == 1 && slot.graph != 0 && !state_only);
    const bool replay = tokens == 1 && slot.graph != 0 && !state_only;
    if (replay) {
      std::memcpy(slot.graph_cursor.host, &slot.position, sizeof(slot.position));
      std::atomic_thread_fence(std::memory_order_release);
      state->platform->launch_graph(slot.graph, slot.stream);
      state->complete(slot);
    } else {
      state->emit_nodes(slot, slot_, tokens, slot.position, false,
                        state_only ? state->terminal_output_start
                                   : state->nodes.size());
    }
    for (const auto& store : state->stores) store->complete_step(slot_);
    if (state->shutting_down.load(std::memory_order_acquire)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                              "ModelRuntime stopped during step completion");
    }
    if (slot.cancelled.load(std::memory_order_acquire)) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::cancelled,
                              "ModelSession cancelled during step completion");
    }
    state->commit_position(slot, slot.position + commit);
    state->successful_steps.fetch_add(1, std::memory_order_relaxed);
  } catch (const ExpertStoreError& error) {
    const auto code = translate(error.code());
    if (code == ModelRuntimeErrorCode::cancelled &&
        state->shutting_down.load(std::memory_order_acquire)) {
      fail(ModelRuntimeErrorCode::shutting_down);
      throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                              "ModelRuntime shut down during Expert dispatch");
    }
    // Retire work and Leases before allocating the diagnostic. A bad_alloc
    // thrown inside this handler is not caught by the sibling handlers below.
    fail(code);
    throw ModelRuntimeError(code, error.what());
  } catch (const PlatformError& error) {
    fail(ModelRuntimeErrorCode::launch_failure);
    throw ModelRuntimeError(ModelRuntimeErrorCode::launch_failure, error.what());
  } catch (const ModelRuntimeError& error) {
    if (error.code() == ModelRuntimeErrorCode::cancelled &&
        state->shutting_down.load(std::memory_order_acquire)) {
      fail(ModelRuntimeErrorCode::shutting_down);
      throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                              "ModelRuntime shut down during execution");
    }
    fail(error.code());
    throw;
  } catch (const std::exception& error) {
    fail(ModelRuntimeErrorCode::launch_failure);
    throw ModelRuntimeError(ModelRuntimeErrorCode::launch_failure, error.what());
  }
}

void ModelSession::cancel() noexcept {
  if (state_ != nullptr) {
    state_->slots[slot_]->cancelled.store(true, std::memory_order_release);
  }
}

void ModelSession::reset() {
  if (state_ == nullptr) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::poisoned_session,
                            "ModelSession is closed");
  }
  auto state = state_;
  auto& slot = *state->slots[slot_];
  std::lock_guard lock(slot.mutex);
  if (state->shutting_down.load(std::memory_order_acquire)) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::shutting_down,
                            "ModelRuntime is shutting down");
  }
  std::uint64_t identity = 0;
  if (!slot.conversations.empty()) {
    if (slot.conversations[slot.active_conversation].handle.generation == UINT64_MAX) {
      throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted,
                              "conversation generation space is exhausted");
    }
    identity = reserve_bank_identities(1);
  }
  state->quiesce_slot(slot);
  state->release_all_demands(slot_);
  if (identity) {
    auto& conversation = slot.conversations[slot.active_conversation];
    ++conversation.handle.generation;
    conversation.session_id = slot.session_id = identity;
  }
  slot.cancelled.store(false, std::memory_order_release);
  slot.poisoned = false;
  state->commit_position(slot, 0);
  try {
    state->zero_session_state(slot);
  } catch (const PlatformError& error) {
    state->quiesce_slot(slot);
    slot.poisoned = true;
    throw ModelRuntimeError(ModelRuntimeErrorCode::launch_failure, error.what());
  } catch (...) {
    state->quiesce_slot(slot);
    slot.poisoned = true;
    throw;
  }
}

ModelSessionSnapshot ModelSession::snapshot() const noexcept {
  if (state_ == nullptr) return {};
  auto& slot = *state_->slots[slot_];
  std::lock_guard lock(slot.mutex);
  return ModelSessionSnapshot{
      slot.position,
      state_->reserved_session_bytes,
      slot.cancelled.load(std::memory_order_acquire),
      slot.poisoned,
      state_->model.plan.max_positions,
  };
}

void ModelSession::close() noexcept {
  auto state = std::move(state_);
  if (state == nullptr) return;
  auto& slot = *state->slots[slot_];
  {
    std::lock_guard lock(slot.mutex);
    slot.cancelled.store(true, std::memory_order_release);
    state->quiesce_slot(slot);
    state->release_all_demands(slot_);
    if (slot.graph) state->platform->destroy_graph(slot.graph);
    slot.graph = 0;
    state->platform->release(slot.graph_cursor);
    slot.graph_cursor = {};
    slot.poisoned = false;
    slot.position = 0;
  }
  {
    std::lock_guard lock(state->slots_mutex);
    slot.in_use = false;
    if (state->active_sessions != 0) --state->active_sessions;
  }
}

}  // namespace mirage::model_runtime_candidate
