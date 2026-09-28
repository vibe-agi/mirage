// External Plugin/Driver contract tests only. No CUDA/model numeric emulation.
#include "producer_negative.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace mirage;
namespace p = mirage::experiments::layer0_producer_negative;
namespace {
constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
constexpr auto launch_failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
constexpr std::size_t page_bytes = 41984;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// A bounded external Driver queue: metadata is copied at submission, while
// pointed-to storage is read/written only when the stream is drained.
struct Driver {
  enum class Kind { copy, set, producer, consumer };
  struct Operation {
    Kind kind{};
    void* destination{};
    const void* source{};
    std::size_t bytes{};
    std::int32_t value{};
    void* stream{};
  };
  std::array<Operation, 1024> pending{};
  std::size_t count{}, io_attempts{}, fail_at{}, drain_calls{};
  unsigned selector_calls{}, sparse_calls{}, destroyed_delegates{};
  bool fail_drain{}, drop_set{}, fail_selector{}, fail_sparse{};
  bool destroy_saw_live_input{};
  std::uint64_t selector_position{}, sparse_position{};
  const void* consumed_cache{};
  std::int32_t consumed_id{-1};
  std::byte consumed_first{}, consumed_second{};

  bool append(Operation operation) noexcept {
    if (count == pending.size()) return false;
    pending[count++] = operation;
    return true;
  }
  bool submit(Operation operation) noexcept {
    ++io_attempts;
    return io_attempts != fail_at && append(operation);
  }
  void finish() noexcept {
    for (std::size_t i = 0; i < count; ++i) {
      const auto& operation = pending[i];
      switch (operation.kind) {
        case Kind::copy:
          std::memcpy(operation.destination, operation.source, operation.bytes);
          break;
        case Kind::set:
          if (!drop_set)
            std::memcpy(operation.destination, &operation.value, sizeof(operation.value));
          break;
        case Kind::producer: {
          // External Plugin fixture payload, not any model's Top-K algorithm.
          auto* ids = static_cast<std::int32_t*>(operation.destination);
          std::fill_n(ids, 2048, -1);
          for (std::int32_t j = 0; j <= operation.value; ++j) ids[j] = j;
          break;
        }
        case Kind::consumer:
          std::memcpy(&consumed_id, operation.source, sizeof(consumed_id));
          consumed_first = static_cast<const std::byte*>(operation.destination)[0];
          consumed_second = static_cast<const std::byte*>(operation.destination)[page_bytes];
          break;
      }
    }
    count = 0;
  }
};
thread_local Driver* active_driver{};

bool set_i32(void* destination, std::int32_t value, void* stream) noexcept {
  return active_driver && active_driver->submit(
      {Driver::Kind::set, destination, nullptr, 0, value, stream});
}
bool copy(void* destination, const void* source, std::size_t bytes, void* stream) noexcept {
  return active_driver && active_driver->submit(
      {Driver::Kind::copy, destination, source, bytes, 0, stream});
}
bool drain(void* stream) noexcept {
  if (!active_driver) return false;
  ++active_driver->drain_calls;
  if (active_driver->fail_drain) return false;
  for (std::size_t i = 0; i < active_driver->count; ++i)
    if (active_driver->pending[i].stream != stream) return false;
  active_driver->finish();
  return true;
}

struct Memory {
  alignas(256) std::array<std::byte, 4096> index_query{};
  alignas(256) std::array<std::byte, 128> weights{};
  alignas(256) std::array<std::byte, 16896> index_cache{};
  alignas(256) std::array<std::int32_t, 2048> selected{};
  alignas(256) std::array<std::byte, 73728> query{};
  alignas(256) std::array<std::byte, p::cache_bytes> cache{}, scratch{};
  alignas(256) std::array<std::byte, 65536> output{};
  alignas(256) std::array<std::byte, 2105856> workspace{};
  alignas(256) std::array<std::byte, p::audit_bytes> audit{};
  Driver* driver{};
  bool alive{true};
  explicit Memory(Driver& external) : driver(&external) {
    selected.fill(-1);
    query.fill(std::byte{0x33});
    std::fill_n(cache.data(), page_bytes, std::byte{0x11});
    std::fill_n(cache.data() + page_bytes, page_bytes, std::byte{0x22});
  }
};

bool validate(const ResidentNodeDescriptorV1* node, const char**) {
  // The external delegate checks the complete physical descriptor admission.
  return node && node->operation_id && node->kernel_id && node->target_sm &&
      node->input_count == 3 && node->inputs && node->output_count == 1 && node->outputs &&
      node->workspace_bytes && node->workspace_alignment == 256;
}
void* create(const void* input, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char**) {
  if (!input || !nodes || count != 2 || !validate(nodes[0], nullptr) ||
      !validate(nodes[1], nullptr)) return nullptr;
  return const_cast<void*>(input);
}
void destroy(void* opaque) {
  auto& memory = *static_cast<Memory*>(opaque);
  ++memory.driver->destroyed_delegates;
  memory.driver->destroy_saw_live_input = memory.alive;
}
std::int32_t launch(void* opaque, const ResidentLaunchV1* request) {
  auto& memory = *static_cast<Memory*>(opaque);
  auto& driver = *memory.driver;
  if (std::string_view(request->descriptor->operation_id) == "layer.0.indexer_topk") {
    ++driver.selector_calls;
    driver.selector_position = request->position;
    if (driver.fail_selector) return launch_failure;
    return driver.append({Driver::Kind::producer, request->outputs[0], nullptr, 0,
                          static_cast<std::int32_t>(request->position), request->stream})
        ? 0 : launch_failure;
  }
  ++driver.sparse_calls;
  driver.sparse_position = request->position;
  driver.consumed_cache = request->inputs[1];
  if (driver.fail_sparse) return launch_failure;
  // Copy launch metadata now. Never retain the wrapper's stack request/input array.
  return driver.append({Driver::Kind::consumer, const_cast<void*>(request->inputs[1]),
                        request->inputs[2], 0, 0, request->stream}) ? 0 : launch_failure;
}
const char* kernel_ids[]{"glm_moe_dsa.sparse_indexer_topk.v1",
                         "glm_moe_dsa.sparse_mla_attention.v1"};
const ResidentKernelPluginV1 delegate{kernel_plugin_abi_v1, "external.adversarial",
                                     kernel_ids, 2, validate, create, destroy, launch};

RuntimeTensorDescriptorV1 tensor(const char* id, std::size_t bytes, ScalarType dtype,
                                std::initializer_list<std::int64_t> shape,
                                std::initializer_list<std::int64_t> strides) {
  RuntimeTensorDescriptorV1 result{};
  result.buffer_id = id;
  result.bytes = bytes;
  result.dtype = dtype;
  result.rank = static_cast<std::uint32_t>(shape.size());
  std::copy(shape.begin(), shape.end(), result.shape);
  std::copy(strides.begin(), strides.end(), result.element_strides);
  return result;
}

struct Fixture {
  Driver driver;
  std::shared_ptr<Memory> memory = std::make_shared<Memory>(driver);
  std::shared_ptr<p::Injection> state;
  ResidentKernelBinding binding;
  // Physical layouts/workspace match the existing indexer_select and sparse_mla
  // native Plugin descriptors. Their kernels are not linked or simulated here.
  std::array<RuntimeTensorDescriptorV1, 3> selector_inputs{
      tensor("index_q", 4096, ScalarType::fp8_e4m3, {1, 32, 128}, {4096, 128, 1}),
      tensor("weights", 128, ScalarType::fp32, {1, 32}, {32, 1}),
      tensor("index_cache", 16896, ScalarType::uint8, {2, 64, 132}, {8448, 132, 1})};
  RuntimeTensorDescriptorV1 selected =
      tensor("selected", p::ids_bytes, ScalarType::int32, {1, 2048}, {2048, 1});
  std::array<RuntimeTensorDescriptorV1, 3> sparse_inputs{
      tensor("query", 73728, ScalarType::bf16, {1, 64, 576}, {36864, 576, 1}),
      tensor("mla_cache", p::cache_bytes, ScalarType::uint8, {2, 64, 656}, {41984, 656, 1}),
      selected};
  RuntimeTensorDescriptorV1 output =
      tensor("attention", 65536, ScalarType::bf16, {1, 64, 512}, {32768, 512, 1});
  ResidentNodeDescriptorV1 selector{}, sparse{};
  std::array<const void*, 3> selector_values{
      memory->index_query.data(), memory->weights.data(), memory->index_cache.data()};
  std::array<const void*, 3> sparse_values{
      memory->query.data(), memory->cache.data(), memory->selected.data()};
  std::array<void*, 1> selector_outputs{memory->selected.data()}, sparse_outputs{memory->output.data()};
  ResidentLaunchV1 request{};
  void* instance{};

  explicit Fixture(p::Case fault = p::Case::control, bool audit_in_workspace = false,
                   bool scratch_in_workspace = false) {
    active_driver = &driver;
    state = std::make_shared<p::Injection>(fault,
        p::Storage{scratch_in_workspace ? memory->workspace.data() : memory->scratch.data(),
                   audit_in_workspace
                       ? std::span<std::byte>{memory->workspace}.first(p::audit_bytes)
                       : std::span<std::byte>{memory->audit}, memory},
        p::DeviceOps{set_i32, copy, copy, drain});
    binding = p::inject(delegate, memory, state);
    selector.operation_id = "layer.0.indexer_topk";
    selector.kernel_id = kernel_ids[0]; selector.target_sm = "sm_121";
    selector.workspace_bytes = 4608; selector.workspace_alignment = 256;
    selector.inputs = selector_inputs.data(); selector.input_count = selector_inputs.size();
    selector.outputs = &selected; selector.output_count = 1;
    sparse.operation_id = "layer.0.sparse_attention";
    sparse.kernel_id = kernel_ids[1]; sparse.target_sm = "sm_121";
    sparse.workspace_bytes = memory->workspace.size(); sparse.workspace_alignment = 256;
    sparse.inputs = sparse_inputs.data(); sparse.input_count = sparse_inputs.size();
    sparse.outputs = &output; sparse.output_count = 1;
    const ResidentNodeDescriptorV1* nodes[]{&selector, &sparse};
    instance = binding.plugin.create(binding.activation_input.get(), nodes, 2, nullptr);
    require(instance != nullptr, "complete external descriptors did not activate");
    request.position = 64; request.tokens = 1; request.session_id = 17;
    request.stream = reinterpret_cast<void*>(0x2000);
    request.workspace = memory->workspace.data();
  }
  ~Fixture() {
    // Runtime must drain before destroying activation or any referenced buffer,
    // including after an intentionally failed Driver drain.
    driver.finish();
    if (instance) binding.plugin.destroy(instance);
    active_driver = nullptr;
  }
  std::int32_t select() {
    request.descriptor = &selector; request.inputs = selector_values.data();
    request.outputs = selector_outputs.data();
    return binding.plugin.launch(instance, &request);
  }
  std::int32_t consume() {
    request.descriptor = &sparse; request.inputs = sparse_values.data();
    request.outputs = sparse_outputs.data();
    return binding.plugin.launch(instance, &request);
  }
  std::int32_t audit_id(std::size_t part) const {
    std::int32_t value{};
    std::memcpy(&value, state->storage.audit.data() + part * p::ids_bytes, sizeof(value));
    return value;
  }
};

void nonowning_injection_is_rejected() {
  Fixture f;
  // Pointer remains valid throughout this test; rejection must not need a UAF.
  std::shared_ptr<p::Injection> borrowed(std::shared_ptr<p::Injection>{}, f.state.get());
  require(borrowed && borrowed.use_count() == 0, "borrowed-owner fixture is invalid");
  bool rejected = false;
  try { (void)p::inject(delegate, f.memory, borrowed); }
  catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "inject accepted an Injection without an owning control block");
}

void malformed_request_is_sticky() {
  for (unsigned malformed = 0; malformed < 3; ++malformed) {
    Fixture f;
    ResidentLaunchV1 bad = f.request;
    ResidentNodeDescriptorV1 node = f.selector;
    if (malformed == 2) { node.operation_id = nullptr; bad.descriptor = &node; }
    const auto* request = malformed == 0 ? nullptr : &bad;
    require(f.binding.plugin.launch(f.instance, request) == invalid, "malformed request admitted");
    require(f.state->evidence.failed, "malformed callback did not latch failure");
    require(f.select() == invalid && f.driver.selector_calls == 0,
            "a valid callback resumed after malformed request");
  }
}

void stale_position_after_fault_producer_is_rejected() {
  Fixture f;
  require(f.select() == 0, "p64 producer failed");
  const auto operations = f.driver.io_attempts;
  f.request.position = 63;
  require(f.select() == invalid, "stale p63 producer admitted after p64 producer");
  require(f.driver.selector_calls == 1 && f.driver.io_attempts == operations,
          "stale callback reached delegate or changed audit");
  f.request.position = 64;
  require(f.consume() == invalid && f.driver.sparse_calls == 0,
          "stale producer failure did not prevent consumer");
}

void query_aliasing_audit_is_rejected_before_copy() {
  Fixture f;
  require(f.select() == 0, "producer failed");
  const auto operations = f.driver.io_attempts;
  // A complete, aligned query view inside real allocated audit storage. Copying
  // cache into this audit slice would overwrite the query before its consumer.
  f.sparse_values[0] = f.memory->audit.data() + 2 * p::ids_bytes;
  require(f.consume() == invalid, "audit-aliasing query reached sparse consumer");
  require(f.driver.sparse_calls == 0 && f.driver.io_attempts == operations &&
              f.state->evidence.failed,
          "alias rejection happened after mutating I/O or was not sticky");
}

void deferred_control_copies_actual_device_bytes_in_order() {
  Fixture f;
  require(f.select() == 0 && f.consume() == 0, "deferred control failed to submit");
  require(f.driver.selector_calls == 1 && f.driver.sparse_calls == 1 &&
              f.driver.consumed_id == -1 && f.memory->selected[0] == -1,
          "external Driver did not defer execution");
  require(std::all_of(f.memory->audit.begin(), f.memory->audit.end(),
                      [](std::byte value) { return value == std::byte{}; }),
          "audit was manufactured before device copies completed");
  require(drain(f.request.stream), "deferred stream did not drain");
  require(f.driver.consumed_id == 0 && f.driver.consumed_first == std::byte{0x11} &&
              f.driver.consumed_second == std::byte{0x22} && f.driver.count == 0 &&
              f.state->evidence.audit_parts == 15,
          "consumer did not run after producer/copy operations");
  const auto* audit = f.memory->audit.data();
  require(std::memcmp(audit, f.memory->selected.data(), p::ids_bytes) == 0 &&
              std::memcmp(audit + p::ids_bytes, f.memory->selected.data(), p::ids_bytes) == 0 &&
              std::memcmp(audit + 2 * p::ids_bytes, f.memory->cache.data(), p::cache_bytes) == 0 &&
              std::memcmp(audit + 2 * p::ids_bytes + p::cache_bytes,
                          f.memory->cache.data(), p::cache_bytes) == 0,
          "completed audit did not originate in actual copied device buffers");
}

void deferred_future_id_preserves_producer_and_mutates_consumer() {
  Fixture f(p::Case::future_selected_id);
  require(f.select() == 0 && f.consume() == 0 && drain(f.request.stream),
          "deferred future pipeline failed");
  require(f.audit_id(0) == 0 && f.audit_id(1) == 65 && f.driver.consumed_id == 65 &&
              f.memory->selected[0] == 65 && f.state->evidence.injections == 1,
          "same-stream mutation did not occur between original and consumed snapshots");
}

void deferred_swapped_pages_are_consumed_after_copy() {
  Fixture f(p::Case::swapped_mla_pages);
  require(f.select() == 0 && f.consume() == 0, "deferred swap failed to submit");
  require(f.driver.consumed_cache == f.memory->scratch.data() &&
              f.memory->scratch[0] == std::byte{},
          "swap did not preserve a deferred, preallocated consumer buffer");
  require(drain(f.request.stream), "swap stream did not drain");
  require(f.driver.consumed_first == std::byte{0x22} &&
              f.driver.consumed_second == std::byte{0x11} &&
              f.memory->cache[0] == std::byte{0x11} &&
              f.memory->cache[page_bytes] == std::byte{0x22},
          "consumer ran before both physical-page copies or source was modified");
  require(std::memcmp(f.memory->audit.data() + 2 * p::ids_bytes + p::cache_bytes,
                      f.memory->scratch.data(), p::cache_bytes) == 0,
          "submitted-cache audit was copied before the page swap completed");
}

void id128_guard_requires_completed_device_readback() {
  Fixture f(p::Case::out_of_range_selected_id);
  require(f.select() == 0 && f.driver.drain_calls == 0,
          "producer unexpectedly drained or failed");
  require(f.consume() == invalid && f.driver.drain_calls == 1 && f.driver.count == 0 &&
              f.audit_id(0) == 0 && f.audit_id(1) == 128 &&
              f.state->evidence.preconsumer_rejected && f.state->evidence.failed &&
              f.state->evidence.audit_parts == 7 && f.driver.sparse_calls == 0,
          "ID128 was not rejected based on completed actual device content");
  require(std::all_of(f.memory->audit.begin() + 2 * p::ids_bytes + p::cache_bytes,
                      f.memory->audit.end(), [](std::byte value) { return value == std::byte{}; }),
          "guard reported a submitted cache despite no consumer submission");
}

void failed_drain_cannot_be_expected_id128_rejection() {
  Fixture f(p::Case::out_of_range_selected_id);
  f.driver.fail_drain = true;
  require(f.select() == 0, "producer failed before drain injection");
  require(f.consume() == launch_failure && f.driver.drain_calls == 1 &&
              f.driver.count != 0 && !f.state->evidence.preconsumer_rejected &&
              f.state->evidence.failed && f.driver.sparse_calls == 0,
          "failed readback drain impersonated an expected device-ID rejection");
  const auto attempts = f.driver.io_attempts;
  require(f.consume() == invalid && f.driver.io_attempts == attempts &&
              f.driver.drain_calls == 1,
          "failed drain did not latch before retry");
}

void unchanged_device_id_cannot_be_expected_id128_rejection() {
  Fixture f(p::Case::out_of_range_selected_id);
  f.driver.drop_set = true;
  require(f.select() == 0, "producer failed before dropped device write");
  require(f.consume() == launch_failure && f.driver.drain_calls == 1 &&
              f.audit_id(1) == 0 && !f.state->evidence.preconsumer_rejected &&
              f.driver.sparse_calls == 0,
          "guard trusted requested ID128 instead of actual copied device bytes");
}

void every_partial_io_failure_is_sticky_and_skips_consumer() {
  const std::pair<p::Case, std::size_t> paths[]{
      {p::Case::control, 4}, {p::Case::selector_short_length, 4},
      {p::Case::sparse_short_length, 4}, {p::Case::future_selected_id, 5},
      {p::Case::out_of_range_selected_id, 4}, {p::Case::swapped_mla_pages, 6}};
  for (const auto& [fault, operations] : paths) {
    for (std::size_t fail_at = 1; fail_at <= operations; ++fail_at) {
      Fixture f(fault);
      f.driver.fail_at = fail_at;
      auto status = f.select();
      if (status == 0) status = f.consume();
      require(status == launch_failure && f.driver.io_attempts == fail_at &&
                  f.state->evidence.failed && !f.state->evidence.preconsumer_rejected &&
                  f.driver.sparse_calls == 0,
              "partial I/O failure continued to consumer or was misclassified");
      const auto producer_calls = f.driver.selector_calls;
      require(f.select() == invalid && f.consume() == invalid &&
                  f.driver.selector_calls == producer_calls && f.driver.sparse_calls == 0 &&
                  f.driver.io_attempts == fail_at,
              "partial I/O failure allowed a later callback to resume work");
      // Teardown drains any successfully queued prefix while its owner is live.
    }
  }
}

void same_stream_and_session_are_required() {
  for (unsigned mismatch = 0; mismatch < 2; ++mismatch) {
    Fixture f;
    require(f.select() == 0, "producer failed");
    const auto attempts = f.driver.io_attempts;
    if (mismatch == 0) f.request.stream = reinterpret_cast<void*>(0x3000);
    else ++f.request.session_id;
    require(f.consume() == invalid && f.state->evidence.failed &&
                f.driver.sparse_calls == 0 && f.driver.io_attempts == attempts,
            "cross-stream/session callback consumed a different producer's data");
    f.request.stream = reinterpret_cast<void*>(0x2000); f.request.session_id = 17;
    require(f.consume() == invalid && f.driver.io_attempts == attempts,
            "restoring callback metadata incorrectly cleared failure");
  }
}

void repeated_and_missing_callbacks_fail_closed() {
  for (unsigned mismatch = 0; mismatch < 3; ++mismatch) {
    Fixture f;
    if (mismatch != 0) require(f.select() == 0, "producer failed");
    if (mismatch == 2) require(f.consume() == 0, "first consumer failed");
    const auto attempts = f.driver.io_attempts;
    const auto producers = f.driver.selector_calls, consumers = f.driver.sparse_calls;
    const auto status = mismatch == 1 ? f.select() : f.consume();
    require(status == invalid && f.state->evidence.failed &&
                f.driver.io_attempts == attempts && f.driver.selector_calls == producers &&
                f.driver.sparse_calls == consumers,
            "missing/repeated producer or consumer submitted additional work");
  }
}

void stale_callback_after_completed_fault_is_rejected() {
  for (bool select : {false, true}) {
    Fixture f;
    require(f.select() == 0 && f.consume() == 0 && drain(f.request.stream),
            "original producer/consumer pair failed");
    f.request.position = 63;
    require((select ? f.select() : f.consume()) == invalid &&
                f.driver.selector_calls == 1 && f.driver.sparse_calls == 1 &&
                f.state->evidence.failed,
            "stale nonfault callback escaped completed fault lifecycle");
  }
}

void consumer_requires_actual_producer_pointer() {
  Fixture f;
  require(f.select() == 0, "producer failed");
  // The alternate ID view is fully allocated/aligned, but not the producer's.
  f.sparse_values[2] = f.memory->output.data();
  const auto attempts = f.driver.io_attempts;
  require(f.consume() == invalid && f.driver.sparse_calls == 0 &&
              f.driver.io_attempts == attempts,
          "consumer accepted an unrelated, merely size-compatible selected-ID buffer");
}

void delegate_failures_latch_without_extra_callbacks() {
  for (bool producer : {false, true}) {
    Fixture f;
    f.driver.fail_selector = producer;
    f.driver.fail_sparse = !producer;
    auto status = f.select();
    if (!producer) { require(status == 0, "producer failed"); status = f.consume(); }
    require(status == launch_failure && f.state->evidence.failed,
            "external Plugin failure was not preserved");
    const auto attempts = f.driver.io_attempts;
    const auto producers = f.driver.selector_calls, consumers = f.driver.sparse_calls;
    require(f.select() == invalid && f.consume() == invalid &&
                f.driver.io_attempts == attempts && f.driver.selector_calls == producers &&
                f.driver.sparse_calls == consumers,
            "external Plugin failure allowed work to resume");
  }
}

void output_aliasing_private_storage_is_rejected() {
  for (bool audit : {false, true}) {
    Fixture f;
    require(f.select() == 0, "producer failed");
    f.sparse_outputs[0] = audit ? f.memory->audit.data() + 2 * p::ids_bytes
                               : f.memory->scratch.data();
    const auto attempts = f.driver.io_attempts;
    require(f.consume() == invalid && f.driver.io_attempts == attempts &&
                f.driver.sparse_calls == 0 && f.state->evidence.failed,
            "consumer output overlaps live audit/swap storage");
  }
}

void workspace_aliasing_private_storage_is_rejected() {
  for (bool audit : {false, true}) {
    Fixture f(p::Case::control, audit, !audit);
    // Both workspace views are real allocations, not fabricated oversized spans.
    // Selector may borrow the currently-unused output allocation (4608 bytes).
    f.request.workspace = f.memory->output.data();
    require(f.select() == 0, "disjoint selector workspace rejected");
    f.request.workspace = f.memory->workspace.data();
    const auto attempts = f.driver.io_attempts;
    require(f.consume() == invalid && f.driver.io_attempts == attempts &&
                f.driver.sparse_calls == 0 && f.state->evidence.failed,
            "consumer workspace overlaps live audit/swap storage");
  }
}

void activation_owns_inputs_until_drained_delegate_destruction() {
  Fixture f(p::Case::swapped_mla_pages);
  require(f.select() == 0 && f.consume() == 0, "deferred pipeline failed");
  std::weak_ptr<Memory> memory = f.memory;
  std::weak_ptr<p::Injection> injection = f.state;
  f.memory.reset(); f.state.reset(); f.binding.activation_input.reset();
  require(!memory.expired() && !injection.expired() && f.driver.count != 0,
          "live instance failed to retain pending I/O owners");
  require(drain(f.request.stream) && f.driver.consumed_first == std::byte{0x22},
          "pending I/O storage did not survive release of caller owners");
  f.binding.plugin.destroy(std::exchange(f.instance, nullptr));
  require(memory.expired() && injection.expired() && f.driver.destroyed_delegates == 1 &&
              f.driver.destroy_saw_live_input,
          "activation leaked owners or released input before delegate destruction");
}

void unowned_input_and_storage_are_rejected() {
  Fixture f;
  std::shared_ptr<const void> borrowed(std::shared_ptr<const void>{}, f.memory.get());
  require(borrowed && borrowed.use_count() == 0, "unowned input fixture invalid");
  bool rejected = false;
  try { (void)p::inject(delegate, borrowed, f.state); }
  catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "unowned external activation input admitted");
  rejected = false;
  try {
    (void)std::make_shared<p::Injection>(p::Case::control,
        p::Storage{f.memory->scratch.data(), f.memory->audit, borrowed},
        p::DeviceOps{set_i32, copy, copy, drain});
  } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "unowned preallocated audit/swap storage admitted");
}

void selector_rejects_private_storage_aliases_before_production() {
  for (bool output : {false, true}) {
    Fixture f;
    if (output) f.selector_outputs[0] = f.memory->scratch.data();
    else f.selector_values[0] = f.memory->audit.data();
    require(f.select() == invalid && f.driver.selector_calls == 0 &&
                f.driver.io_attempts == 0 && f.state->evidence.failed,
            "selector reached producer with borrowed input/output in private storage");
  }
}

void wrapping_raw_device_range_is_rejected_without_access() {
  Fixture f;
  require(f.select() == 0, "producer failed");
  // Raw device pointer negative, never a fabricated std::span or dereferenced
  // host allocation. The integer address is aligned, but its extent wraps.
  const auto near_end = std::numeric_limits<std::uintptr_t>::max() & ~std::uintptr_t{15};
  f.sparse_values[0] = reinterpret_cast<const void*>(near_end);
  const auto attempts = f.driver.io_attempts;
  require(f.consume() == invalid && f.driver.sparse_calls == 0 &&
              f.driver.io_attempts == attempts && f.state->evidence.failed,
          "overflowing device range was admitted or touched");
}

void short_audit_and_overlapping_storage_are_rejected() {
  for (bool overlap : {false, true}) {
    Fixture f;
    bool rejected = false;
    try {
      (void)std::make_shared<p::Injection>(p::Case::control,
          p::Storage{overlap ? f.memory->audit.data() : f.memory->scratch.data(),
                     std::span<std::byte>{f.memory->audit}.first(p::audit_bytes - (overlap ? 0 : 1)),
                     f.memory}, p::DeviceOps{set_i32, copy, copy, drain});
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "incomplete or overlapping owned private storage admitted");
  }
}

void failed_io_keeps_queued_prefix_owned_until_drained() {
  Fixture f(p::Case::future_selected_id);
  f.driver.fail_at = 2; // Producer and its audit copy queued; ID mutation failed.
  require(f.select() == launch_failure && f.state->evidence.failed && f.driver.count == 2,
          "partial failure did not preserve the queued prefix");
  std::weak_ptr<Memory> memory = f.memory;
  std::weak_ptr<p::Injection> injection = f.state;
  f.memory.reset(); f.state.reset(); f.binding.activation_input.reset();
  require(!memory.expired() && !injection.expired(),
          "failed activation released pending I/O storage too early");
  require(drain(f.request.stream) && f.driver.sparse_calls == 0 && f.driver.count == 0,
          "failed launch's submitted prefix could not drain safely");
  {
    const auto retained = memory.lock();
    require(retained && std::memcmp(retained->audit.data(), retained->selected.data(), p::ids_bytes) == 0,
            "pending readback did not complete into retained owned storage");
  }
  f.binding.plugin.destroy(std::exchange(f.instance, nullptr));
  require(memory.expired() && injection.expired() && f.driver.destroyed_delegates == 1 &&
              f.driver.destroy_saw_live_input,
          "failed activation did not release owners after drain/delegate destruction");
}
} // namespace

int main() {
  const std::pair<const char*, void (*)()> tests[]{
      {"nonowning_injection_is_rejected", nonowning_injection_is_rejected},
      {"malformed_request_is_sticky", malformed_request_is_sticky},
      {"stale_position_after_fault_producer_is_rejected", stale_position_after_fault_producer_is_rejected},
      {"query_aliasing_audit_is_rejected_before_copy", query_aliasing_audit_is_rejected_before_copy},
      {"deferred_control_copies_actual_device_bytes_in_order", deferred_control_copies_actual_device_bytes_in_order},
      {"deferred_future_id_preserves_producer_and_mutates_consumer", deferred_future_id_preserves_producer_and_mutates_consumer},
      {"deferred_swapped_pages_are_consumed_after_copy", deferred_swapped_pages_are_consumed_after_copy},
      {"id128_guard_requires_completed_device_readback", id128_guard_requires_completed_device_readback},
      {"failed_drain_cannot_be_expected_id128_rejection", failed_drain_cannot_be_expected_id128_rejection},
      {"unchanged_device_id_cannot_be_expected_id128_rejection", unchanged_device_id_cannot_be_expected_id128_rejection},
      {"every_partial_io_failure_is_sticky_and_skips_consumer", every_partial_io_failure_is_sticky_and_skips_consumer},
      {"same_stream_and_session_are_required", same_stream_and_session_are_required},
      {"repeated_and_missing_callbacks_fail_closed", repeated_and_missing_callbacks_fail_closed},
      {"stale_callback_after_completed_fault_is_rejected", stale_callback_after_completed_fault_is_rejected},
      {"consumer_requires_actual_producer_pointer", consumer_requires_actual_producer_pointer},
      {"delegate_failures_latch_without_extra_callbacks", delegate_failures_latch_without_extra_callbacks},
      {"output_aliasing_private_storage_is_rejected", output_aliasing_private_storage_is_rejected},
      {"workspace_aliasing_private_storage_is_rejected", workspace_aliasing_private_storage_is_rejected},
      {"activation_owns_inputs_until_drained_delegate_destruction", activation_owns_inputs_until_drained_delegate_destruction},
      {"unowned_input_and_storage_are_rejected", unowned_input_and_storage_are_rejected},
      {"selector_rejects_private_storage_aliases_before_production", selector_rejects_private_storage_aliases_before_production},
      {"wrapping_raw_device_range_is_rejected_without_access", wrapping_raw_device_range_is_rejected_without_access},
      {"short_audit_and_overlapping_storage_are_rejected", short_audit_and_overlapping_storage_are_rejected},
      {"failed_io_keeps_queued_prefix_owned_until_drained", failed_io_keeps_queued_prefix_owned_until_drained}};
  unsigned failures = 0;
  for (const auto& [name, test] : tests) {
    try { test(); std::cout << "PASS " << name << '\n'; }
    catch (const std::exception& error) {
      ++failures; std::cerr << "FAIL " << name << ": " << error.what() << '\n';
    }
  }
  std::cout << std::size(tests) - failures << '/' << std::size(tests)
            << " producer negative adversarial tests passed\n";
  return failures ? 1 : 0;
}
