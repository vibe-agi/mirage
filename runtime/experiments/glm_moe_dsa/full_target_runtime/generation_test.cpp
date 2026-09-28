// Host contract fixture: real Generic ModelRuntime/ModelSession, external
// synthetic Plugin/platform/device I/O. This is not a Target numerical Oracle.
#include "generation.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace gen = mirage::experiments::full_target_runtime;
namespace model = mirage::model_runtime_candidate;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
class Platform final : public model::ExecutionPlatform {
 public:
  model::MemoryRegion allocate(model::MemoryKind kind, std::size_t bytes, std::size_t alignment) override {
    if (!bytes) return {};
    alignment = std::max(alignment, alignof(std::max_align_t));
    void* pointer{};
    if (::posix_memalign(&pointer, alignment, bytes) != 0) throw model::PlatformError("host allocation");
    ++allocations; ++allocation_calls;
    return {pointer, kind == model::MemoryKind::host_mapped ? pointer : nullptr, bytes, alignment,
            reinterpret_cast<std::uintptr_t>(pointer)};
  }
  void release(model::MemoryRegion region) noexcept override {
    if (region.handle) { std::free(region.device); --allocations; }
  }
  model::StreamHandle create_stream() override { ++streams; return ++handle; }
  void destroy_stream(model::StreamHandle value) noexcept override { if (value) --streams; }
  model::EventHandle create_event() override { ++events; return ++handle; }
  void destroy_event(model::EventHandle value) noexcept override { if (value) --events; }
  void zero(void* p, std::size_t bytes, model::StreamHandle) override { std::memset(p, 0, bytes); ++zeros; }
  void record(model::EventHandle, model::StreamHandle) override { ++records; }
  model::WaitResult wait(model::EventHandle, const std::atomic_bool& cancelled) override {
    return cancelled.load() ? model::WaitResult::cancelled : model::WaitResult::complete;
  }
  void quiesce(model::StreamHandle) noexcept override { ++drains; }
  std::size_t allocations{}, streams{}, events{}, allocation_calls{}, zeros{}, records{}, drains{};
  std::uintptr_t handle{};
};
struct Kernel {
  std::array<std::int64_t, 16> inputs{}, positions{}, state_before{};
  std::array<std::size_t, 16> tokens_per_call{};
  std::array<std::int64_t, 32> consumed{};
  std::size_t consumed_count{};
  std::array<std::int64_t, 32> predictions{2, 13, 14, 15, 16, 17, 18, 19};
  std::size_t calls{}, creates{}, destroys{}, fail_call{};
  bool batched_outputs{};
};
bool validate(const mirage::ResidentNodeDescriptorV1* n, const char**) noexcept {
  return n && n->inputs && n->outputs && n->mutable_state &&
      (n->input_count == 1 || n->input_count == 2) &&
      n->output_count == 3 && n->mutable_state_count == 1 && n->workspace_bytes == 0;
}
void* create(const void* opaque, const mirage::ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (!opaque || !nodes || count != 1 || !validate(nodes[0], reason)) return nullptr;
  auto* k = const_cast<Kernel*>(static_cast<const Kernel*>(opaque)); ++k->creates; return k;
}
void destroy(void* p) noexcept { if (p) ++static_cast<Kernel*>(p)->destroys; }
std::int32_t launch(void* opaque, const mirage::ResidentLaunchV1* r) noexcept {
  auto* k = static_cast<Kernel*>(opaque);
  if (!k || !r || !r->inputs || !r->outputs || !r->mutable_state || !r->tokens ||
      k->calls == k->inputs.size() || r->position + r->tokens > k->predictions.size() ||
      k->consumed_count + r->tokens > k->consumed.size()) return 1;
  auto& state = *static_cast<std::int64_t*>(r->mutable_state[0]);
  const auto token = *static_cast<const std::int64_t*>(r->inputs[0]);
  const auto position = r->descriptor->input_count == 2
      ? *static_cast<const std::int64_t*>(r->inputs[1]) : static_cast<std::int64_t>(r->position);
  const auto index = k->calls++;
  k->inputs[index] = token; k->positions[index] = position; k->state_before[index] = state;
  k->tokens_per_call[index] = r->tokens;
  for (std::size_t i = 0; i < r->tokens; ++i)
    k->consumed[k->consumed_count++] = static_cast<const std::int64_t*>(r->inputs[0])[i];
  if (position != static_cast<std::int64_t>(r->position) || state != position) return 1;
  if (k->fail_call && k->calls == k->fail_call)
    return static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure);
  state += static_cast<std::int64_t>(r->tokens);
  std::memset(r->outputs[0], 0, r->descriptor->outputs[0].bytes);
  std::memset(r->outputs[1], 0, r->descriptor->outputs[1].bytes);
  const auto output_row = k->batched_outputs ? r->tokens - 1 : 0;
  static_cast<std::int64_t*>(r->outputs[2])[output_row] =
      k->predictions[r->position + r->tokens - 1];
  return 0;
}
model::ActivatedModel tiny_model(std::uint64_t max_positions) {
  model::PlanSpec p;
  p.target_sm = "sm_host_fixture"; p.max_sessions = 1; p.max_positions = max_positions;
  auto scalar = [](const char* name, model::BufferStorage storage) {
    return model::BufferSpec{name, storage, mirage::ScalarType::int64, 1, {1}, {1}, 8, 8, 0, 1};
  };
  auto row = [](const char* name, std::int64_t width) {
    return model::BufferSpec{name, model::BufferStorage::output, mirage::ScalarType::bf16, 2,
                            {1, width}, {width, 1}, static_cast<std::size_t>(width) * 2, 8, 0, 1};
  };
  p.buffers = {scalar("input.token_ids", model::BufferStorage::input),
               scalar("input.positions", model::BufferStorage::input),
               row("output.hidden", 4), row("output.logits", 32),
               scalar("output.greedy", model::BufferStorage::output),
               scalar("state.history", model::BufferStorage::session_state)};
  p.nodes = {{"fixture.node", model::NodeKind::resident, "fixture.operation", "fixture.kernel", {},
              {0, 1}, {2, 3, 4}, {5}, {}, 0, 8}};
  p.output_buffers = {2, 3, 4};
  return {std::move(p), {}};
}
struct Copies {
  std::size_t writes{}, reads{}, syncs{}, fail_write{}, fail_read{};
  std::size_t span_writes{};
  std::size_t cancel_after_read{};
  std::vector<std::int64_t> emitted;
  std::size_t fail_emit{};
  bool cancel{}, fail_sync{};
  bool delay_writes{}, delay_read{};
  static bool write(void* opaque, void* p, std::int64_t value) noexcept {
    auto& c = *static_cast<Copies*>(opaque); ++c.writes;
    if (c.delay_writes) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (c.fail_write && c.writes == c.fail_write) return false;
    std::memcpy(p, &value, 8); return true;
  }
  static bool read(void* opaque, const void* p, std::int64_t* value) noexcept {
    auto& c = *static_cast<Copies*>(opaque); ++c.reads;
    if (c.delay_read) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (c.fail_read && c.reads == c.fail_read) return false;
    std::memcpy(value, p, 8);
    if (c.cancel_after_read && c.reads == c.cancel_after_read) c.cancel = true;
    return true;
  }
  static bool write_tokens(void* opaque, void* p, const std::int64_t* source, std::size_t count) noexcept {
    auto& c = *static_cast<Copies*>(opaque); ++c.writes; ++c.span_writes;
    if (c.fail_write && c.writes == c.fail_write) return false;
    std::memcpy(p, source, count * sizeof(std::int64_t)); return true;
  }
  static bool sync(void* opaque) noexcept {
    auto& c = *static_cast<Copies*>(opaque); ++c.syncs; return !c.fail_sync;
  }
  static bool cancelled(void* opaque) noexcept { return static_cast<Copies*>(opaque)->cancel; }
  static bool emit(void* opaque, std::int64_t value) noexcept {
    auto& c = *static_cast<Copies*>(opaque);
    c.emitted.push_back(value);
    return !c.fail_emit || c.emitted.size() != c.fail_emit;
  }
  gen::DeviceIo io() { return {this, &write, &read, &sync, &cancelled}; }
};
struct Fixture {
  std::shared_ptr<Platform> platform = std::make_shared<Platform>();
  std::shared_ptr<Kernel> kernel = std::make_shared<Kernel>();
  mirage::KernelRegistry registry;
  std::unique_ptr<model::ModelRuntime> runtime;
  Copies copies;
  explicit Fixture(std::uint64_t max_positions = 8, unsigned port_variant = 0,
                   std::size_t token_capacity = 1,
                   bool batched_outputs = false) {
    const char* ids[]{"fixture.kernel"};
    registry.register_resident_plugin({mirage::kernel_plugin_abi_v1, "fixture.plugin", ids, 1,
                                      &validate, &create, &destroy, &launch}, kernel);
    auto actual_model = tiny_model(max_positions);
    auto& buffers = actual_model.plan.buffers;
    if (port_variant == 1) { buffers[0].dtype = mirage::ScalarType::int32; buffers[0].bytes = 4; }
    if (port_variant == 2) { buffers[3].dtype = mirage::ScalarType::fp32; buffers[3].bytes = 128; }
    if (port_variant == 3) {
      buffers[4].rank = 2; buffers[4].shape = {1, 1}; buffers[4].element_strides = {1, 1};
    }
    if (port_variant == 4) { buffers[3].element_strides = {64, 2}; buffers[3].bytes = 126; }
    if (port_variant == 5) {
      buffers.erase(buffers.begin() + 1);
      actual_model.plan.nodes[0].inputs = {0};
      actual_model.plan.nodes[0].outputs = {1, 2, 3};
      actual_model.plan.nodes[0].mutable_state = {4};
      actual_model.plan.output_buffers = {1, 2, 3};
      buffers[0].shape[0] = static_cast<std::int64_t>(token_capacity);
      buffers[0].bytes = token_capacity * sizeof(std::int64_t);
    }
    if (batched_outputs) {
      require(port_variant == 5 && token_capacity > 1,
              "batched output fixture requires implicit position and capacity");
      for (auto index : {1U, 2U}) {
        buffers[index].shape[0] = static_cast<std::int64_t>(token_capacity);
        buffers[index].bytes *= token_capacity;
      }
      buffers[3].shape[0] = static_cast<std::int64_t>(token_capacity);
      buffers[3].bytes = token_capacity * sizeof(std::int64_t);
      kernel->batched_outputs = true;
    }
    runtime = model::ModelRuntime::activate(std::move(actual_model), registry, platform, {});
  }
  void retired() {
    runtime.reset();
    require(platform->allocations == 0 && platform->streams == 0 && platform->events == 0 &&
            kernel->creates == kernel->destroys, "actual Runtime resources did not retire");
  }
};
void prompt_then_feedback() {
  Fixture f;
  {
    auto session = f.runtime->open_session();
    const std::array<std::int64_t, 2> prompt{10, 11};
    const std::array<std::int64_t, 1> eos{2};
    gen::Progress out;
    const auto allocations = f.platform->allocation_calls;
    gen::generate(session, {prompt, eos, 3}, f.copies.io(), out);
    require(out.complete && out.stop_reason == gen::StopReason::max_new_tokens &&
            out.generated_ids == std::vector<std::int64_t>{13, 14, 15}, "generation feedback differs");
    require(f.kernel->calls == 4 && f.kernel->inputs[0] == 10 && f.kernel->inputs[1] == 11 &&
            f.kernel->inputs[2] == 13 && f.kernel->inputs[3] == 14, "Prompt was replaced by greedy output");
    require(out.prefill_steps == 2 && out.decode_steps == 2 && out.steps.size() == 4 &&
            session.snapshot().position == 4, "Prompt/output/position count differs");
    for (std::size_t i = 0; i != 4; ++i)
      require(f.kernel->positions[i] == static_cast<std::int64_t>(i) &&
              f.kernel->state_before[i] == static_cast<std::int64_t>(i), "KV state did not persist");
    require(f.platform->allocation_calls == allocations, "generation allocated platform memory");
  }
  f.retired();
}

void generated_token_sink_streams_and_fails_closed() {
  {
    Fixture f;
    {
      auto session = f.runtime->open_session();
      const std::array<std::int64_t, 1> prompt{10};
      gen::Progress out;
      auto io = f.copies.io();
      io.emit_token = &Copies::emit;
      gen::generate(session, {prompt, {}, 3}, io, out);
      require(f.copies.emitted == out.generated_ids &&
                  f.copies.emitted == std::vector<std::int64_t>({2, 13, 14}),
              "generated token sink order differs");
    }
    f.retired();
  }
  {
    Fixture f;
    {
      auto session = f.runtime->open_session();
      const std::array<std::int64_t, 1> prompt{10};
      const std::array<std::int64_t, 1> eos{2};
      gen::Progress out;
      auto io = f.copies.io();
      io.emit_token = &Copies::emit;
      gen::generate(session, {prompt, eos, 3}, io, out);
      require(out.stop_reason == gen::StopReason::eos &&
                  out.generated_ids == std::vector<std::int64_t>({2}) &&
                  f.copies.emitted.empty(),
              "terminal EOS leaked through the public token sink");
    }
    f.retired();
  }
  {
    Fixture f;
    f.copies.fail_emit = 2;
    const std::array<std::int64_t, 1> prompt{10};
    gen::Progress out;
    auto io = f.copies.io();
    io.emit_token = &Copies::emit;
    bool rejected{};
    try {
      auto session = f.runtime->open_session();
      gen::generate(session, {prompt, {}, 3}, io, out);
    } catch (const std::runtime_error&) { rejected = true; }
    require(rejected && !out.complete &&
                out.generated_ids == std::vector<std::int64_t>({2, 13}) &&
                f.copies.emitted == out.generated_ids,
            "failed generated token sink did not preserve exact partial progress");
    f.retired();
  }
}
void completed_step_wall_time_includes_upload_and_readback() {
  // Separate delays catch either endpoint being excluded. There is no upper
  // timing bound: scheduler load may extend a completed I/O callback.
  for (const bool read_delay : {false, true}) {
    Fixture f;
    {
      auto session = f.runtime->open_session();
      f.copies.delay_writes = !read_delay;
      f.copies.delay_read = read_delay;
      const std::array<std::int64_t, 1> prompt{10};
      gen::Progress out;
      gen::generate(session, {prompt, {}, 1}, f.copies.io(), out);
      require(out.complete && out.steps.size() == 1 && out.steps[0].greedy_available &&
              out.steps[0].elapsed_ns >= (read_delay ? 5'000'000U : 10'000'000U),
              "completed step wall time excluded token/position upload or greedy readback");
    }
    f.retired();
  }
}
void position_can_be_owned_only_by_the_real_session() {
  Fixture f(8, 5);
  {
    auto session = f.runtime->open_session();
    const std::array<std::int64_t, 2> prompt{10, 11};
    for (unsigned replay = 0; replay < 2; ++replay) {
      if (replay) session.reset();
      gen::Progress out;
      gen::generate(session, {prompt, {}, 3}, f.copies.io(), out);
      require(out.complete && out.generated_ids == std::vector<std::int64_t>{13, 14, 15} &&
              out.next_position == 4, "implicit-position generation/feedback differs");
      for (std::size_t i = 0; i < 4; ++i)
        require(f.kernel->positions[4 * replay + i] == static_cast<std::int64_t>(i),
                "implicit position/reset did not use ModelSession position");
    }
    require(f.copies.writes == 8 && f.copies.reads == 8 && f.copies.syncs == 8,
            "implicit-position path uploaded a dummy position tensor");
  }
  f.retired();
}
void prompt_is_consumed_in_real_chunks_then_single_token_decode() {
  Fixture f(8, 5, 4);
  {
    auto session = f.runtime->open_session();
    const std::array<std::int64_t, 5> prompt{10, 11, 12, 13, 14};
    gen::Progress out;
    auto io = f.copies.io();
    io.write_tokens = &Copies::write_tokens;
    gen::generate(session, {prompt, {}, 3, 4}, io, out);
    require(out.complete && out.generated_ids == std::vector<std::int64_t>{16, 17, 18},
            "chunked generation did not use the final prompt prediction");
    require(f.kernel->calls == 4 && f.kernel->tokens_per_call[0] == 4 &&
            f.kernel->tokens_per_call[1] == 1 && f.kernel->tokens_per_call[2] == 1 &&
            f.kernel->tokens_per_call[3] == 1, "prefill was implemented as repeated run(1)");
    const std::array<std::int64_t, 7> expected{10, 11, 12, 13, 14, 16, 17};
    require(f.kernel->consumed_count == expected.size() &&
            std::equal(expected.begin(), expected.end(), f.kernel->consumed.begin()),
            "prompt token was skipped, duplicated or replaced by an intermediate prediction");
    require(out.prefill_steps == 2 && out.prefill_tokens == 5 && out.decode_steps == 2 &&
            out.steps[0].tokens == 4 && out.next_position == 7 &&
            f.copies.span_writes == 1 && f.copies.reads == 4,
            "batch position, per-forward timing or host readback accounting differs");
  }
  f.retired();
}
void fixed_capacity_outputs_and_bounded_batch_prefill() {
  Fixture f(32, 5, 16, true);
  {
    auto session = f.runtime->open_session();
    const std::array<std::int64_t, 17> prompt{
        10, 11, 12, 13, 14, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 24, 25, 26};
    auto io = f.copies.io();
    io.write_tokens = &Copies::write_tokens;
    gen::Progress out;
    gen::generate(session, {prompt, {}, 2, 16, 1}, io, out);
    require(out.complete && out.generated_ids == std::vector<std::int64_t>{0, 0} &&
                out.prefill_steps == 2 && out.prefill_tokens == 17 &&
                out.decode_steps == 1 && out.steps.size() == 3 &&
                out.steps[0].tokens == 16 && out.steps[1].tokens == 1 &&
                out.steps[2].tokens == 1 && f.kernel->calls == 3 &&
                f.kernel->tokens_per_call[0] == 16 &&
                f.kernel->tokens_per_call[1] == 1 &&
                f.kernel->tokens_per_call[2] == 1 &&
                f.copies.span_writes == 1,
            "fixed-capacity outputs or one-batch Prefill policy differs");
  }
  f.retired();
}
void repeated_batches_tail_feedback_and_reset() {
  Fixture f(16, 5, 4, true);
  f.kernel->predictions[8] = 20;
  f.kernel->predictions[9] = 21;
  f.kernel->predictions[10] = 22;
  const std::array<std::int64_t, 9> prompt{1, 3, 5, 7, 9, 11, 13, 17, 23};
  // Intermediate batch predictions look like EOS but are not completions.
  const std::array<std::int64_t, 2> eos{15, 19};
  const std::array<std::int64_t, 11> consumed{1, 3, 5, 7, 9, 11, 13, 17, 23, 20, 21};
  const std::array<std::size_t, 5> widths{4, 4, 1, 1, 1};
  const std::array<std::int64_t, 5> positions{0, 4, 8, 9, 10};
  {
    auto session = f.runtime->open_session();
    const auto allocations = f.platform->allocation_calls;
    auto io = f.copies.io();
    io.write_tokens = &Copies::write_tokens;
    io.emit_token = &Copies::emit;
    for (std::size_t replay = 0; replay != 2; ++replay) {
      if (replay) session.reset();
      gen::Progress out;
      gen::generate(session, {prompt, eos, 3, 4}, io, out);
      require(out.complete && out.stop_reason == gen::StopReason::max_new_tokens &&
                  out.generated_ids == std::vector<std::int64_t>{20, 21, 22} &&
                  out.prefill_steps == 3 && out.prefill_tokens == 9 &&
                  out.decode_steps == 2 && out.next_position == 11,
              "repeated batches stopped early or fed an intermediate prediction");
      for (std::size_t i = 0; i < widths.size(); ++i)
        require(f.kernel->tokens_per_call[replay * 5 + i] == widths[i] &&
                    f.kernel->positions[replay * 5 + i] == positions[i] &&
                    f.kernel->state_before[replay * 5 + i] == positions[i],
                "batch/tail cursor or reset history differs");
      require(std::equal(consumed.begin(), consumed.end(),
                         f.kernel->consumed.begin() + replay * consumed.size()),
              "repeated batches skipped or duplicated a token");
    }
    require(f.kernel->calls == 10 && f.kernel->consumed_count == 22 &&
                f.copies.span_writes == 4 && f.copies.writes == 10 &&
                f.copies.reads == 10 && f.copies.syncs == 10 &&
                f.copies.emitted == std::vector<std::int64_t>{20, 21, 22, 20, 21, 22} &&
                f.platform->allocation_calls == allocations,
            "repeated-batch I/O, completion sink or allocation accounting differs");
  }
  f.retired();
}
void complete_batch_prompt_uses_its_last_prediction_without_extra_decode() {
  for (const bool eos_stop : {true, false}) {
    Fixture f(8, 5, 4);
    {
      auto session = f.runtime->open_session();
      const std::array<std::int64_t, 4> prompt{10, 11, 12, 13};
      const std::array<std::int64_t, 1> eos{15};
      auto io = f.copies.io(); io.write_tokens = &Copies::write_tokens;
      gen::Progress out;
      gen::generate(session, {prompt,
          eos_stop ? std::span<const std::int64_t>(eos) : std::span<const std::int64_t>{},
          eos_stop ? 3U : 1U, 4}, io, out);
      require(out.complete && out.generated_ids == std::vector<std::int64_t>{15} &&
              out.stop_reason == (eos_stop ? gen::StopReason::eos : gen::StopReason::max_new_tokens),
              "whole T4 Prompt must return its last row prediction, not the first row or an extra decode");
      require(out.steps.size() == 1 && out.prefill_steps == 1 && out.prefill_tokens == 4 &&
              out.decode_steps == 0 && out.next_position == 4 && session.snapshot().position == 4 &&
              out.steps[0].phase == gen::Phase::prefill && out.steps[0].position == 0 &&
              out.steps[0].tokens == 4 && out.steps[0].greedy_available && out.steps[0].greedy == 15,
              "whole-batch first-output/EOS accounting differs");
      require(f.kernel->calls == 1 && f.kernel->tokens_per_call[0] == 4 &&
              f.kernel->consumed_count == 4 &&
              std::equal(prompt.begin(), prompt.end(), f.kernel->consumed.begin()) &&
              f.copies.writes == 1 && f.copies.span_writes == 1 && f.copies.syncs == 1 && f.copies.reads == 1,
              "whole T4 Prompt must upload and read back exactly once without feedback execution");
    }
    f.retired();
  }
}
void final_prompt_eos_and_one_token_budget() {
  for (const bool eos_stop : {true, false}) {
    Fixture f;
    {
      auto session = f.runtime->open_session();
      const std::array<std::int64_t, 2> prompt{10, 11};
      const std::array<std::int64_t, 1> eos{13};
      gen::Progress out;
      gen::generate(session, {prompt, eos_stop ? std::span<const std::int64_t>(eos) : std::span<const std::int64_t>{},
                             eos_stop ? 3U : 1U}, f.copies.io(), out);
      require(out.complete && out.generated_ids == std::vector<std::int64_t>{13} &&
              out.prefill_steps == 2 && out.decode_steps == 0 && f.kernel->calls == 2 &&
              out.stop_reason == (eos_stop ? gen::StopReason::eos : gen::StopReason::max_new_tokens),
              "first generated token/EOS was counted as an extra forward");
    }
    f.retired();
  }
}
void admitted_position_limit_is_checked_before_any_forward() {
  Fixture f(3);
  {
    auto session = f.runtime->open_session();
    const std::array<std::int64_t, 2> prompt{10, 11};
    gen::Progress out;
    bool rejected = false;
    try { gen::generate(session, {prompt, {}, 3}, f.copies.io(), out); }
    catch (const std::exception&) { rejected = true; }
    require(rejected && !out.complete && out.steps.empty() && out.generated_ids.empty() &&
            f.kernel->calls == 0 && f.copies.writes == 0 && session.snapshot().position == 0,
            "admitted position overflow was not rejected before any forward");
  }
  f.retired();
}
void exact_limit_and_real_reset() {
  Fixture f(3);
  {
    auto session = f.runtime->open_session();
    const std::array<std::int64_t, 2> prompt{10, 11};
    const auto allocations = f.platform->allocation_calls;
    const auto zeros = f.platform->zeros;
    for (std::size_t replay = 0; replay != 2; ++replay) {
      if (replay) session.reset();
      require(session.snapshot().position == 0 && session.snapshot().max_positions == 3,
              "reset did not expose the admitted initial state");
      gen::Progress out;
      gen::generate(session, {prompt, {}, 2}, f.copies.io(), out);
      require(out.complete && out.steps.size() == 3 && out.next_position == 3 &&
              out.generated_ids == std::vector<std::int64_t>{13, 14}, "exact-capacity generation failed");
      for (std::size_t i = 0; i != 3; ++i)
        require(f.kernel->positions[replay * 3 + i] == static_cast<std::int64_t>(i) &&
                f.kernel->state_before[replay * 3 + i] == static_cast<std::int64_t>(i),
                "reset replay reused prior KV/position");
    }
    require(f.runtime->snapshot().successful_steps == 6 && f.runtime->snapshot().failed_steps == 0 &&
            f.platform->zeros == zeros + 1 && f.platform->allocation_calls == allocations,
            "real reset/count/allocation accounting differs");
  }
  f.retired();
}
void large_prompt_trace_uses_batches_and_keeps_a_hard_budget() {
  constexpr std::size_t million = 1U << 20;
  Fixture f(million, 5, 16, true);
  {
    auto session = f.runtime->open_session();
    const std::vector<std::int64_t> prompt(million, 1);
    auto io = f.copies.io();
    io.write_tokens = &Copies::write_tokens;
    f.copies.fail_write = 1;
    gen::Progress out;
    bool upload_reached{};
    try { gen::generate(session, {prompt, {}, 1, 16}, io, out); }
    catch (const std::runtime_error& error) {
      upload_reached = std::string_view(error.what()) == "device token/position upload failed";
    }
    require(upload_reached && f.copies.span_writes == 1 && f.kernel->calls == 0 &&
                out.steps.empty() && !out.complete &&
                out.steps.capacity() >= million / 16 &&
                out.steps.capacity() < million / 8 &&
                session.snapshot().position == 0,
            "1M host admission reserved per-token trace or rejected before injected upload failure");
  }
  f.retired();
  constexpr std::size_t trace_bytes = 64U * 1024U * 1024U;
  constexpr std::size_t combined_overflow =
      trace_bytes / (sizeof(gen::Step) + sizeof(std::int64_t)) + 1;
  static_assert(combined_overflow <= trace_bytes / sizeof(gen::Step));
  static_assert(combined_overflow <= trace_bytes / sizeof(std::int64_t));
  static_assert(combined_overflow * sizeof(gen::Step) >
                trace_bytes - combined_overflow * sizeof(std::int64_t));
  for (const auto budget : {std::size_t{3'000'000}, combined_overflow}) {
    Fixture oversized(budget, 5, 16, true);
    {
      auto session = oversized.runtime->open_session();
      const std::array<std::int64_t, 1> prompt{1};
      auto io = oversized.copies.io();
      io.write_tokens = &Copies::write_tokens;
      gen::Progress out;
      bool rejected{};
      try { gen::generate(session, {prompt, {}, budget, 16}, io, out); }
      catch (const std::invalid_argument& error) {
        rejected = std::string_view(error.what()).find("trace exceeds") != std::string_view::npos;
      }
      require(rejected && out.steps.capacity() == 0 && out.generated_ids.capacity() == 0 &&
                  oversized.copies.writes == 0 && oversized.kernel->calls == 0 &&
                  session.snapshot().position == 0,
              "oversized host trace was allocated or executed instead of rejected");
    }
    oversized.retired();
  }
}
void invalid_controls_do_not_execute() {
  const std::array<std::int64_t, 2> valid{10, 11};
  const std::array<std::int64_t, 1> negative{-1}, outside{32};
  const std::array<gen::Request, 6> requests{{
      {{}, {}, 1}, {valid, {}, 0}, {negative, {}, 1}, {valid, outside, 1},
      {outside, {}, 1}, {valid, {}, std::numeric_limits<std::size_t>::max()}}};
  for (const auto request : requests) {
    Fixture f;
    {
      auto session = f.runtime->open_session();
      gen::Progress out;
      bool rejected = false;
      try { gen::generate(session, request, f.copies.io(), out); }
      catch (const std::invalid_argument&) { rejected = true; }
      require(rejected && !out.complete && f.kernel->calls == 0 && f.copies.writes == 0 &&
              session.snapshot().position == 0, "invalid controls reached execution");
    }
    f.retired();
  }
}
void plugin_failure_preserves_partial_progress_and_retires() {
  Fixture f;
  {
    auto session = f.runtime->open_session();
    f.kernel->fail_call = 2;
    const std::array<std::int64_t, 2> prompt{10, 11};
    gen::Progress out;
    const auto drains = f.platform->drains;
    bool rejected = false;
    try { gen::generate(session, {prompt, {}, 3}, f.copies.io(), out); }
    catch (const model::ModelRuntimeError& error) {
      rejected = error.code() == model::ModelRuntimeErrorCode::launch_failure;
    }
    require(rejected && !out.complete && out.steps.size() == 1 && out.generated_ids.empty() &&
            out.prefill_steps == 1 && out.next_position == 1 && session.snapshot().poisoned &&
            f.runtime->snapshot().successful_steps == 1 && f.runtime->snapshot().failed_steps == 1 &&
            f.platform->drains > drains, "native failure was lost or incomplete step reported complete");
  }
  require(f.runtime->snapshot().active_sessions == 0, "failed Session remained live");
  f.retired();
}
void copy_failures_are_not_generation_success() {
  for (unsigned failure = 0; failure != 3; ++failure) {
    Fixture f;
    {
      auto session = f.runtime->open_session();
      if (failure == 0) f.copies.fail_write = 2;
      if (failure == 1) f.copies.fail_sync = true;
      if (failure == 2) f.copies.fail_read = 1;
      const std::array<std::int64_t, 2> prompt{10, 11};
      gen::Progress out;
      bool rejected = false;
      try { gen::generate(session, {prompt, {}, 1}, f.copies.io(), out); }
      catch (const std::runtime_error&) { rejected = true; }
      const auto completed = failure == 2 ? 1U : 0U;
      require(rejected && !out.complete && out.generated_ids.empty() && out.steps.size() == completed &&
              f.kernel->calls == completed && session.snapshot().position == completed,
              "device-copy failure lost actual completed-forward extent");
      if (failure == 2) require(!out.steps[0].greedy_available && out.steps[0].elapsed_ns == 0,
                               "failed read invented a greedy token or completed readback timing");
    }
    f.retired();
  }
}
void failed_span_upload_preserves_only_completed_batch_progress() {
  for (const auto failed_span : {1U, 2U}) {
    Fixture f(8, 5, 4);
    {
      auto session = f.runtime->open_session();
      const std::array<std::int64_t, 8> prompt{10, 11, 12, 13, 14, 15, 16, 17};
      auto io = f.copies.io(); io.write_tokens = &Copies::write_tokens;
      f.copies.fail_write = failed_span;
      gen::Progress out;
      bool rejected = false;
      try { gen::generate(session, {prompt, {}, 1, 4}, io, out); }
      catch (const std::runtime_error&) { rejected = true; }
      const auto completed_steps = failed_span == 1 ? 0U : 1U;
      const auto completed_tokens = failed_span == 1 ? 0U : 4U;
      const auto snapshot = session.snapshot();
      require(rejected && !out.complete && out.stop_reason == gen::StopReason::not_finished &&
              out.generated_ids.empty() && out.steps.size() == completed_steps &&
              out.prefill_steps == completed_steps && out.prefill_tokens == completed_tokens &&
              out.decode_steps == 0 && out.next_position == completed_tokens &&
              snapshot.position == completed_tokens && !snapshot.poisoned && !snapshot.cancelled,
              "failed T4 span upload must not invent a forward, token or success marker");
      require(f.copies.writes == failed_span && f.copies.span_writes == failed_span &&
              f.copies.syncs == completed_steps && f.copies.reads == completed_steps &&
              f.kernel->calls == completed_steps && f.kernel->consumed_count == completed_tokens &&
              f.runtime->snapshot().successful_steps == completed_steps && f.runtime->snapshot().failed_steps == 0,
              "span-copy failure reached model execution or lost a prior completed T4 forward");
      if (completed_steps)
        require(out.steps[0].tokens == 4 && out.steps[0].position == 0 &&
                out.steps[0].greedy_available && out.steps[0].greedy == 15 &&
                f.kernel->tokens_per_call[0] == 4 &&
                std::equal(prompt.begin(), prompt.begin() + 4, f.kernel->consumed.begin()),
                "failed second span lost the exact first-batch extent or consumed the tail");
    }
    f.retired();
  }
}
void cancelled_before_or_after_completed_step() {
  for (const bool after : {false, true}) {
    Fixture f;
    {
      auto session = f.runtime->open_session();
      f.copies.cancel = !after; f.copies.cancel_after_read = after ? 1 : 0;
      const std::array<std::int64_t, 2> prompt{10, 11};
      gen::Progress out;
      bool rejected = false;
      try { gen::generate(session, {prompt, {}, 3}, f.copies.io(), out); }
      catch (const model::ModelRuntimeError& error) {
        rejected = error.code() == model::ModelRuntimeErrorCode::cancelled;
      }
      require(rejected && !out.complete && session.snapshot().cancelled && out.generated_ids.empty() &&
              out.steps.size() == (after ? 1U : 0U), "cancellation was ignored or counted as output");
    }
    f.retired();
  }
}
void completed_batch_cancellation_resets_history_before_batch_and_decode_replay() {
  Fixture f(8, 5, 4);
  {
    auto session = f.runtime->open_session();
    const std::array<std::int64_t, 4> prompt{10, 11, 12, 13};
    auto io = f.copies.io(); io.write_tokens = &Copies::write_tokens;
    const auto allocations = f.platform->allocation_calls;
    const auto zeros = f.platform->zeros;
    f.copies.cancel_after_read = 1;
    gen::Progress out;
    bool cancelled = false;
    try { gen::generate(session, {prompt, {}, 3, 4}, io, out); }
    catch (const model::ModelRuntimeError& error) {
      cancelled = error.code() == model::ModelRuntimeErrorCode::cancelled;
    }
    const auto stopped = session.snapshot();
    require(cancelled && !out.complete && out.stop_reason == gen::StopReason::not_finished &&
            out.generated_ids.empty() && out.steps.size() == 1 && out.prefill_steps == 1 &&
            out.prefill_tokens == 4 && out.decode_steps == 0 && out.next_position == 4 &&
            out.steps[0].tokens == 4 && out.steps[0].greedy_available && out.steps[0].greedy == 15 &&
            stopped.position == 4 && stopped.cancelled && !stopped.poisoned,
            "cancel after completed T4 must preserve four consumed tokens without publishing a generated token");
    require(f.kernel->calls == 1 && f.kernel->tokens_per_call[0] == 4 &&
            f.kernel->consumed_count == 4 && f.copies.span_writes == 1 && f.copies.reads == 1,
            "completed-batch cancellation skipped or added a forward/readback");
    const auto drains = f.platform->drains;
    session.reset();
    f.copies.cancel = false;
    f.copies.cancel_after_read = 0;
    const auto reset = session.snapshot();
    require(reset.position == 0 && !reset.cancelled && !reset.poisoned &&
            f.platform->drains > drains && f.platform->zeros == zeros + 1,
            "reset after batch cancellation must drain, clear cancellation and zero Session history");
    gen::generate(session, {prompt, {}, 3, 4}, io, out);
    require(out.complete && out.stop_reason == gen::StopReason::max_new_tokens &&
            out.generated_ids == std::vector<std::int64_t>{15, 16, 17} &&
            out.prefill_steps == 1 && out.prefill_tokens == 4 && out.decode_steps == 2 &&
            out.steps.size() == 3 && out.steps[0].tokens == 4 && out.steps[1].tokens == 1 &&
            out.steps[2].tokens == 1 && out.next_position == 6 && session.snapshot().position == 6,
            "reset replay did not restart batch Prefill and single-token decode from the initial state");
    require(f.kernel->calls == 4 && f.kernel->positions[1] == 0 && f.kernel->state_before[1] == 0 &&
            f.kernel->positions[2] == 4 && f.kernel->state_before[2] == 4 &&
            f.kernel->positions[3] == 5 && f.kernel->state_before[3] == 5 &&
            f.runtime->snapshot().successful_steps == 4 && f.runtime->snapshot().failed_steps == 0 &&
            f.platform->allocation_calls == allocations,
            "cancel/reset replay retained old KV position or confused token counts with completed forwards");
    const std::array<std::int64_t, 10> consumed{10, 11, 12, 13, 10, 11, 12, 13, 15, 16};
    require(f.kernel->consumed_count == consumed.size() &&
            std::equal(consumed.begin(), consumed.end(), f.kernel->consumed.begin()),
            "reset replay changed Prompt tokens or fed back a cancelled prediction");
  }
  f.retired();
}
void invalid_greedy_and_nonfresh_session() {
  Fixture f;
  {
    auto session = f.runtime->open_session();
    f.kernel->predictions[0] = 32;
    const std::array<std::int64_t, 1> prompt{10};
    gen::Progress out;
    bool rejected = false;
    try { gen::generate(session, {prompt, {}, 1}, f.copies.io(), out); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && !out.complete && out.steps.size() == 1 && out.steps[0].greedy_available &&
            out.steps[0].greedy == 32 && out.generated_ids.empty(), "invalid actual greedy was accepted");
    rejected = false;
    try { gen::generate(session, {prompt, {}, 1}, f.copies.io(), out); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && f.kernel->calls == 1 && f.copies.writes == 2,
            "nonfresh Session silently resumed with incorrect generation position");
  }
  f.retired();
}
void real_public_ports_and_callback_completeness() {
  for (unsigned variant = 0; variant != 5; ++variant) {
    Fixture f(8, variant);
    {
      auto session = f.runtime->open_session();
      const std::array<std::int64_t, 2> prompt{10, 11};
      gen::Progress out;
      auto io = f.copies.io();
      if (variant == 0) io.synchronize_inputs = nullptr;
      bool rejected = false;
      try { gen::generate(session, {prompt, {}, 1}, io, out); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (variant == 2) {
        require(!rejected && out.complete && out.vocab_size == 32 &&
                    out.generated_ids == std::vector<std::int64_t>{13} &&
                    f.kernel->calls == 2,
                "contiguous FP32 logits were not accepted");
      } else {
        require(rejected && !out.complete && f.kernel->calls == 0 &&
                    f.copies.writes == 0,
                "incompatible actual public ports/copy seam reached forward");
      }
    }
    f.retired();
  }
}
}  // namespace
int main() {
  try {
    prompt_then_feedback();
    std::cout << "PASS multi-token Prompt then greedy feedback (host contract only)\n";
    generated_token_sink_streams_and_fails_closed();
    std::cout << "PASS generated-token sink ordering and failure boundary\n";
    position_can_be_owned_only_by_the_real_session();
    std::cout << "PASS one-input implicit Session position, feedback and reset\n";
    prompt_is_consumed_in_real_chunks_then_single_token_decode();
    std::cout << "PASS real batch prefill, tail, greedy feedback and one-token decode\n";
    fixed_capacity_outputs_and_bounded_batch_prefill();
    std::cout << "PASS fixed-capacity output rows and bounded batch Prefill\n";
    repeated_batches_tail_feedback_and_reset();
    std::cout << "PASS repeated batches, scalar tail, feedback, intermediate EOS and reset\n";
    complete_batch_prompt_uses_its_last_prediction_without_extra_decode();
    std::cout << "PASS whole T4 Prompt last-row prediction, EOS and one-token budget without extra decode\n";
    completed_step_wall_time_includes_upload_and_readback();
    std::cout << "PASS completed step wall time includes token/position upload and greedy readback\n";
    final_prompt_eos_and_one_token_budget();
    std::cout << "PASS last Prompt EOS and exact first-output count\n";
    admitted_position_limit_is_checked_before_any_forward();
    std::cout << "PASS actual admitted Plan bound before execution\n";
    exact_limit_and_real_reset();
    std::cout << "PASS exact capacity and real Session reset/state/counts\n";
    large_prompt_trace_uses_batches_and_keeps_a_hard_budget();
    std::cout << "PASS 1M host-only batch admission and oversized trace rejection before allocation\n";
    invalid_controls_do_not_execute();
    std::cout << "PASS invalid Prompt/EOS/budget controls before launch\n";
    plugin_failure_preserves_partial_progress_and_retires();
    std::cout << "PASS real Runtime Plugin failure/partial progress/retirement\n";
    copy_failures_are_not_generation_success();
    std::cout << "PASS device-copy failure extent and retirement\n";
    failed_span_upload_preserves_only_completed_batch_progress();
    std::cout << "PASS first/second T4 span-upload failures preserve only completed batch progress\n";
    cancelled_before_or_after_completed_step();
    std::cout << "PASS cancellation before/after actual completion\n";
    completed_batch_cancellation_resets_history_before_batch_and_decode_replay();
    std::cout << "PASS completed T4 cancellation and real reset before batch/decode replay\n";
    invalid_greedy_and_nonfresh_session();
    std::cout << "PASS invalid greedy and nonfresh Session fail closed\n";
    real_public_ports_and_callback_completeness();
    std::cout << "PASS actual dtype/shape/stride ports and copy callback admission\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
