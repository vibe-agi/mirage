#include "generation.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace mirage::experiments::full_target_runtime {
namespace {
namespace model = model_runtime_candidate;
void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}
void extent(const model::BufferView& view, std::size_t bytes, std::size_t alignment) {
  const auto pointer = reinterpret_cast<std::uintptr_t>(view.device);
  require(pointer != 0 && pointer % alignment == 0 && view.bytes == bytes &&
          bytes <= std::numeric_limits<std::uintptr_t>::max() - pointer, "token driver port extent/alignment differs");
}
void scalar(const model::BufferView& view) {
  require(view.dtype == ScalarType::int64 && view.rank == 1 && view.shape[0] == 1 &&
          view.element_strides[0] == 1, "token driver requires I64[1] scalar ports");
  extent(view, sizeof(std::int64_t), alignof(std::int64_t));
}
struct MatrixExtent final {
  std::uint64_t width{};
  std::size_t rows{};
};
MatrixExtent rows(const model::BufferView& view, ScalarType dtype,
                  std::size_t element_bytes, std::size_t capacity) {
  require(view.dtype == dtype && view.rank == 2 && view.shape[0] > 0 &&
          (view.shape[0] == 1 || view.shape[0] == static_cast<std::int64_t>(capacity)) &&
          view.shape[1] > 0 &&
          view.element_strides[0] == view.shape[1] && view.element_strides[1] == 1,
          "token driver output row differs");
  const auto width = static_cast<std::uint64_t>(view.shape[1]);
  const auto row_count = static_cast<std::size_t>(view.shape[0]);
  require(width <= std::numeric_limits<std::size_t>::max() / element_bytes / row_count,
          "token driver output span overflows");
  extent(view, row_count * static_cast<std::size_t>(width) * element_bytes,
         element_bytes);
  return {width, row_count};
}
void check_cancel(model::ModelSession& session, const DeviceIo& io) {
  if ((io.cancelled && io.cancelled(io.opaque)) || session.snapshot().cancelled) {
    session.cancel();
    throw model::ModelRuntimeError(model::ModelRuntimeErrorCode::cancelled, "token generation cancelled");
  }
}
}  // namespace

void generate(model::ModelSession& session, Request request, DeviceIo io, Progress& out) {
  out = {};
  require(!request.prompt_ids.empty() && request.max_new_tokens != 0, "Prompt and max_new_tokens must be nonzero");
  require(io.write_i64 && io.read_i64 && io.synchronize_inputs, "device-copy callbacks are incomplete");
  const auto initial = session.snapshot();
  out.max_positions = initial.max_positions;
  require(initial.position == 0 && !initial.poisoned, "generation requires a fresh or reset Session");
  require((session.input_count() == 1 || session.input_count() == 2) && session.output_count() == 3,
          "Model Package token-driver ports differ");
  const bool explicit_position = session.input_count() == 2;
  const auto token = session.input(0), greedy = session.output(2);
  const auto position = explicit_position ? session.input(1) : model::BufferView{};
  require(token.dtype == ScalarType::int64 && token.rank == 1 && token.shape[0] > 0 &&
          token.element_strides[0] == 1, "token driver requires a contiguous I64 token port");
  const auto capacity = static_cast<std::size_t>(token.shape[0]);
  require(capacity <= std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t),
          "token port extent overflows");
  extent(token, capacity * sizeof(std::int64_t), alignof(std::int64_t));
  require(greedy.dtype == ScalarType::int64 && greedy.rank == 1 &&
          (greedy.shape[0] == 1 ||
           greedy.shape[0] == static_cast<std::int64_t>(capacity)) &&
          greedy.element_strides[0] == 1,
          "token driver greedy rows differ");
  const auto output_rows = static_cast<std::size_t>(greedy.shape[0]);
  extent(greedy, output_rows * sizeof(std::int64_t), alignof(std::int64_t));
  if (explicit_position) scalar(position);
  require(request.prefill_chunk_tokens != 0 && request.prefill_chunk_tokens <= capacity,
          "prefill chunk exceeds input capacity");
  require(request.prefill_chunk_tokens == 1 || (!explicit_position && io.write_tokens),
          "batch prefill requires implicit Session position and a complete span-upload callback");
  const auto hidden = rows(session.output(0), ScalarType::bf16, 2, capacity);
  const auto logits = session.output(1);
  require(logits.dtype == ScalarType::bf16 || logits.dtype == ScalarType::fp32,
          "token driver requires BF16 or FP32 logits");
  const auto logits_extent = rows(
      logits, logits.dtype, logits.dtype == ScalarType::fp32 ? 4 : 2, capacity);
  require(hidden.rows == output_rows && logits_extent.rows == output_rows,
          "token driver output row counts differ");
  out.vocab_size = logits_extent.width;
  auto valid_id = [&](std::int64_t id) { return id >= 0 && static_cast<std::uint64_t>(id) < out.vocab_size; };
  require(std::all_of(request.prompt_ids.begin(), request.prompt_ids.end(), valid_id), "Prompt token is outside vocabulary");
  require(std::all_of(request.eos_ids.begin(), request.eos_ids.end(), valid_id), "EOS token is outside vocabulary");
  require(request.max_new_tokens - 1 <= std::numeric_limits<std::size_t>::max() - request.prompt_ids.size(),
          "generation step budget overflows");
  const auto forwards = request.prompt_ids.size() + request.max_new_tokens - 1;
  require(initial.max_positions != 0 && forwards <= initial.max_positions &&
          forwards <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
          "generation forward budget exceeds the admitted Session position limit");
  // Count actual run(T) calls: once batching stops, all remaining Prompt
  // tokens use run(1). Multiplication is bounded by prompt_ids.size().
  const auto batches = request.prefill_chunk_tokens > 1
      ? std::min(request.prompt_ids.size() / request.prefill_chunk_tokens,
                 request.max_batched_prefill_steps)
      : 0;
  const auto maximum_steps = batches +
      (request.prompt_ids.size() - batches * request.prefill_chunk_tokens) +
      request.max_new_tokens - 1;
  // Host bookkeeping bound only; the real ModelSession limit above remains
  // authoritative. No model-specific context limit belongs in this driver.
  constexpr std::size_t trace_bytes = 64U * 1024U * 1024U;
  require(maximum_steps <= trace_bytes / sizeof(Step) && request.max_new_tokens <= trace_bytes / sizeof(std::int64_t),
          "token driver trace exceeds its bounded host budget");
  require(maximum_steps * sizeof(Step) <= trace_bytes - request.max_new_tokens * sizeof(std::int64_t),
          "combined token driver trace exceeds its bounded host budget");
  out.steps.reserve(maximum_steps);
  out.generated_ids.reserve(request.max_new_tokens);

  auto step = [&](std::span<const std::int64_t> inputs, Phase phase) {
    check_cancel(session, io);
    const auto before = session.snapshot();
    require(!before.poisoned && before.position == out.next_position &&
            before.position < static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
            "Session position/state differs before token execution");
    const auto started = std::chrono::steady_clock::now();
    const bool uploaded = inputs.size() == 1
        ? io.write_i64(io.opaque, token.device, inputs[0])
        : io.write_tokens(io.opaque, token.device, inputs.data(), inputs.size());
    if (!uploaded ||
        (explicit_position && !io.write_i64(io.opaque, position.device, static_cast<std::int64_t>(before.position))) ||
        !io.synchronize_inputs(io.opaque)) throw std::runtime_error("device token/position upload failed");
    check_cancel(session, io);
    const bool state_only = phase == Phase::prefill &&
        before.position + inputs.size() < request.prompt_ids.size() &&
        session.supports_state_only();
    if (state_only) session.run_state_only(inputs.size());
    else session.run(inputs.size());
    const auto after = session.snapshot();
    require(!after.poisoned && after.position == before.position + inputs.size(), "Session did not complete the requested token span");
    out.steps.push_back({phase, before.position, inputs[0]});
    if (phase == Phase::prefill) { ++out.prefill_steps; out.prefill_tokens += inputs.size(); }
    else ++out.decode_steps;
    out.next_position = after.position;
    auto& actual = out.steps.back();
    actual.tokens = inputs.size();
    if (state_only) {
      actual.elapsed_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - started).count());
      check_cancel(session, io);
      return std::int64_t{};
    }
    const auto greedy_row = output_rows == 1 ? 0 : inputs.size() - 1;
    const auto* greedy_source = static_cast<const std::byte*>(greedy.device) +
                                greedy_row * sizeof(std::int64_t);
    if (!io.read_i64(io.opaque, greedy_source, &actual.greedy)) throw std::runtime_error("device greedy read failed");
    actual.elapsed_ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - started).count());
    actual.greedy_available = true;
    require(valid_id(actual.greedy), "native greedy token is outside vocabulary");
    check_cancel(session, io);
    return actual.greedy;
  };
  std::int64_t next{};
  for (std::size_t offset = 0; offset < request.prompt_ids.size();) {
    const auto remaining = request.prompt_ids.size() - offset;
    const auto count = request.prefill_chunk_tokens > 1 &&
                               out.prefill_steps < request.max_batched_prefill_steps &&
                               remaining >= request.prefill_chunk_tokens
                           ? request.prefill_chunk_tokens
                           : 1;
    next = step(request.prompt_ids.subspan(offset, count), Phase::prefill);
    offset += count;
  }
  for (;;) {
    out.generated_ids.push_back(next);
    const bool is_eos =
        std::find(request.eos_ids.begin(), request.eos_ids.end(), next) !=
        request.eos_ids.end();
    if (!is_eos && io.emit_token && !io.emit_token(io.opaque, next))
      throw std::runtime_error("generated token sink failed");
    if (is_eos) {
      out.stop_reason = StopReason::eos; break;
    }
    if (out.generated_ids.size() == request.max_new_tokens) {
      out.stop_reason = StopReason::max_new_tokens; break;
    }
    const std::int64_t feedback = next;
    next = step(std::span(&feedback, 1), Phase::decode);
  }
  out.complete = true;
}
}  // namespace mirage::experiments::full_target_runtime
