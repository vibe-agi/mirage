#pragma once

#include "model_runtime.hpp"
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace mirage::experiments::full_target_runtime {

struct Request {
  std::span<const std::int64_t> prompt_ids;
  std::span<const std::int64_t> eos_ids;
  std::size_t max_new_tokens;
  std::size_t prefill_chunk_tokens{1};
  // Some admitted kernels support a batch only at position zero. Later Prompt
  // tokens fall back to run(1); the model Backend chooses this bound.
  std::size_t max_batched_prefill_steps{static_cast<std::size_t>(-1)};
};
// External device-copy seam. Copies complete before returning; synchronize
// additionally makes uploaded inputs visible to the Session's stream.
// The caller owns opaque and all callbacks through generate(), including error
// cleanup. No callback allocates CUDA memory or executes model math on the CPU.
struct DeviceIo {
  void* opaque{};
  bool (*write_i64)(void*, void*, std::int64_t) noexcept{};
  bool (*read_i64)(void*, const void*, std::int64_t*) noexcept{};
  bool (*synchronize_inputs)(void*) noexcept{};
  bool (*cancelled)(void*) noexcept{};
  // Optional complete-before-return span upload for genuine multi-token
  // prefill. The source is borrowed only for the duration of this callback.
  bool (*write_tokens)(void*, void*, const std::int64_t*, std::size_t) noexcept{};
  // Optional completion sink. Called for every public completion token after
  // validation and before the next decode step. A terminal EOS stays in
  // Progress::generated_ids for exact evidence but is not exposed as content.
  bool (*emit_token)(void*, std::int64_t) noexcept{};
};
enum class Phase { prefill, decode };
enum class StopReason { not_finished, eos, max_new_tokens };
struct Step {
  Phase phase;
  std::uint64_t position;
  std::int64_t input_token;
  std::int64_t greedy{};
  bool greedy_available{};
  // Host steady-clock wall time from input upload through greedy readback.
  // Includes diagnostic capture when enabled; never a CUDA-only duration.
  std::uint64_t elapsed_ns{};
  std::size_t tokens{1};
};
struct Progress {
  std::vector<std::int64_t> generated_ids;
  std::vector<Step> steps;
  std::size_t prefill_steps{}, decode_steps{};
  std::size_t prefill_tokens{};
  std::uint64_t next_position{}, vocab_size{}, max_positions{};
  StopReason stop_reason{StopReason::not_finished};
  bool complete{};
};

// Fresh/reset Session only. Prefill uses real run(T) chunks selected by Request;
// decode stays run(1). The default chunk size1 preserves the original path. On failure
// progress retains completed forwards and returned tokens, never a success
// marker. The owning caller must close the Session (which drains) on failure.
// Input0 is token I64[capacity]. Optional scalar input1 mirrors the Session position for
// Plugins that need an explicit position tensor; otherwise launch.position is
// authoritative and no dummy input is uploaded. Batching requires implicit position.
// Outputs may expose either one final row or fixed-capacity rows; in the latter
// case the driver reads the last row completed by the current run(T).
// This is a private token-ID driver, not an alternate Runtime or model Oracle.
void generate(model_runtime_candidate::ModelSession&, Request, DeviceIo, Progress&);

}  // namespace mirage::experiments::full_target_runtime
