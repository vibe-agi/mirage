// Chunked prefill for the V4 harness (prefill contract R). A chunk of prompt
// tokens is staged for the V4 Plugins (native::PrefillChunkV1) and executed as
// one state-only step of the ModelSession (run_state_only_chunk): the attention
// side of every layer as one M-row launch, the FFN nodes as the M-row twins of
// the M = 1 decode kernels (prefill_ffn.hpp). Afterwards the session position and every state byte equal
// those of the same tokens fed one by one (docs/plans/
// deepseek-v4-0731-prefill-attention.md, "Wiring").
//
// MIRAGE_V4_PREFILL_CHUNK=M (2..16384) enables it: an arena of M rows is
// allocated after activation and PrefillArena::control() must be referenced by
// the Plugins' ActivationInput before activation.
#pragma once

#include "model_runtime.hpp"
#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"

#include <cuda.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" unsigned long long mirage_deepseek_v4_prefill_attention_workspace(int ratio, int rows,
                                                                             int compressed_capacity,
                                                                             int local_heads);
extern "C" unsigned long long mirage_deepseek_v4_prefill_ffn_workspace(int rows);

namespace mirage::experiments::deepseek_v4_prefill {

namespace model = mirage::model_runtime_candidate;
namespace native = mirage::backends::deepseek_v4_ffn;

inline void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
inline void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS)
    throw std::runtime_error(std::string(what) + " (CUDA driver error " + std::to_string(status) + ")");
}

// Comma-separated unsigned list from the environment (empty if unset).
inline std::vector<std::size_t> environment_list(const char* name) {
  std::vector<std::size_t> values;
  const char* text = std::getenv(name);
  if (!text) return values;
  std::string_view rest(text);
  while (!rest.empty()) {
    const auto comma = rest.find(',');
    const auto item = rest.substr(0, comma);
    std::size_t value{};
    const auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
    check(parsed.ec == std::errc{} && parsed.ptr == item.data() + item.size() && value != 0,
          "V4 prefill list variable differs");
    values.push_back(value);
    if (comma == std::string_view::npos) break;
    rest.remove_prefix(comma + 1);
  }
  return values;
}

class PrefillArena final {
 public:
  static std::unique_ptr<PrefillArena> from_environment() {
    const auto values = environment_list("MIRAGE_V4_PREFILL_CHUNK");
    if (values.empty()) return {};
    // Up to 16384 rows: the M-row FFN (M4) is ~1.7x cheaper per token at
    // 8192 rows than at 2048; the session control link carries a whole chunk
    // in one frame (layer0_ffn_model_runtime.cpp session_max_values).
    check(values.size() == 1 && values[0] >= 2 && values[0] <= 16384,
          "MIRAGE_V4_PREFILL_CHUNK must be one row count in [2, 16384]");
    return std::make_unique<PrefillArena>(static_cast<std::uint32_t>(values[0]));
  }

  explicit PrefillArena(std::uint32_t capacity) { control_.capacity = capacity; }
  ~PrefillArena() {
    for (const auto pointer : allocations_) static_cast<void>(cuMemFree(pointer));
  }
  PrefillArena(const PrefillArena&) = delete;
  PrefillArena& operator=(const PrefillArena&) = delete;

  [[nodiscard]] const native::PrefillChunkV1* control() const noexcept { return &control_; }
  [[nodiscard]] std::uint32_t capacity() const noexcept { return control_.capacity; }

  // Buffers for chunks of up to capacity() rows of a Plan with `max_positions`
  // positions (compressed row capacities max_positions / 4 and / 128).
  void allocate(std::uint64_t max_positions) {
    check(allocations_.empty() && max_positions >= 1 && max_positions <= (1ULL << 20),
          "V4 prefill arena allocation differs");
    const std::size_t rows = control_.capacity;
    const int ratio4_rows = static_cast<int>(max_positions / 4);
    const int ratio128_rows = static_cast<int>(max_positions / 128);
    control_.token_ids = take(rows * 8);
    control_.hidden = take(rows * 4 * 4096 * 2);
    control_.ffn_input = take(rows * 4096 * 2);
    control_.residual = take(rows * 4 * 4096 * 2);
    control_.post = take(rows * 4 * 4);
    control_.comb = take(rows * 16 * 4);
    control_.shared = take(rows * 4096 * 2);
    control_.route_ids = take(rows * 6 * 4);
    control_.route_weights = take(rows * 6 * 4);
    control_.routed = take(rows * 4096 * 4);
    control_.branch = take(rows * 4096 * 2);
    const auto workspace = std::max({
        mirage_deepseek_v4_prefill_attention_workspace(0, static_cast<int>(rows), 0, 32),
        mirage_deepseek_v4_prefill_attention_workspace(4, static_cast<int>(rows), ratio4_rows, 32),
        mirage_deepseek_v4_prefill_attention_workspace(128, static_cast<int>(rows), ratio128_rows, 32)});
    control_.attention_workspace = take(workspace);
    control_.attention_workspace_bytes = workspace;
    // Scratch of the FFN seams' M-row twins (Router, routed, shared).
    control_.ffn_workspace_bytes = mirage_deepseek_v4_prefill_ffn_workspace(static_cast<int>(rows));
    check(control_.ffn_workspace_bytes != 0, "V4 prefill FFN workspace differs");
    control_.ffn_workspace = take(control_.ffn_workspace_bytes);
    // Per-query cuBLAS logits for the pre-R-idx p16/p256 lists only (the A/B
    // MIRAGE_V4_LEGACY_INDEX_LISTS mode); long-context Plans never use them.
    if (max_positions <= 256) {
      control_.index_logits_bytes = rows * 64 * static_cast<std::size_t>(std::max(ratio4_rows, 1)) * 2;
      control_.index_logits = take(control_.index_logits_bytes);
    }
  }

  // One chunk: `tokens` at the session's position, state only. The first call
  // allocates the buffers for the session's Plan.
  void run(model::ModelSession& session, std::span<const std::int64_t> tokens) {
    if (allocations_.empty()) allocate(session.snapshot().max_positions);
    check(!tokens.empty() && tokens.size() <= control_.capacity && control_.hidden != nullptr &&
              control_.rows == 0,
          "V4 prefill chunk differs");
    const auto position = session.snapshot().position;
    // The previous step completes before the staged IDs are overwritten, and
    // the (pageable) upload lands before the step's stream reads it.
    check(cuCtxSynchronize(), "V4 prefill: previous step failed");
    check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(control_.token_ids), tokens.data(),
                       tokens.size() * sizeof(std::int64_t)),
          "V4 prefill token upload failed");
    check(cuCtxSynchronize(), "V4 prefill token upload failed");
    control_.position = position;
    control_.rows = static_cast<std::uint32_t>(tokens.size());
    try {
      session.run_state_only_chunk(tokens.size());
    } catch (...) {
      control_.rows = 0;
      throw;
    }
    control_.rows = 0;
    check(session.snapshot().position == position + tokens.size(), "V4 prefill chunk position differs");
  }

 private:
  void* take(std::size_t bytes) {
    CUdeviceptr pointer{};
    check(cuMemAlloc(&pointer, std::max<std::size_t>(bytes, 256)), "V4 prefill arena allocation failed");
    allocations_.push_back(pointer);
    return reinterpret_cast<void*>(pointer);
  }

  native::PrefillChunkV1 control_{};
  std::vector<CUdeviceptr> allocations_;
};

// Deterministic synthetic prompt (SplitMix64 of the seed), token IDs < vocab.
inline std::vector<std::int64_t> synthetic_prompt(std::int64_t seed, std::size_t length,
                                                  std::uint64_t vocab = 129280) {
  std::vector<std::int64_t> tokens(length);
  std::uint64_t state = static_cast<std::uint64_t>(seed) * 0x9e3779b97f4a7c15ULL + 0x632be59bd9b4e019ULL;
  for (auto& token : tokens) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    token = static_cast<std::int64_t>((z ^ (z >> 31)) % vocab);
  }
  return tokens;
}

inline std::uint64_t fnv1a(const void* data, std::size_t bytes,
                           std::uint64_t hash = 1469598103934665603ULL) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    hash ^= p[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

struct PromptResult final {
  std::vector<std::int64_t> tokens;   // greedy tokens: first after the prompt, then generated
  std::vector<std::uint64_t> hidden;  // FNV-1a of the final hidden after every full step
  double prefill_ms{};                // prompt through the first greedy token
  double decode_ms{};                 // the remaining generation steps
};

// Prompt then greedy generation of `new_tokens` tokens in the current (reset)
// session: prompt[0 .. L-2] in state-only chunks of `chunk` rows (1: scalar
// state-only steps), the last prompt token and every generated token as full
// one-token steps (the CUDA graph when prepared).
inline PromptResult run_prompt(model::ModelSession& session, PrefillArena* arena,
                               std::span<const std::int64_t> prompt, std::size_t chunk,
                               std::size_t new_tokens) {
  check(!prompt.empty() && new_tokens >= 1 && session.snapshot().position == 0 &&
            prompt.size() + new_tokens - 1 <= session.snapshot().max_positions &&
            (chunk == 1 || (arena != nullptr && chunk <= arena->capacity())),
        "V4 prompt run differs");
  PromptResult result;
  const auto token_port = session.input(0);
  const auto hidden_port = session.output(0);
  const auto greedy_port = session.output(2);
  check(token_port.bytes == sizeof(std::int64_t) && greedy_port.bytes == sizeof(std::int64_t),
        "V4 prompt ports differ");
  std::vector<unsigned char> hidden(hidden_port.bytes);
  const auto step = [&](std::int64_t token, bool full) {
    check(cuCtxSynchronize(), "V4 prompt previous step failed");
    check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(token_port.device), &token, sizeof(token)),
          "V4 prompt token upload failed");
    check(cuCtxSynchronize(), "V4 prompt token upload failed");
    if (!full) {
      session.run_state_only(1);
      return std::int64_t{-1};
    }
    session.run(1);
    check(cuCtxSynchronize(), "V4 prompt step failed");
    std::int64_t greedy{};
    check(cuMemcpyDtoH(&greedy, reinterpret_cast<CUdeviceptr>(greedy_port.device), sizeof(greedy)),
          "V4 prompt greedy download failed");
    check(cuMemcpyDtoH(hidden.data(), reinterpret_cast<CUdeviceptr>(hidden_port.device), hidden.size()),
          "V4 prompt hidden download failed");
    result.hidden.push_back(fnv1a(hidden.data(), hidden.size()));
    return greedy;
  };
  const auto started = std::chrono::steady_clock::now();
  const auto body = prompt.first(prompt.size() - 1);
  for (std::size_t offset = 0; offset < body.size();) {
    const auto count = std::min(chunk, body.size() - offset);
    if (chunk == 1)
      step(body[offset], false);
    else
      arena->run(session, body.subspan(offset, count));
    offset += count;
  }
  result.tokens.push_back(step(prompt.back(), true));
  const auto prefilled = std::chrono::steady_clock::now();
  for (std::size_t index = 1; index < new_tokens; ++index)
    result.tokens.push_back(step(result.tokens.back(), true));
  const auto finished = std::chrono::steady_clock::now();
  result.prefill_ms = std::chrono::duration<double, std::milli>(prefilled - started).count();
  result.decode_ms = std::chrono::duration<double, std::milli>(finished - prefilled).count();
  return result;
}

// MIRAGE_V4_PROMPT_LENGTHS=L1,L2,.. and MIRAGE_V4_PREFILL_CHUNKS=C1,C2,.. (the
// first chunk size is the reference, normally 1 = scalar): for every length a
// synthetic prompt from `seed` is prefilled with every chunk size and followed
// by `new_tokens` greedy steps; every run must give the reference's tokens and
// per-step final-hidden hashes. Prints one line per run and a result line;
// returns a proof hash of all tokens (both TP ranks must agree on it).
inline std::uint64_t run_prompt_gate(model::ModelSession& session, PrefillArena* arena,
                                     std::int64_t seed, std::size_t new_tokens, std::ostream& out,
                                     bool& passed) {
  const auto lengths = environment_list("MIRAGE_V4_PROMPT_LENGTHS");
  auto chunks = environment_list("MIRAGE_V4_PREFILL_CHUNKS");
  if (chunks.empty()) chunks = {1, arena ? arena->capacity() : 1};
  check(!lengths.empty(), "MIRAGE_V4_PROMPT_LENGTHS is empty");
  std::uint64_t proof = 1469598103934665603ULL;
  std::size_t runs = 0, mismatches = 0;
  for (const auto length : lengths) {
    const auto prompt = synthetic_prompt(seed + static_cast<std::int64_t>(length), length);
    PromptResult reference;
    for (std::size_t index = 0; index < chunks.size(); ++index) {
      const auto chunk = std::min(chunks[index], std::max<std::size_t>(length - 1, 1));
      if (session.snapshot().position != 0) session.reset();
      const auto result = run_prompt(session, arena, prompt, chunk, new_tokens);
      session.reset();
      const bool same = index == 0 || (result.tokens == reference.tokens && result.hidden == reference.hidden);
      if (index == 0) reference = result;
      ++runs;
      mismatches += same ? 0 : 1;
      std::uint64_t hidden_hash = 1469598103934665603ULL;
      for (const auto value : result.hidden) hidden_hash = fnv1a(&value, sizeof(value), hidden_hash);
      for (const auto token : result.tokens) proof = fnv1a(&token, sizeof(token), proof);
      out << "v4_prefill_gate length=" << length << " chunk=" << chunks[index] << " rows_per_chunk=" << chunk
          << " prefill_ms=" << result.prefill_ms << " prefill_tok_s=" << length * 1000.0 / result.prefill_ms
          << " decode_ms=" << result.decode_ms << " first_token=" << result.tokens.front()
          << " first_hidden=" << result.hidden.front() << " hidden_hash=" << hidden_hash
          << " match=" << (same ? "yes" : "NO") << " tokens=";
      for (std::size_t i = 0; i < result.tokens.size(); ++i) out << (i ? "," : "") << result.tokens[i];
      out << std::endl;
    }
  }
  passed = mismatches == 0;
  out << "v4_prefill_gate_result=" << (passed ? "PASS" : "FAIL") << " runs=" << runs
      << " mismatches=" << mismatches << std::endl;
  return proof;
}

}  // namespace mirage::experiments::deepseek_v4_prefill
