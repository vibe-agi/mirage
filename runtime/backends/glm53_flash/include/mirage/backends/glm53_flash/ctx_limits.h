// The GLM engine's context-window arithmetic (roadmap #5, 1M-context validation; docs/plans/glm-red-snow-native.md).
// Host-only, constexpr, no CUDA. engine.cu validates --max-tokens and --prefill-chunk with it and logs context_bytes();
// tests/ctx_limits_test.cpp checks the same functions on a CPU: the bytes per token against engine.cu's allocations,
// the largest value of every int32 index expression the kernels derive from a position at the supported maximum, the
// FP32 exactness of the drafter's RoPE positions, and the cursor protocol's command bound for a full-window prompt.
//
// What scales with the window (--max-tokens T, every rank, allocated and zeroed at start-up whatever the history):
//   per slot (--slots S; Engine::alloc_slots, slot_core.h layout), per DSA layer (11): the MLA latent [T][kv_lora 512]
//   BF16 (1,024 B/token), the indexer cache [T][257] BF16 (key 128 | gate 128 | valid; 514 B/token), the pooled keys
//   [T / 4 + 1][128] BF16 (64 B/token); and out_argmax / out_lp / out_forced / teacher [T] x 4 B (16 B/token):
//   17,638 B/token per slot; with memory M1's ring (MIRAGE_GLM53_IDX_RING=1, entry_ring.h) the indexer cache is a fixed
//   [32][257] BF16 ring + [32] int32 position tags per DSA layer and a 16-B error record (182,352 B per slot), so
//   11,984 B/token per slot;
//   shared by the slots (Engine::alloc): the indexer scores [16 rows][T / 4 + 1] FP32 (16 B/token).
//   One slot: 17,654 B/token, 2.31 GB at 131,072, 18.51 GB at 1,048,576; each more slot 17,638 B/token more.
// Nothing else does: the KDA conv / recurrent states, the drafter's K / V ring (4,096 slots, position & 4095), the state
// snapshots (KDA states + ring, 58 MB each), the chunk staging (1,024 rows), the sampling and media buffers are fixed.
#pragma once

#include <cstdint>
#include <string>

namespace glm53_ctx {

constexpr long long kRows = 16;             // engine.cu kRows: rows of a prefill span / verify step
constexpr long long kCmdTok = 1024;         // engine.cu kCmdTok: tokens per prefill command (the serving chunk)
constexpr long long kPool = 4;              // indexer.cu kPool: tokens per pooled key
constexpr long long kPacked = 257;          // indexer cache row (BF16): key 128 | gate 128 | valid 1
constexpr long long kIdxDim = 128;          // pooled key row (BF16)
constexpr long long kPositionMargin = 4 * kRows;  // GlmSlot::max_positions() = T - 64: a verify writes rows past it
constexpr long long kFrontMargin = 80;      // glm_front.py: limit = --max-context - 80 (>= the engine's margin)
constexpr long long kMinTokens = 128;       // below: no useful window (and T - 64 would leave < 64 positions)
// The largest --max-tokens accepted: every position stays exactly representable in FP32 (the DFlash2 drafter's RoPE
// angle is float(pos) * inv_freq, dflash.cu rope_cs) and every int32 index expression of the kernels stays below
// 2^25, far from 2^31 (ctx_limits_test). Memory caps a real window much lower (18.5 GB per rank at 2^20).
constexpr long long kMaxTokensSupported = 1LL << 24;
// --prefill-chunk C: the grouped MoE's combine runs a grid of (H / 256, C) CTAs and its GEMMs (I / 32, groups):
// CUDA's gridDim.y limit 65,535 bounds C (a multiple of 16) and the groups (experts + C top_k / 16 + C / 16).
constexpr long long kMaxGridY = 65535;
constexpr long long kMaxPrefillChunk = 65520;
// cursor_backend_service.cpp command_bytes: one protocol command line (a begin carries the prompt's appended tokens)
constexpr long long kCursorCommandBytes = 16LL << 20;

// GlmSlot::max_positions(): the history a slot may hold. Only meaningful for a T that check_max_tokens() accepts.
constexpr long long max_positions(long long max_tokens) { return max_tokens - kPositionMargin; }

// The position-indexed buffers of engine.cu for --max-tokens T and S slots (Engine::alloc_slots: per slot, per DSA
// layer and the outputs; Engine::alloc: the indexer scores, once). entry_ring_rows > 0 (memory M1): `packed` is the
// slot's indexer-entry ring (slot_core.h layout with Dims::entry_ring, entry_ring.h entry_ring_bytes), not T rows.
struct ContextBytes {
  long long latent = 0, packed = 0, pool_keys = 0;  // one slot, all DSA layers together
  long long outputs = 0;                            // one slot
  long long idx_scores = 0;                         // shared by the slots
  long long slots = 1;
  long long total = 0;                              // slots x per_slot() + shared()
  constexpr long long per_slot() const { return latent + packed + pool_keys + outputs; }
  constexpr long long shared() const { return idx_scores; }
};
constexpr ContextBytes context_bytes(long long max_tokens, long long dsa_layers, long long kv_lora, long long slots = 1,
                                     long long entry_ring_rows = 0) {
  ContextBytes b;
  const long long pools = max_tokens / kPool + 1;
  b.latent = dsa_layers * max_tokens * kv_lora * 2;          // st.latent = zeros(lay.latent): T * kv_lora * 2
  b.packed = entry_ring_rows == 0
                 ? dsa_layers * max_tokens * kPacked * 2     // st.packed = zeros(lay.packed): T * 257 * 2
                 : dsa_layers * entry_ring_rows * (kPacked * 2 + 4) + 16;  // M1: st.ering, rows + tags + the record
  b.pool_keys = dsa_layers * pools * kIdxDim * 2;            // st.pool_keys = zeros(lay.pool_keys): (T / 4 + 1) * 128 * 2
  b.outputs = 4 * max_tokens * 4;                            // out_argmax, out_lp, out_forced, teacher: lay.outs each
  b.idx_scores = kRows * pools * 4;                          // idx_scores = zeros(R * (T / 4 + 1) * 4)
  b.slots = slots;
  b.total = slots * b.per_slot() + b.shared();
  return b;
}

// "" when the engine supports --max-tokens T, else why not (the engine refuses it before touching the GPU).
inline std::string check_max_tokens(long long max_tokens) {
  if (max_tokens < kMinTokens)
    return "--max-tokens " + std::to_string(max_tokens) + " is below " + std::to_string(kMinTokens) +
           " (a slot holds --max-tokens - 64 positions)";
  if (max_tokens > kMaxTokensSupported)
    return "--max-tokens " + std::to_string(max_tokens) + " exceeds " + std::to_string(kMaxTokensSupported) +
           " (positions must stay exact in FP32 for the drafter's RoPE; the engine's index arithmetic is checked to there)";
  return "";
}

// "" when --prefill-chunk C (0: off) is supported, else why not.
inline std::string check_prefill_chunk(long long chunk) {
  if (chunk == 0) return "";
  if (chunk < 16 || chunk % 16 != 0) return "--prefill-chunk must be 0 or a multiple of 16";
  if (chunk > kMaxPrefillChunk)
    return "--prefill-chunk " + std::to_string(chunk) + " exceeds " + std::to_string(kMaxPrefillChunk) +
           " (the grouped MoE's combine grid has one CTA row per token, CUDA's gridDim.y limit is 65,535)";
  return "";
}

// moe_gemm.cu mirage_glm53_moe_gemm_max_groups (the same formula, 64-bit): the grouped GEMMs' gridDim.y.
constexpr long long moe_gemm_max_groups(long long rows, long long top_k, long long experts) {
  return experts + (rows * top_k + 15) / 16 + (rows + 15) / 16;
}

// The bytes of the largest cursor-protocol begin a front sends for a prompt of `tokens` appended tokens: every token
// at its widest JSON form (a media identity token < 2^32: 10 digits and a comma), 16 rollback points, the fixed
// fields (glm_front.py EngineClient.generate; the engine reads one line of at most kCursorCommandBytes).
constexpr long long begin_bytes_bound(long long tokens) {
  constexpr long long kPerToken = 11;       // "4294967295," -- vocabulary ids (< 154,880) take at most 7
  constexpr long long kRollback = 16 * 11;  // rollback_points: <= 16 positions < 2^24 (8 digits) + commas
  constexpr long long kFixed = 512;         // op, request_id, slot, keep, keep_digest, eos_ids, max_new_tokens, ...
  return tokens * kPerToken + kRollback + kFixed;
}

}  // namespace glm53_ctx
