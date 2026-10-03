#pragma once

// Device token sampler (temperature / top-k / top-p) for the V4 runtime.
//
// Exact definition (implemented bit for bit by sampler.cu and by the CPU
// reference in tests/sampler_test.cu; the arithmetic helpers live in
// src/sampler_math.cuh):
//
//  0. Greedy: larger logit wins, equal logits keep the smaller id, NaN is never
//     chosen, all-NaN gives id 0 (the order of the greedy/local-argmax kernels).
//     mode == 0 or !(temperature > 0) returns the greedy token.
//  1. m = the greedy logit. m == -inf (no finite or +inf logit) returns the
//     greedy token. m == +inf: w_i = 1 for x_i == +inf, else 0.
//  2. Otherwise inv = 1 / max(T, 1e-5) (fp32, as the official
//     `logits / max(temperature, 1e-5)`), s_i = (x_i - m) * inv (fp32, RN) and
//     w_i = sampler_exp(s_i): fixed fp32 fma sequence (Cody-Waite reduction,
//     degree-6 polynomial) with sampler_exp(0) == 1 and 0 for NaN or
//     s <= -28. NaN logits get w = 0. w_i < 2^-40 is set to 0.
//  3. Mass q_i = floor(w_i * 2^40) (exact integer, q_max = 2^40); all sums
//     below are exact 64/128-bit integer sums, so any reduction order gives
//     the same result.
//  4. Order: tokens with w_i > 0 sorted by w desc (fp32 bits), ties by
//     smaller id. P = their count, Q = their total mass, C_n = mass of the
//     first n tokens.
//  5. top_k: K = top_k if 0 < top_k < P, else P. Z = C_K.
//  6. top_p: p24 = floor(top_p * 2^24) (top_p >= 1 or NaN: 2^24; <= 0: 0),
//     tau = max(1, ceil(p24 * Z / 2^24)); the nucleus is the first n tokens
//     with n = min{n : C_n >= tau} (so n <= K), N = C_n.
//  7. Draw: Philox4x32-10, key = (seed lo, seed hi), counter = (position lo,
//     position hi, 0, 0), output words o0..o3; R = o0:o1:o2:o3 (o0 most
//     significant, 128 bits) and u = floor(R * N / 2^128) in [0, N).
//  8. Token: the nucleus member i with the smallest id such that the sum of
//     q_j over nucleus members j <= i exceeds u (inverse CDF in id order).
//     P(token = i) = q_i / N for every nucleus member.
//
// `position` is the absolute sequence position of the drawn token (the number
// of tokens before it), so a continued session draws exactly what a fresh run
// of the same prompt draws for the same seed, and every TP rank draws the same
// token from bit-identical logits.
//
// This header is host-only C++ (no CUDA headers); streams and buffers are
// passed as opaque pointers and the functions return cudaError_t values.

#include <cstddef>
#include <cstdint>

namespace mirage::backends::deepseek_v4_ffn {

// Device-resident parameters; the host uploads them (from pinned memory, on
// the launch stream) before every launch, so a captured graph never changes.
struct SamplerParams final {
  std::uint32_t mode{0};  // 0 greedy, 1 sample
  float temperature{0.0F};
  float top_p{1.0F};
  std::uint32_t top_k{0};
  std::uint64_t seed{0};
  std::uint64_t position{0};
};
static_assert(sizeof(SamplerParams) == 32);

// Optional per-draw record (tests and diagnostics).
struct SamplerTrace final {
  std::int64_t token{};
  std::int64_t greedy{};
  float max_logit{};
  std::uint32_t positive{};       // P
  std::uint64_t total_mass{};     // Q
  std::uint64_t kept_mass{};      // Z
  std::uint64_t threshold{};      // tau
  std::uint64_t nucleus_mass{};   // N
  std::uint64_t draw{};           // u
  std::uint32_t boundary_key{};   // w bits of the last nucleus token
  std::uint32_t boundary_id{};
  std::uint32_t nucleus_count{};  // n
  // bit 0 sampled, 1 degenerate (greedy fallback), 2 top-k active,
  // 3 top-k refined past level 1, 4 top-p refined past level 1,
  // 5 an id-rank resolution was needed (more tied keys than fit in shared).
  std::uint32_t flags{};
};
static_assert(sizeof(SamplerTrace) == 80);

// All-gather of `count` fp32 values per rank with NCCL semantics (rank r's
// `send` lands at recv + r * count), enqueued on `stream`. It only moves
// bytes, so the TP exchange blocks below travel through it unchanged.
using SamplerAllGather = bool (*)(void* opaque, const void* send, void* recv,
                                  std::size_t count, void* stream);

// TP draw without the full logits exchange (M7b), same definition. Layout
// (any vocab and world >= 2, given by the model): vocab = world * shard_count,
// rank r owns global ids [r * shard_count, (r + 1) * shard_count) at float
// offset shard_offset of its logits buffer, and the buffer's first 2 * world
// floats hold the all-reduced local-argmax header, one (value, id) pair per
// rank in the greedy order (the V4 lm_head local-argmax Package).
//   local  every rank computes the keys of its vocab shard (m = the greedy
//          logit from the header) and lists every local token with key >=
//          theta_r in one exchange block, theta_r = the lowest level-1 bucket
//          boundary above which at most tp_candidates(world) tokens lie, plus
//          the exact count and mass of the rest and its total mass Q_r;
//   gather one all-gather of the blocks (tp_block_bytes per rank);
//   merge  every rank: Theta = max over ranks of theta_r (min_key when a rank
//          listed all its tokens). Every token with key >= Theta is listed, so
//          those tokens are an exact prefix of the global (w desc, id asc)
//          order; P and Q are exact sums. If the top-k position and the
//          nucleus end inside that prefix, the token is drawn from it
//          (resolved). If top-k is off and tau == Q (top_p >= 1), the nucleus
//          is every positive token: the owner of u (ranks in id order) scans
//          its shard and one 8-byte-per-rank all-gather shares the token.
//          Anything else (a nucleus reaching below Theta, degenerate logits)
//          falls back to the full exchange
//          (mirage_deepseek_v4_sample_shard_exchange).
// Every decision is a function of the gathered bytes and the parameters, so
// all ranks take the same path and draw the same token.
enum class SamplerPath : std::uint32_t { resolved = 0, owner_scan = 1, full = 2 };

struct SamplerDecision final {
  std::int64_t token{-1};      // resolved / owner-scan result
  std::uint32_t path{};        // SamplerPath
  std::uint32_t owner{};       // owner-scan: rank whose shard holds the token
  std::uint64_t offset{};      // owner-scan: u minus the mass of lower ranks
  std::uint64_t positive{};    // P
  std::uint64_t total_mass{};  // Q
  std::uint64_t kept_mass{};   // Z
  std::uint64_t threshold{};   // tau
  std::uint64_t nucleus_mass{};  // N
  std::uint64_t draw{};          // u
  std::uint32_t boundary_key{};  // resolved: last nucleus token
  std::uint32_t boundary_id{};
  std::uint32_t nucleus_count{};  // resolved: n
  std::uint32_t listed{};         // tokens in the merged prefix (key >= Theta)
};
static_assert(sizeof(SamplerDecision) == 88);

}  // namespace mirage::backends::deepseek_v4_ffn

// Scratch bytes for one draw over `vocab` logits (256-byte aligned buffer).
extern "C" std::size_t mirage_deepseek_v4_sampler_workspace_bytes(int vocab);
// One draw from fp32 `logits[vocab]` (device) with device `params`
// (SamplerParams); writes the token (int64) to device `token` and, when
// `trace` is not null, a SamplerTrace. Enqueues one memset and five kernels
// on `stream` (graph-capturable, no host synchronization; the workspace must
// not be shared by concurrent draws). Returns a cudaError_t value.
extern "C" int mirage_deepseek_v4_sample(const void* logits, int vocab,
                                         const void* params, void* workspace,
                                         void* token, void* trace, void* stream);
// Full exchange for a TP vocab shard (any vocab; vocab = world *
// shard_count): this rank's shard at logits + shard_offset is all-gathered
// into `gathered` (vocab floats, rank order) with `gather`, then sampled, so
// every rank samples bit-identical logits. Returns cudaErrorInvalidValue for
// an inconsistent layout or a missing gather/gathered buffer.
extern "C" int mirage_deepseek_v4_sample_shard_exchange(
    const void* logits, int vocab, int shard_offset, int shard_count, void* gathered,
    mirage::backends::deepseek_v4_ffn::SamplerAllGather gather, void* gather_opaque,
    const void* params, void* workspace, void* token, void* trace, void* stream);
// One draw from the V4 LM-head output buffer `logits` (the ModelSession's
// logits port) per the layout recorded by the V4 lm_head node: full logits
// are sampled in place (mirage_deepseek_v4_sample), a TP vocab shard goes
// through mirage_deepseek_v4_sample_shard_exchange. Returns
// cudaErrorInvalidValue when no layout was recorded or a shard layout lacks
// `gather`/`gathered`.
extern "C" int mirage_deepseek_v4_sample_lm_head(
    const void* logits, int vocab, void* gathered,
    mirage::backends::deepseek_v4_ffn::SamplerAllGather gather, void* gather_opaque,
    const void* params, void* workspace, void* token, void* trace, void* stream);
// LM-head logits layout recorded by the V4 lm_head node at its last launch or
// capture: 0 none yet, 1 full logits (replicated on every TP rank), 2 this TP
// rank's vocab shard only, at float offset *shard_offset (count *shard_count,
// global ids rank * count ...). Rank 0's shard starts 64 floats in so that the
// 4-float local-argmax header at the buffer start never overwrites logits.
extern "C" int mirage_deepseek_v4_lm_head_layout(int* shard_offset, int* shard_count);

// ---- TP candidate exchange (M7b; see SamplerDecision above) ----
// Candidates listed per rank (world ranks share 4096 merge slots).
extern "C" int mirage_deepseek_v4_sampler_tp_candidates(int world);
// Bytes of one rank's exchange block (a multiple of 8).
extern "C" std::size_t mirage_deepseek_v4_sampler_tp_block_bytes(int world);
// Scratch bytes for one rank (256-byte aligned buffer).
extern "C" std::size_t mirage_deepseek_v4_sampler_tp_workspace_bytes(int shard_count);
// Local stage: keys of this rank's shard at logits + shard_offset (count
// shard_count, global ids rank * shard_count + i) and its exchange block.
// `logits` is the LM-head buffer whose first 2 * world floats hold the
// all-reduced local-argmax header (they must not overlap the shard).
extern "C" int mirage_deepseek_v4_sample_tp_local(const void* logits, int shard_offset,
                                                  int shard_count, int rank, int world,
                                                  const void* params, void* workspace,
                                                  void* send_block, void* stream);
// Merge stage on the gathered blocks (world blocks, rank order): writes the
// SamplerDecision (resolved token, owner-scan request or full fallback).
extern "C" int mirage_deepseek_v4_sample_tp_merge(const void* recv_blocks, int world,
                                                  const void* params, void* decision,
                                                  void* stream);
// Owner-scan stage: the owner writes the global token id to `token_slot`
// (int64), the other ranks -1; after an all-gather of the slots (8 bytes per
// rank), mirage_deepseek_v4_sample_tp_finish copies the owner's slot into
// the decision's token.
extern "C" int mirage_deepseek_v4_sample_tp_scan(const void* decision, int shard_offset,
                                                 int shard_count, int rank, void* workspace,
                                                 void* token_slot, void* stream);
extern "C" int mirage_deepseek_v4_sample_tp_finish(const void* recv_slots, void* decision,
                                                   void* stream);
