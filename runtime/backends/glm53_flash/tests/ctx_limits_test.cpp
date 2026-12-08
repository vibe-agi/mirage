// CPU test of the engine's context-window arithmetic (include/mirage/backends/glm53_flash/ctx_limits.h; roadmap #5):
//   1. the position-indexed bytes per rank (context_bytes) == what the engine allocates: per slot slot_core.h's layout
//      (the sizes Engine::alloc_slots allocates), the shared indexer scores engine.cu's Engine::alloc expression; for
//      the stages 128K / 256K / 512K / 1M, one and two slots, and the supported maximum, in 64-bit (the 1M total,
//      18.5 GB, overflows 32 bits); what a second slot costs at 1M;
//   2. --max-tokens validation: GlmSlot::max_positions() = T - 64 wrapped to 2^64 - 32 for T = 32 before the check
//      (the session would have admitted a history past the caches); the bounds accepted / refused;
//   3. int32 headroom: the largest value of every int-typed index expression the kernels and the serving host code
//      derive from a position (step.cu incl. the joint step's write_at_pos2, indexer.cu, sparse_mla.cu, sample.cu,
//      dflash.cu, engine.cu incl. the joint step's bank offsets), evaluated in
//      64-bit at the supported maximum, stays below 2^25; the batch host copies' old `positions * 4` (int) did not;
//   4. the drafter's RoPE: every position below the maximum is exact in FP32, the first one past it is not; the angle
//      rounding at 1M (report);
//   5. --prefill-chunk: CUDA's gridDim.y limit for the grouped MoE's combine (C rows) and GEMMs (groups);
//   6. the cursor protocol: a full-window begin (worst case: every token a 10-digit media identity token) fits the
//      16 MiB command bound at 1M (and the largest window that does); the bound itself == cursor_backend_service.cpp's
//      (argv[1]: that file, optional);
//   7. memory M1's entries ring (docs/plans/glm-memory.md section 2.11 O-CPU): with entry_ring_rows 32, context_bytes
//      == the engine's allocations (slot_core.h's layout with Dims::entry_ring, entry_ring.h's one ring per slot) at
//      every stage, one and two slots, and the maximum; 11,984 B per position per slot plus the fixed 182,352-B ring
//      (and the pool keys' one spare row); without it every figure is section 1's.
// Prints one PASS / FAIL line per check, "ctx limits: ALL PASS" last (build.sh: g++ -O2 -std=c++20 -Ibackend/include).
#include "mirage/backends/glm53_flash/ctx_limits.h"
#include "mirage/backends/glm53_flash/entry_ring.h"
#include "mirage/backends/glm53_flash/slot_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace glm53_ctx;

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

// The real configuration (the shard manifest of RED-SNOW 5.3 Flash: 45 layers, 11 DSA, kv_lora 512, index_topk 2048).
constexpr long long kDsaLayers = 11, kKvLora = 512, kIdxTopk = 2048, kExperts = 288, kTopK = 8;
constexpr long long kInt32Max = std::numeric_limits<std::int32_t>::max();

// What the engine allocates: per slot slot_core.h's layout (Engine::alloc_slots allocates exactly lay.latent,
// lay.packed, lay.pool_keys per DSA layer and lay.outs for each of the four outputs), and the shared indexer scores
// (Engine::alloc: idx_scores = zeros(R * static_cast<size_t>(max_tokens / 4 + 1) * 4), verbatim), in size_t.
// entry_ring (memory M1): Engine::alloc_slots then allocates no table but one ring per slot (entry_ring.h
// entry_ring_bytes == every layer's lay.packed + lay.ering_tags, and lay.ering_err).
long long engine_alloc_bytes(int max_tokens, int slots = 1, int entry_ring = 0) {
  glm53_slots::Dims d;
  d.kv_lora = static_cast<int>(kKvLora);
  d.n_dsa = static_cast<int>(kDsaLayers);
  d.max_tokens = max_tokens;
  d.entry_ring = entry_ring;
  const glm53_slots::Layout lay = glm53_slots::layout(d);
  const size_t per_slot = lay.dsa() + 4 * lay.outs + static_cast<size_t>(lay.n_dsa) * lay.ering_tags + lay.ering_err;
  const size_t R = 16;
  const size_t shared = R * static_cast<size_t>(max_tokens / 4 + 1) * 4;  // idx_scores
  return static_cast<long long>(static_cast<size_t>(slots) * per_slot + shared);
}

// The largest values of the int-typed index expressions, for a window T: the history holds at most max_positions(T)
// tokens, a step runs at most kRows rows past its position p (p <= max_positions(T)).
struct IntExpr {
  const char* where;
  long long value;
};
std::vector<IntExpr> int_expressions(long long T) {
  const long long p = max_positions(T);           // state[1] at the last step (serving) -- the batch run stays lower
  const long long r = kRows - 1;                  // the last row of a span / verify step
  const long long tokens = p + 1 + r;             // indexer.cu / step.cu: state[1] + 1 + row
  const long long pools = tokens / kPool;
  const long long max_pools = T / kPool;
  const long long warps_total = 1024LL * 8;       // pool_scores: p += gridDim.x * warps (grid x <= 1024, 8 warps)
  return {
      {"step.cu write_at_pos / indexer_entry: state[1] + r", p + r},
      {"step.cu write_at_pos2 (the joint step): state_b[1] + r % bank", p + 8 - 1},
      {"step.cu pool_key_step / indexer.cu pool_scores, select_topk: tokens = state[1] + 1 + row", tokens},
      {"indexer.cu pool_scores: the pool loop p + gridDim.x * warps", pools + warps_total},
      {"indexer.cu select_topk: kPool * p + j (selected token ids), tail_start + i", kPool * pools + kPool - 1},
      {"indexer.cu select_rows: (max_pools + 7) (the score grid)", max_pools + 7},
      {"sparse_mla.cu attend: base + i over the topk list (n = index_topk + 3)", kIdxTopk + 3 + 128},
      {"step.cu advance / advance_verify, sample.cu: pos + row, pos + n_match + 1, next + t", p + kRows + kRows},
      {"step.cu logits_summary: teacher[pos + 1]", p + r + 1},
      // keys [first, last): first = max(0, pos0 - 2047), k0 = first + chunk * 64 (chunk < 33), t < 64
      {"dflash.cu draft_attn: first + chunk * 64 + t, (k0 + t) & (ring - 1)", std::max(p - 2047 + 32 * 64 + 63, 33LL * 64)},
      {"engine.cu serving: (int32) dev in commands, P + n, pos - anchor, st[1] - p", p + kCmdTok},
      // attention_joint: idx_scores + r0 * pools and topk + r0 * (index_topk + 3), r0 = b * 8 a size_t (64-bit)
      {"engine.cu joint step: bank offsets r0 * pools (size_t), the bank's rows r0 + r", 16},
      {"engine.cu batch (before ctx1m): positions * 4 bytes as int", 4 * (T - 2 * kRows - 1)},
  };
}

std::string fmt_gb(long long b) {
  char s[64];
  std::snprintf(s, sizeof s, "%.3f GB", static_cast<double>(b) / 1e9);
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  // ---- 1. bytes per rank
  const long long stages[] = {131072, 262144, 524288, 1048576};
  for (long long T : stages) {
    const ContextBytes b = context_bytes(T, kDsaLayers, kKvLora), b2 = context_bytes(T, kDsaLayers, kKvLora, 2);
    check(b.total == engine_alloc_bytes(static_cast<int>(T)) && b2.total == engine_alloc_bytes(static_cast<int>(T), 2),
          "context_bytes(" + std::to_string(T) + ") = " + std::to_string(b.total) + " B (" + fmt_gb(b.total) +
              "; 2 slots " + fmt_gb(b2.total) + ") == the engine's allocations (slot_core.h layout + idx_scores)");
  }
  {
    const ContextBytes a = context_bytes(1048576, kDsaLayers, kKvLora), z = context_bytes(1048572, kDsaLayers, kKvLora);
    check(a.per_slot() - z.per_slot() == 4 * 17638 && a.shared() - z.shared() == 4 * 16,
          "per token: 17,638 B per slot + 16 B shared (the indexer scores)");
    // FP8 at 1M with the production default --slots 2: the second slot's buffers alone exceed what one slot leaves
    // (window 1118-0334: 38.40 GB available at ready at 131,072 with one slot, engine only)
    const double left = 38.40e9 - static_cast<double>(context_bytes(1048576, kDsaLayers, kKvLora).total -
                                                      context_bytes(131072, kDsaLayers, kKvLora).total);
    check(left - static_cast<double>(a.per_slot()) < 8e9,
          "FP8 at 1M: one slot leaves ~" + fmt_gb(static_cast<long long>(left)) + "; a second slot (" +
              fmt_gb(a.per_slot()) + " of position caches) would leave < the 8 GB floor: a 1M stack needs SLOTS=1");
  }
  {
    const ContextBytes a = context_bytes(1048576, kDsaLayers, kKvLora), z = context_bytes(1048572, kDsaLayers, kKvLora);
    check(a.total - z.total == 4 * 17654, "17,654 B per token per rank (a 4-token step adds " +
                                              std::to_string(a.total - z.total) + " B)");
    check(a.total > kInt32Max && a.latent > kInt32Max,
          "the 1M totals overflow 32 bits (all " + fmt_gb(a.total) + ", the latents " + fmt_gb(a.latent) +
              "): engine.cu computes them in size_t");
    // the largest single buffer at 1M: one layer's latent, 1 GiB -- per-layer cudaMalloc, size_t
    check(1048576LL * kKvLora * 2 == (1LL << 30), "one DSA layer's latent at 1M is 1 GiB (size_t: fine)");
  }
  {
    const ContextBytes m = context_bytes(kMaxTokensSupported, kDsaLayers, kKvLora);
    check(m.total == engine_alloc_bytes(static_cast<int>(kMaxTokensSupported)) && m.per_slot() == m.total - m.shared(),
          "context_bytes(2^24) = " + fmt_gb(m.total) + " == engine.cu's allocations (memory refuses long before)");
  }

  // ---- 2. --max-tokens validation
  {
    const int T = 32;  // the pre-check GlmSlot::max_positions(): static_cast<uint64_t>(max_tokens - 4 * kRows)
    const std::uint64_t wrapped = static_cast<std::uint64_t>(T - 4 * 16);
    check(wrapped == std::numeric_limits<std::uint64_t>::max() - 31 && !check_max_tokens(T).empty(),
          "--max-tokens 32: max_positions would wrap to 2^64 - 32 (sessions past the caches); now refused: " +
              check_max_tokens(T));
  }
  for (long long T : {128LL, 8192LL, 32768LL, 131072LL, 262144LL, 524288LL, 1048576LL, kMaxTokensSupported})
    check(check_max_tokens(T).empty() && max_positions(T) >= 64, "--max-tokens " + std::to_string(T) + " accepted (" +
                                                                    std::to_string(max_positions(T)) + " positions)");
  for (long long T : {-1LL, 0LL, 64LL, 127LL, kMaxTokensSupported + 1, kInt32Max, 1LL << 40})
    check(!check_max_tokens(T).empty(), "--max-tokens " + std::to_string(T) + " refused");
  check(kFrontMargin >= kPositionMargin, "the front's margin (80) covers the engine's (64): a front limit never "
                                         "exceeds the slot");

  // ---- 3. int32 headroom at the supported maximum (and at 1M, reported)
  {
    bool all = true;
    long long worst = 0;
    std::string worst_at;
    for (const IntExpr& e : int_expressions(kMaxTokensSupported)) {
      const bool batch_old = std::string(e.where).find("before ctx1m") != std::string::npos;
      if (batch_old) continue;
      if (e.value >= (1LL << 25)) all = false;
      if (e.value > worst) { worst = e.value; worst_at = e.where; }
    }
    check(all, "every int32 index expression < 2^25 at --max-tokens 2^24 (largest " + std::to_string(worst) + ": " +
                   worst_at + ")");
    for (const IntExpr& e : int_expressions(1048576))
      std::printf("      1M: %-92s %lld\n", e.where, e.value);
    // the batch host copies multiplied an int position count by 4: past 2^29 positions that overflowed
    const long long old_at_max = 4 * (kMaxTokensSupported - 2 * kRows - 1);
    check(old_at_max < kInt32Max, "the old batch `positions * 4` (int) at 2^24: " + std::to_string(old_at_max) +
                                      " (< 2^31; it overflowed past 536,870,911 positions -- now size_t)");
    check(4LL * 536870912 > kInt32Max, "`positions * 4` as int overflows at 536,870,912 positions (why size_t)");
  }

  // ---- 4. FP32 positions (the drafter's RoPE)
  {
    bool exact = true;
    for (long long p : {0LL, 1LL, 1048575LL, 1048576LL, 4194303LL, (1LL << 24) - 1})
      exact = exact && static_cast<long long>(static_cast<float>(p)) == p;
    const long long past = (1LL << 24) + 1;
    check(exact && static_cast<long long>(static_cast<float>(past)) != past,
          "positions < 2^24 are exact in FP32, 2^24 + 1 is not (hence the maximum)");
    // the angle float(pos) * inv_freq rounded once (FP32), theta 10000, head dim 128: worst absolute error at 1M
    double worst = 0;
    int worst_i = 0;
    const long long pos = 1048575;
    for (int i = 0; i < 64; ++i) {
      const float inv = std::exp2(-std::log2(10000.0f) * (2.0f * static_cast<float>(i) / 128.0f));
      const float a = static_cast<float>(pos) * inv;
      const double err = std::fabs(static_cast<double>(a) - static_cast<double>(pos) * static_cast<double>(inv));
      if (err > worst) { worst = err; worst_i = i; }
    }
    char s[160];
    std::snprintf(s, sizeof s, "drafter RoPE at position 1,048,575: FP32 angle rounding <= %.4f rad (frequency %d); "
                  "the reference implementations round the same way", worst, worst_i);
    check(worst < 0.07, s);
  }

  // ---- 5. --prefill-chunk
  {
    check(check_prefill_chunk(0).empty() && check_prefill_chunk(16).empty() && check_prefill_chunk(1024).empty() &&
              check_prefill_chunk(kMaxPrefillChunk).empty(),
          "--prefill-chunk 0 / 16 / 1024 / 65520 accepted");
    check(!check_prefill_chunk(8).empty() && !check_prefill_chunk(1000).empty() &&
              !check_prefill_chunk(65536).empty() && !check_prefill_chunk(1 << 20).empty(),
          "--prefill-chunk 8 / 1000 / 65536 / 2^20 refused");
    const long long g = moe_gemm_max_groups(kMaxPrefillChunk, kTopK, kExperts);
    check(kMaxPrefillChunk <= kMaxGridY && g <= kMaxGridY,
          "at C = 65520: the combine's gridDim.y " + std::to_string(kMaxPrefillChunk) + " and the GEMMs' " +
              std::to_string(g) + " <= 65535");
    check(moe_gemm_max_groups(kCmdTok, kTopK, kExperts) == 864 && 864LL * 16 * 4096 * 4 == 226492416,
          "the serving chunk (1,024): 864 groups, the 226 MB acc scratch the engine logs");
  }

  // ---- 6. the cursor protocol's command bound
  {
    const long long limit_1m = 1048576 - kFrontMargin;  // glm_front.py: a prompt shorter than --max-context - 80
    const long long need = begin_bytes_bound(limit_1m);
    check(need < kCursorCommandBytes, "a full 1M-window begin, every token a media identity token: <= " +
                                          std::to_string(need) + " B < the 16 MiB command bound");
    // a real encoding of that worst case, as glm_front.py's json.dumps(separators=(",", ":")) writes it
    std::string s = "{\"op\":\"begin\",\"request_id\":\"0123456789abcdef\",\"slot\":0,\"keep\":0,"
                    "\"keep_digest\":\"cbf29ce484222325\",\"append\":[";
    s.reserve(static_cast<size_t>(need) + 1024);
    for (long long i = 0; i < limit_1m; ++i) s += i ? ",4294967295" : "4294967295";
    s += "],\"eos_ids\":[154820,154827,154829],\"max_new_tokens\":1048495,\"rollback_points\":[";
    for (int i = 0; i < 16; ++i) s += (i ? ",10485" : "10485") + std::to_string(10 + i);
    s += "],\"schema_version\":3,\"sequence\":4294967295}\n";
    check(static_cast<long long>(s.size()) <= need,
          "the encoded worst case (" + std::to_string(s.size()) + " B) is within the bound used");
    long long fits = 0;  // the largest window whose worst-case begin fits (vocabulary-only prompts: ~7 B per token)
    for (long long lo = 1, hi = 1LL << 26; lo <= hi;) {
      const long long mid = (lo + hi) / 2;
      if (begin_bytes_bound(mid - kFrontMargin) < kCursorCommandBytes) { fits = mid; lo = mid + 1; } else { hi = mid - 1; }
    }
    check(fits >= 1048576 && fits < (1LL << 21),
          "the command bound admits worst-case windows up to " + std::to_string(fits) +
              " tokens: 1M fits, 2M would need a larger bound (or vocabulary-only prompts, ~7 B per token)");
    if (argc > 1) {  // cursor_backend_service.cpp: the constant this header mirrors
      std::ifstream f(argv[1]);
      std::stringstream ss;
      ss << f.rdbuf();
      check(ss.str().find("command_bytes = 16U << 20") != std::string::npos,
            std::string("cursor_backend_service.cpp's command_bytes is 16U << 20 (") + argv[1] + ")");
    }
  }

  // ---- 7. memory M1's entries ring
  {
    namespace er = glm53_entry_ring;
    constexpr long long kRing = er::kEntryRingRows;
    bool all = true;
    for (long long T : {131072LL, 262144LL, 524288LL, 1048576LL, kMaxTokensSupported})
      for (int S : {1, 2}) {
        const ContextBytes b = context_bytes(T, kDsaLayers, kKvLora, S, kRing);
        all = all && b.total == engine_alloc_bytes(static_cast<int>(T), S, static_cast<int>(kRing)) &&
              b.packed == static_cast<long long>(er::entry_ring_bytes(static_cast<int>(kDsaLayers), er::kEntryRingRows));
      }
    check(all, "with the ring: context_bytes == the engine's allocations (slot_core.h layout + entry_ring.h) at "
               "128K / 256K / 512K / 1M / 2^24, one and two slots");
    const ContextBytes a = context_bytes(1048576, kDsaLayers, kKvLora, 1, kRing),
                       z = context_bytes(1048572, kDsaLayers, kKvLora, 1, kRing);
    check(a.per_slot() - z.per_slot() == 4 * 11984 && a.packed == 182352 && z.packed == 182352,
          "with the ring: 11,984 B per position per slot + the fixed 182,352-B ring (key | gate | valid rows, tags, "
          "the error record)");
    // per_slot(T) = 11,984 T + 182,352 + the pool keys' spare row (11 x 256 B), for T a multiple of 4
    bool affine = true;
    for (long long T : {128LL, 131072LL, 1048576LL, kMaxTokensSupported}) {
      const ContextBytes c = context_bytes(T, kDsaLayers, kKvLora, 1, kRing);
      affine = affine && c.per_slot() == 11984 * T + 182352 + kDsaLayers * kIdxDim * 2;
    }
    check(affine, "with the ring: per slot exactly 11,984 B x T + 182,352 B + 2,816 B (the pool keys' spare row)");
    const ContextBytes t = context_bytes(1048576, kDsaLayers, kKvLora);
    check(t.per_slot() - a.per_slot() == 1048576LL * 11 * 514 - 182352 && t.packed == 1048576LL * 11 * 514,
          "the ring saves 5,928,466,352 B of one 1M slot's position-indexed buffers (5.93 GB)");
    bool same = true;
    for (long long T : {128LL, 131072LL, 1048576LL, kMaxTokensSupported}) {
      const ContextBytes x = context_bytes(T, kDsaLayers, kKvLora, 2, 0), y = context_bytes(T, kDsaLayers, kKvLora, 2);
      same = same && x.latent == y.latent && x.packed == y.packed && x.pool_keys == y.pool_keys &&
             x.outputs == y.outputs && x.idx_scores == y.idx_scores && x.slots == y.slots && x.total == y.total &&
             y.packed == kDsaLayers * T * kPacked * 2;
    }
    check(same, "entry_ring_rows 0 (the default) is today's context_bytes, field for field (the [T][257] tables)");
    char line[96];
    std::snprintf(line, sizeof line, "%.3f / %.3f GB per slot", context_bytes(131072, 11, 512, 1, kRing).per_slot() / 1e9,
                  context_bytes(1048576, 11, 512, 1, kRing).per_slot() / 1e9);
    check(std::string(line) == "1.571 / 12.566 GB per slot",
          std::string("the context-window line with the ring: ") + line + " at 131,072 / 1M (MEM-1, MEM-2)");
  }

  // ---- the memory model's per-stage table (report)
  for (long long T : stages) {
    const ContextBytes b = context_bytes(T, kDsaLayers, kKvLora);
    std::printf("      --max-tokens %8lld: latent %s, indexer cache %s, pooled keys %s, scores + outputs %s, total %s\n",
                T, fmt_gb(b.latent).c_str(), fmt_gb(b.packed).c_str(), fmt_gb(b.pool_keys).c_str(),
                fmt_gb(b.idx_scores + b.outputs).c_str(), fmt_gb(b.total).c_str());
  }
  std::printf(failures ? "ctx limits: %d FAILED\n" : "ctx limits: ALL PASS\n", failures);
  return failures ? 1 : 0;
}
