// Host logic of prefill phase 3's row-owner indexer (P3.1, MIRAGE_GLM53_IDX_OWNER=1; docs/plans/glm-prefill-phase3.md
// P3.1 and section 13): which rank runs the top-k selection of which 16-row sub-span of a prefill command, where each
// sub-span's selected tokens sit in the all-gathered c_lists buffer [world][s4][16][kw] int32, each rank's part (the
// in-place bulk-ring gather's input: idx_part_offset), the buffer's size, and the chunk state header's re-seed at the
// branch's exit.
// engine.cu (attention_chunk, alloc_chunk) calls these on every rank; tests/prefill_owner_test.cpp checks the same code
// on a CPU. Sub-span s belongs to rank s % world (cyclic: every rank owns one whenever nsub >= world, which the 64-row
// floor gives at world 4). Every quantity depends only on the command's row count C and the world, never on the rank,
// except the rank's own sub-spans and its part's offset.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace glm53_owner {

constexpr int kSub = 16;              // rows per sub-span (engine.cu kRows: attention_chunk's 16-row calls)
constexpr int kIdxMinRowsFloor = 64;  // MIRAGE_GLM53_IDX_OWNER_MIN_ROWS below this is refused at start-up

struct IdxPlan {
  bool on;   // the command engages the owner path (C >= min_rows)
  int nsub;  // ceil(C / 16) sub-spans (the last holds C - 16 (nsub - 1) rows)
  int s4;    // ceil(nsub / world): slots per rank's part, the most sub-spans any rank owns
};

inline IdxPlan idx_plan(int C, int world, int min_rows) {
  IdxPlan p{};
  p.on = C >= min_rows;
  p.nsub = (C + kSub - 1) / kSub;
  p.s4 = (p.nsub + world - 1) / world;
  return p;
}

inline int idx_owner(int s, int world) { return s % world; }

// This rank's sub-spans, in order: rank, rank + world, ... < nsub.
inline std::vector<int> idx_owned(int rank, int world, int nsub) {
  std::vector<int> v;
  for (int s = rank; s < nsub; s += world) v.push_back(s);
  return v;
}

// The first row of sub-span s's lists in c_lists: rank s % world's part, its (s / world)-th 16-row slot.
inline long long idx_lists_row(int s, int world, int s4) {
  return (static_cast<long long>(s % world) * s4 + s / world) * kSub;
}

// One rank's part of c_lists (s4 slots of 16 rows of kw int32): the in-place gather's bytes per rank. A multiple of 64.
inline std::size_t idx_part_bytes(int s4, int kw) { return static_cast<std::size_t>(s4) * kSub * kw * 4; }

// Where rank `rank`'s part starts in c_lists, in int32 elements: the in-place gather's input (c_lists + this), which
// the gather needs at output + rank x idx_part_bytes(s4, kw) bytes; s4 is the command's own (idx_plan(C, ...).s4, the
// same s4 as the part's bytes), never the largest command's. Rank `rank`'s sub-spans' lists (idx_lists_row x kw) lie
// in [this, this + idx_part_bytes / 4).
inline long long idx_part_offset(int rank, int s4, int kw) { return static_cast<long long>(rank) * s4 * kSub * kw; }

// c_lists' size for commands of up to `chunk` rows (s4 of C = chunk, the largest; every shorter command's parts fit).
inline std::size_t idx_lists_bytes(int chunk, int world, int kw) {
  return static_cast<std::size_t>(world) * idx_part_bytes(idx_plan(chunk, world, kIdxMinRowsFloor).s4, kw);
}

// MIRAGE_GLM53_IDX_OWNER_MIN_ROWS: unset or empty -> 64; otherwise decimal digits only, at least 64.
inline int idx_min_rows(const char* v) {
  if (!v || !*v) return kIdxMinRowsFloor;
  const std::string s(v);
  bool digits = s.size() <= 9;
  for (char ch : s) digits = digits && ch >= '0' && ch <= '9';
  const int n = digits ? std::atoi(s.c_str()) : -1;
  if (n < kIdxMinRowsFloor)
    throw std::runtime_error("MIRAGE_GLM53_IDX_OWNER_MIN_ROWS must be a whole number >= " +
                             std::to_string(kIdxMinRowsFloor) + " (got '" + s + "')");
  return n;
}

// The exit re-seed (every rank, after the lists' MLA): the chunk_set_state calls, as (row offset in the command, rows),
// that leave the header -- its 8 words and its 16 token words -- as today's per-sub-span loop leaves it. That loop's
// last call is the last sub-span's; chunk_set_state copies only `rows` token words, so when the last sub-span is
// partial, the token words past it hold the second-to-last sub-span's, and the re-seed writes that sub-span first.
// (The owner path's selection loop ends on each rank's own last sub-span, so without the re-seed the header differs
// between ranks and from today's.)
struct SetState {
  int off, rows;
};
inline std::vector<SetState> idx_reseed(int C) {
  const int nsub = (C + kSub - 1) / kSub, last = C - (nsub - 1) * kSub;
  std::vector<SetState> v;
  if (last < kSub && nsub >= 2) v.push_back({(nsub - 2) * kSub, kSub});
  v.push_back({(nsub - 1) * kSub, last});
  return v;
}

// Track P2: mHC Sequence Parallelism (`MIRAGE_GLM53_MHC_SP`) & Prefill Streaming Overlap (`MIRAGE_GLM53_PF_OVERLAP`)
// group-wave layout (world == 4). Every group covers <= W contiguous global rows (W a multiple of 128 so `gemm_exact`
// splits at exact 128-row CTA boundaries with zero extra weight reads and 100% bit-identical output). Within each
// group [g0, g0 + Rg), each rank owns a contiguous slice of Sg = ceil(Rg / 4) rows at global [g0 + rank*Sg, +r_valid),
// stored compactly at local offset s_off = g0 / 4 inside rank's [ceil(C / 4)] mHC buffers (`c_streams`, `c_mid`,
// `c_post*`, `c_comb*`). Handles both even (C % 4 == 0) and uneven (C % 4 != 0) row counts with exact lockstep across
// all 4 ranks and zero buffer overflow for any 1 <= C <= chunk.
constexpr int sp_pad_rows(int C) noexcept { return C > 0 ? ((C + 3) / 4) * 4 : 0; }
constexpr int sp_slice_rows_max(int C) noexcept { return C > 0 ? (C + 3) / 4 : 0; }
constexpr int sp_mhcpart_rows(int C, int gather_rows) noexcept {
  const int s_max = sp_slice_rows_max(C);
  const int g_max = gather_rows > 0 ? (gather_rows + 3) / 4 : 0;
  return s_max < g_max ? s_max : g_max;
}
constexpr int sp_group_width(int C, int gather_rows, bool overlap) noexcept {
  if (C > gather_rows) return gather_rows;
  if (overlap && C > 512 && gather_rows >= 512) return 512;
  if (overlap && C > 256 && gather_rows >= 256) return 256;
  return gather_rows;
}

struct SpGroup {
  int g0;       // global start row of this group (multiple of 128 when > 0)
  int Rg;       // valid global rows in this group (1 .. W)
  int Sg;       // rows per rank slice: ceil(Rg / 4) (>= 1, 4 * Sg >= Rg)
  int s_off;    // local row offset inside rank's compact [ceil(C / 4)] mHC buffers (g0 / 4)
  int r_start;  // global start row owned by `rank`: g0 + rank * Sg
  int r_valid;  // valid rows owned by `rank` in this group: clamp(g0 + Rg - r_start, 0, Sg)
};

inline std::vector<SpGroup> sp_groups(int C, int rank, int gather_rows, bool overlap) {
  std::vector<SpGroup> out;
  if (C <= 0 || gather_rows <= 0) return out;
  const int W = sp_group_width(C, gather_rows, overlap);
  for (int g0 = 0; g0 < C; g0 += W) {
    const int Rg = (C - g0 < W) ? (C - g0) : W;
    const int Sg = (Rg + 3) / 4;
    const int r_start = g0 + rank * Sg;
    int r_valid = g0 + Rg - r_start;
    if (r_valid < 0) r_valid = 0;
    if (r_valid > Sg) r_valid = Sg;
    out.push_back({g0, Rg, Sg, g0 / 4, r_start, r_valid});
  }
  return out;
}

}  // namespace glm53_owner
