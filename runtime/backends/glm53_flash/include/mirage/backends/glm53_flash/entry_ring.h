// Memory M1 (docs/plans/glm-memory.md section 2; MIRAGE_GLM53_IDX_RING=1, default off): a slot keeps the indexer
// entries (key 128 | gate 128 | valid 1, BF16: step.cu indexer_entry's rows) of the last kEntryRingRows positions of
// each DSA layer in a ring -- position q in row q & (rows - 1), every row tagged with its position -- instead of the
// [T][257] table (514 B per position per layer). Their only reader is the pool key of the pool the newest token
// completes (step.cu pool_key_step): the 4 rows of that pool, at most 3 rows behind a launch's first row. The ring
// holds them while
//   - each entry launch over rows [p, p + R) is followed by its pool-key launch over the same rows before any other
//     entry launch of that layer and slot (glm-memory.md section 2.12; engine.cu index_entries makes both), and
//   - every rewind carries the ring (the serving snapshots and the batch prefix copies: entry_ring_copy_bytes).
// The pool-key kernel compares the 4 rows' tags with their positions and records the first mismatch in the slot's
// error record {flag, layer, expected position, found tag} (atomicCAS on the flag); the host fails closed on it
// (glm-memory.md section 2.6). The tag check is integer-only, off the pool key's FP chain.
//
// One allocation per slot for every DSA layer: the entries [n_dsa][rows][257] BF16 (layer l at l x rows x 514 B), the
// tags [n_dsa][rows] int32, then the error record int32[4]. A copy of the ring (a snapshot entry, a prefix copy) is
// the first entry_ring_copy_bytes: entries and tags; the error record is not state. slot_core.h's layout (with
// Dims::entry_ring) and ctx_limits.h's context_bytes (with entry_ring_rows) count the same bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace glm53_entry_ring {

constexpr int kEntryRingRows = 32;  // engine.cu: >= kRows + 3 and >= the joint bank's 8 rows + 3 (static_asserts)
constexpr int kRowElems = 257;      // key 128 | gate 128 | valid 1 (BF16)
constexpr int kMaxLaunchRows = 16;  // rows of one launch (engine.cu kRows)
constexpr int kErrWords = 4;        // the error record: flag, layer, expected position, found tag

// Whether a launch of `rows` rows on a ring of `ring_rows` rows is accepted: 1 <= rows <= 16, a power of two >= 4
// rows, and rows + 3 <= ring_rows (a launch's pool reads reach 3 rows behind its first row: the 4 rows a pool
// reads must not share a ring row with the launch's own). The host entry points refuse anything else.
constexpr bool launch_ok(int rows, int ring_rows) {
  return rows >= 1 && rows <= kMaxLaunchRows && ring_rows >= 4 && (ring_rows & (ring_rows - 1)) == 0 &&
         rows + 3 <= ring_rows;
}
// Bytes of one DSA layer's ring rows; where the tags start; a ring copy (entries + tags); the whole allocation.
constexpr std::size_t layer_bytes(int ring_rows) { return static_cast<std::size_t>(ring_rows) * kRowElems * 2; }
constexpr std::size_t tags_offset(int n_dsa, int ring_rows) {
  return static_cast<std::size_t>(n_dsa) * layer_bytes(ring_rows);
}
constexpr std::size_t entry_ring_copy_bytes(int n_dsa, int ring_rows) {
  return tags_offset(n_dsa, ring_rows) + static_cast<std::size_t>(n_dsa) * ring_rows * 4;
}
constexpr std::size_t entry_ring_bytes(int n_dsa, int ring_rows) {
  return entry_ring_copy_bytes(n_dsa, ring_rows) + kErrWords * 4;
}
static_assert(entry_ring_bytes(11, kEntryRingRows) == 182352 && entry_ring_copy_bytes(11, kEntryRingRows) == 182336,
              "glm-memory.md section 2.2: 182,352 B per slot, 182,336 B per copy");
static_assert(tags_offset(11, kEntryRingRows) % 16 == 0 && entry_ring_copy_bytes(11, kEntryRingRows) % 16 == 0,
              "the tags and the error record start 16-byte aligned");

// MIRAGE_GLM53_IDX_RING_TRIP (test-only, serving only, host-only: no device state; glm-memory.md sections 11.1 and
// 11.5): the ring check of rank 0 that reports a synthetic error. Rank 0 checks a slot's record after a prefill that
// returns a token (a request's first check: nothing of it emitted yet), after each verify, after each bank of a joint
// step, and for each slot not lost at an idle period's first kOpNop (the start-up's first heartbeat included: main's
// per-slot kOpReset opens an idle period). The forms:
//   "n"          the n-th check of any class (as registered; which request that is depends on the idle periods, so on
//                the client's timing);
//   "<class>:n"  the n-th check of that class only: prefill, verify, joint or idle (review fix, 2026-11-29). prefill:n
//                is the n-th request's first check whatever the timing; idle:n counts each slot's idle check in slot
//                order (the start-up's are idle:1 .. idle:<slots>).
// n is 1 .. 10^12. Anything else is refused (std::invalid_argument).
enum class Check : int { any = 0, prefill = 1, verify = 2, joint = 3, idle = 4 };
constexpr int kCheckClasses = 5;
inline const char* check_name(Check c) {
  constexpr const char* kNames[kCheckClasses] = {"ring", "prefill", "verify", "joint", "idle"};
  return kNames[static_cast<int>(c)];
}
struct Trip {
  Check cls = Check::any;
  long long n = 0;                       // 0: off
  std::uint64_t seen[kCheckClasses] = {};  // the checks so far: [0] every class, [c] class c
  bool on() const { return n > 0; }
  // One check of class c (never Check::any): true iff it is the check the switch names.
  bool count(Check c) {
    ++seen[0];
    ++seen[static_cast<int>(c)];
    return n > 0 && (cls == Check::any || cls == c) &&
           seen[static_cast<int>(cls)] == static_cast<std::uint64_t>(n);
  }
  std::string text() const {  // "prefill check 2", "ring check 5"
    return std::string(check_name(cls)) + " check " + std::to_string(n);
  }
};
inline Trip parse_trip(const char* v) {
  const auto bad = [&]() {
    return std::invalid_argument(std::string("MIRAGE_GLM53_IDX_RING_TRIP must be n or <class>:n (class prefill, "
                                             "verify, joint or idle; n 1 .. 10^12), not '") + v + "'");
  };
  Trip t;
  const char* num = v;
  if (const char* colon = std::strchr(v, ':')) {
    const std::string name(v, static_cast<std::size_t>(colon - v));
    bool known = false;
    for (int c = 1; c < kCheckClasses; ++c)
      if (name == check_name(static_cast<Check>(c))) { t.cls = static_cast<Check>(c); known = true; }
    if (!known) throw bad();
    num = colon + 1;
  }
  const std::size_t len = std::strlen(num);
  if (len == 0 || len > 13 || std::strspn(num, "0123456789") != len) throw bad();
  t.n = std::strtoll(num, nullptr, 10);
  if (t.n < 1 || t.n > 1000000000000LL) throw bad();
  return t;
}

}  // namespace glm53_entry_ring

// The kernels (cuda/entry_ring.cu). Host-only users of the sizes above (the CPU tests) need no CUDA headers.
#if defined(__CUDACC__) || __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>

extern "C" {
// step.cu indexer_entry on a ring: rows r = 0 .. rows - 1 at positions q = state[1] + r; ring row q & (ring_rows - 1)
// = key[r] | gate[r] | 1.0 (the table row's 257 values), tags[q & (ring_rows - 1)] = q. One launch, step.cu's grid
// (rows CTAs of 128 threads). cudaErrorInvalidValue, nothing launched, unless launch_ok(rows, ring_rows).
cudaError_t mirage_glm53_indexer_entry_ring_rows(const void* key, const void* gate, int rows, const int* state,
                                                 void* ring, int* tags, int ring_rows, cudaStream_t s);
// step.cu pool_key_step on a ring: for every row r whose position state[1] + r completes pool p (tokens % 4 == 0),
// pool_keys[p] from ring rows (4 p .. 4 p + 3) & (ring_rows - 1) with pool_key_step's loads and FP chain (the same
// bytes); the 4 rows' tags must equal their positions, else the first mismatch sets err = {1, layer, position, tag}
// (atomicCAS on err[0]; a set record is kept). One launch, step.cu's grid (rows CTAs of 32 threads).
// cudaErrorInvalidValue, nothing launched, unless launch_ok(rows, ring_rows).
cudaError_t mirage_glm53_pool_key_ring_rows(const void* ring, const void* ape, int rows, const int* state,
                                            void* pool_keys, const int* tags, int ring_rows, int* err, int layer,
                                            cudaStream_t s);
}
#endif
