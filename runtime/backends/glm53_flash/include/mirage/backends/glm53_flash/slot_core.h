// Host logic of the multi-slot GLM engine (roadmap #3 phase 0, concurrency design §3.1, §4.1, §4.4): which TP commands
// carry a slot, the command header's slot word, the snapshot pool every slot shares, and the per-slot device buffer
// sizes. engine.cu calls these on every rank; tests/slot_core_test.cpp checks the same code on a CPU (the pool against a
// verbatim copy of the single-slot rule it replaces, so `--slots 1` takes the same snapshot entries as before).
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace glm53_slots {

// ------------------------------------------------------------------------------------------------ command header
// A TP command (engine.cu kCmdHead + kCmdTok words, all-gathered from rank 0): c[0] op, c[1] a, c[2] b, c[3] n (payload
// words), c[4] the slot of a per-slot op (0 for an engine-wide op), c[5 .. 7] zero. With one slot every header is the
// one the single-slot engine sent (its c[4 .. 7] were zero).
constexpr int kHeadWords = 8;
constexpr int kSlotWord = 4;
constexpr int kMaxSlots = 8;     // the cursor protocol's max_active (cursor_backend_service.cpp)
constexpr std::int32_t kNoSlot = -1;  // Serving::issue: an engine-wide op

enum class Scope { invalid, engine, slot, joint };
// The op codes are engine.cu's enum; static_asserts there tie every op to this table. Per slot: reset 1, prefill 2,
// draft0 3, verify 4, truncate 5, snapshot 7, restore 8, set sampling 10, M7b candidate-exchange sampled verify 11,
// full-logits sampled verify 12, external-draft / suffix-lookup verify without drafter 15. Engine-wide: quit 6, the
// idle heartbeat 9, media rows 13. Joint (roadmap #3 phase 1): the joint verify 14, whose slots are its payload's banks
// (joint_core.h); like an engine-wide op it carries no slot word and binds no slot.
constexpr Scope scope(std::int32_t op) {
  switch (op) {
    case 1: case 2: case 3: case 4: case 5: case 7: case 8: case 10: case 11: case 12: case 15:
      return Scope::slot;
    case 6: case 9: case 13:
      return Scope::engine;
    case 14:
      return Scope::joint;
    default:
      return Scope::invalid;
  }
}

// Rank 0: the header of one command. `slot` is the sequence a per-slot op works on (0 .. slots - 1), kNoSlot for an
// engine-wide op; anything else is a programming error (std::logic_error before any word reaches another rank).
inline void fill_header(std::int32_t* c, std::int32_t op, std::int32_t a, std::int32_t b, std::int32_t n,
                        std::int32_t slot, int slots) {
  const Scope sc = scope(op);
  if (sc == Scope::invalid) throw std::logic_error("serving: no such op " + std::to_string(op));
  if (sc == Scope::slot && (slot < 0 || slot >= slots))
    throw std::logic_error("serving: op " + std::to_string(op) + " needs a slot in [0, " + std::to_string(slots) +
                           "), got " + std::to_string(slot));
  if ((sc == Scope::engine || sc == Scope::joint) && slot != kNoSlot)
    throw std::logic_error("serving: engine-wide op " + std::to_string(op) + " issued for slot " + std::to_string(slot));
  c[0] = op;
  c[1] = a;
  c[2] = b;
  c[3] = n;
  c[kSlotWord] = sc == Scope::slot ? slot : 0;
  for (int i = kSlotWord + 1; i < kHeadWords; ++i) c[i] = 0;
}

// Every rank, before it runs a command: the slot to bind, or -1 for an engine-wide op. An unknown op, a slot outside
// [0, slots), an engine-wide op with a slot word, or a reserved word set throws std::runtime_error: the fail-closed
// "bad command" path (nothing of the command runs; a follower exits, as for any bad command).
inline int command_slot(const std::int32_t* c, int slots) {
  const Scope sc = scope(c[0]);
  if (sc == Scope::invalid) throw std::runtime_error("serving: bad command " + std::to_string(c[0]));
  for (int i = kSlotWord + 1; i < kHeadWords; ++i)
    if (c[i] != 0) throw std::runtime_error("serving: bad command header (word " + std::to_string(i) + " set)");
  if (sc == Scope::engine || sc == Scope::joint) {  // a joint op's slots: its banks (joint_core.h check_joint)
    if (c[kSlotWord] != 0)
      throw std::runtime_error("serving: bad command: engine-wide op " + std::to_string(c[0]) + " with slot word " +
                               std::to_string(c[kSlotWord]));
    return -1;
  }
  if (c[kSlotWord] < 0 || c[kSlotWord] >= slots)
    throw std::runtime_error("serving: bad command slot " + std::to_string(c[kSlotWord]) + " (" +
                             std::to_string(slots) + " slots)");
  return c[kSlotWord];
}

// ------------------------------------------------------------------------------------------------ snapshot pool
// K entries of device memory (Serving::snap), each holding one slot's KDA conv / recurrent states and drafter ring
// at one history length, taken right after a prefill command (nothing pending). An entry restores only into its owner:
// the owner's position-indexed caches (MLA latents, indexer keys) still hold the prefix. Bookkeeping lives on rank 0
// (GlmSlot); the device only sees entry numbers in kOpSnapshot / kOpRestore.
//
// Two selectable policies:
//   - SnapPolicy::legacy (default / rollback baseline): single shared pool of max(8, 4 * slots) entries with LRU
//     eviction keeping shared-prefix points within half of the pool and half of their owner's share. With one slot
//     this matches the original single-slot GlmSlot rule entry for entry.
//   - SnapPolicy::tiered: strict per-slot partition of (roots + marks + tips) entries (default 2 + 6 + 2 = 10/slot,
//     20 total for 2 slots) so one slot can never evict another slot's checkpoints. The earliest `roots_per_slot`
//     shared-prefix points stay pinned in the Root tier; subsequent shared points (e.g. image ends) and long-prefill
//     stride points live in the Mark tier thinned by minimum neighbor span; the latest `tips_per_slot` turn ends live
//     in the Tip tier, with zero-copy in-place Tip -> Mark promotion when an aging tip clears `mark_stride`.
enum class SnapPolicy : std::uint8_t {
  legacy = 0,
  tiered = 1,
};

enum class SnapTier : std::uint8_t {
  tip = 0,
  mark = 1,
  root = 2,
};

struct SnapConfig {
  SnapPolicy policy = SnapPolicy::legacy;
  int roots_per_slot = 2;
  int marks_per_slot = 6;
  int tips_per_slot = 2;
  std::int64_t mark_stride = 32768;

  constexpr int entries_per_slot() const { return roots_per_slot + marks_per_slot + tips_per_slot; }
};

inline SnapPolicy parse_snap_policy(const char* v) {
  if (!v || !*v || std::strcmp(v, "legacy") == 0) return SnapPolicy::legacy;
  if (std::strcmp(v, "tiered") == 0) return SnapPolicy::tiered;
  throw std::invalid_argument(std::string("MIRAGE_GLM53_SNAP_POLICY must be legacy or tiered, got '") + v + "'");
}

inline std::int64_t parse_snap_stride(const char* v) {
  if (!v || !*v) return 32768;
  std::size_t idx = 0;
  long long n = -1;
  try {
    n = std::stoll(v, &idx, 10);
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string("MIRAGE_GLM53_SNAP_STRIDE must be a non-negative integer, got '") + v + "'");
  }
  if (idx != std::strlen(v) || (n != 0 && (n < 4096 || n > 1048576)))
    throw std::invalid_argument(std::string("MIRAGE_GLM53_SNAP_STRIDE must be 0 or in [4096, 1048576], got '") + v + "'");
  return static_cast<std::int64_t>(n);
}

// The pool size: legacy = max(8, 4 * slots); tiered = entries_per_slot * slots (default 10 * slots -> 20 for 2 slots).
constexpr int pool_entries(int slots) { return std::max(8, 4 * slots); }
constexpr int pool_entries(int slots, const SnapConfig& cfg) {
  return cfg.policy == SnapPolicy::tiered ? cfg.entries_per_slot() * slots : pool_entries(slots);
}

class SnapPool {
 public:
  struct Entry {
    int owner = -1;                 // the slot whose state the entry holds (meaningful while pos >= 0)
    std::int64_t pos = -1;          // the history length it holds; -1: free
    std::uint64_t used = 0;         // LRU stamp
    bool shared = false;            // legacy: shared-prefix flag; tiered: true iff tier == root
    SnapTier tier = SnapTier::tip;  // tiered: root / mark / tip
  };
  struct Take {
    int entry = -1;                 // target physical entry (-1: skip snapshot, no copy)
    bool copy = false;              // false: already resident (refresh) or skipped (entry < 0)
    int promote_entry = -1;         // tiered: existing Tip entry promoted in-place to Mark (zero GPU copy)
    SnapTier target_tier = SnapTier::tip;
  };

  SnapPool(int entries, int slots, const SnapConfig& cfg = SnapConfig{})
      : e_(static_cast<std::size_t>(entries)), slots_(slots), cfg_(cfg) {
    if (entries < 1 || slots < 1) throw std::invalid_argument("snapshot pool: entries and slots must be positive");
    if (cfg_.policy == SnapPolicy::tiered) {
      if (cfg_.roots_per_slot < 1 || cfg_.marks_per_slot < 0 || cfg_.tips_per_slot < 1 || cfg_.mark_stride < 0)
        throw std::invalid_argument("snapshot pool: invalid tiered quotas or stride");
      if (entries != slots_ * cfg_.entries_per_slot())
        throw std::invalid_argument("snapshot pool: tiered pool requires entries == slots * (roots + marks + tips)");
    }
  }
  int size() const { return static_cast<int>(e_.size()); }
  int slots() const { return slots_; }
  SnapPolicy policy() const { return cfg_.policy; }
  const SnapConfig& config() const { return cfg_; }
  const Entry& entry(int i) const { return e_.at(static_cast<std::size_t>(i)); }

  // The entry for a snapshot of `owner` at `pos` and whether the device copy is needed. Changes nothing: the caller
  // issues the copy (after release() of a reused entry) and then commit()s.
  Take plan(int owner, std::int64_t pos, bool shared) const {
    return plan(owner, pos, shared ? SnapTier::root : SnapTier::tip);
  }
  Take plan(int owner, std::int64_t pos, SnapTier requested) const {
    check_owner(owner);
    if (pos < 0) throw std::logic_error("snapshot pool: a negative position");
    if (cfg_.policy == SnapPolicy::legacy) return plan_legacy(owner, pos, requested == SnapTier::root);
    return plan_tiered(owner, pos, requested);
  }
  // Before the device copy into a planned entry: whatever it held is gone, so a copy that fails half way leaves the
  // entry free rather than claimed by its previous owner (who may be another slot).
  void release(int i) { e_.at(static_cast<std::size_t>(i)).pos = -1; }
  void commit(const Take& t, int owner, std::int64_t pos, bool shared) {
    commit(t, owner, pos, shared ? SnapTier::root : SnapTier::tip);
  }
  void commit(const Take& t, int owner, std::int64_t pos, SnapTier requested) {
    check_owner(owner);
    if (t.entry < 0) {
      if (t.copy) throw std::logic_error("snapshot pool: copy requested without a target entry");
      return;
    }
    if (cfg_.policy == SnapPolicy::legacy) {
      const bool shared = requested == SnapTier::root;
      Entry& x = e_.at(static_cast<std::size_t>(t.entry));
      if (!t.copy) {
        if (x.pos != pos || x.owner != owner) throw std::logic_error("snapshot pool: refresh of another entry");
        x.used = ++clock_;
        x.shared = x.shared || shared;
        x.tier = x.shared ? SnapTier::root : SnapTier::tip;
        return;
      }
      x.owner = owner;
      x.pos = pos;
      x.used = ++clock_;
      x.shared = shared;
      x.tier = shared ? SnapTier::root : SnapTier::tip;
      return;
    }
    const int begin = owner * cfg_.entries_per_slot();
    const int end = begin + cfg_.entries_per_slot();
    if (t.entry < begin || t.entry >= end)
      throw std::logic_error("snapshot pool: tiered entry outside owner's partition");
    Entry& x = e_.at(static_cast<std::size_t>(t.entry));
    if (!t.copy) {
      if (x.pos != pos || x.owner != owner) throw std::logic_error("snapshot pool: refresh of another entry");
      x.used = ++clock_;
      x.tier = t.target_tier;
      x.shared = (t.target_tier == SnapTier::root);
      return;
    }
    if (t.promote_entry >= 0) {
      if (t.promote_entry < begin || t.promote_entry >= end || t.promote_entry == t.entry)
        throw std::logic_error("snapshot pool: invalid tiered promotion entry");
      Entry& p = e_.at(static_cast<std::size_t>(t.promote_entry));
      if (p.owner != owner || p.pos < 0 || p.tier != SnapTier::tip)
        throw std::logic_error("snapshot pool: promoted entry is not a live tip of this slot");
      p.tier = SnapTier::mark;
      p.shared = false;
      p.used = ++clock_;
    }
    x.owner = owner;
    x.pos = pos;
    x.used = ++clock_;
    x.tier = t.target_tier;
    x.shared = (t.target_tier == SnapTier::root);
  }
  // Tiered mode: whether an intermediate prefill chunk ending at `pos` should record a sparse Mark snapshot.
  bool should_mark_chunk(int owner, std::int64_t pos) const {
    check_owner(owner);
    if (cfg_.policy != SnapPolicy::tiered || cfg_.marks_per_slot <= 0 || cfg_.mark_stride <= 0 || pos <= 0)
      return false;
    const int begin = owner * cfg_.entries_per_slot();
    const int end = begin + cfg_.entries_per_slot();
    std::int64_t last_anchor = 0;
    for (int i = begin; i < end; ++i) {
      const Entry& x = e_[static_cast<std::size_t>(i)];
      if (x.pos < 0 || x.owner != owner) continue;
      if (x.pos == pos) return false;
      if ((x.tier == SnapTier::root || x.tier == SnapTier::mark) && x.pos > last_anchor) last_anchor = x.pos;
    }
    return pos >= last_anchor + cfg_.mark_stride;
  }
  // The owner's latest entry at or below pos (-1: none); the session replays history[entry, pos) after a restore.
  int best(int owner, std::int64_t pos) const {
    check_owner(owner);
    const int begin = cfg_.policy == SnapPolicy::tiered ? owner * cfg_.entries_per_slot() : 0;
    const int end = cfg_.policy == SnapPolicy::tiered ? begin + cfg_.entries_per_slot() : size();
    int b = -1;
    for (int i = begin; i < end; ++i)
      if (e_[i].owner == owner && e_[i].pos >= 0 && e_[i].pos <= pos && (b < 0 || e_[i].pos > e_[b].pos)) b = i;
    return b;
  }
  void touch(int i) { e_.at(static_cast<std::size_t>(i)).used = ++clock_; }
  // The owner's history is about to hold other tokens past n: its entries past n are stale.
  void drop_after(int owner, std::int64_t n) {
    check_owner(owner);
    const int begin = cfg_.policy == SnapPolicy::tiered ? owner * cfg_.entries_per_slot() : 0;
    const int end = cfg_.policy == SnapPolicy::tiered ? begin + cfg_.entries_per_slot() : size();
    for (int i = begin; i < end; ++i)
      if (e_[i].owner == owner && e_[i].pos > n) e_[i].pos = -1;
  }
  // The owner's device state went back to position 0 (kOpReset): none of its entries can be restored any more.
  void forget(int owner) {
    check_owner(owner);
    const int begin = cfg_.policy == SnapPolicy::tiered ? owner * cfg_.entries_per_slot() : 0;
    const int end = cfg_.policy == SnapPolicy::tiered ? begin + cfg_.entries_per_slot() : size();
    for (int i = begin; i < end; ++i)
      if (e_[i].owner == owner) e_[i].pos = -1;
  }
  int count(int owner) const {
    check_owner(owner);
    int n = 0;
    for (const Entry& x : e_) n += x.pos >= 0 && x.owner == owner;
    return n;
  }
  int count(int owner, SnapTier tier) const {
    check_owner(owner);
    int n = 0;
    for (const Entry& x : e_) n += x.pos >= 0 && x.owner == owner && x.tier == tier;
    return n;
  }

 private:
  void check_owner(int owner) const {
    if (owner < 0 || owner >= slots_) throw std::logic_error("snapshot pool: no slot " + std::to_string(owner));
  }

  Take plan_legacy(int owner, std::int64_t pos, bool shared) const {
    const int k = size();
    for (int i = 0; i < k; ++i)
      if (e_[i].pos == pos && e_[i].owner == owner)
        return {i, false, -1, (e_[i].shared || shared) ? SnapTier::root : SnapTier::tip};
    int slot = -1, n_shared = 0;
    std::vector<int> per(static_cast<std::size_t>(slots_), 0);
    for (int i = 0; i < k; ++i) {
      if (e_[i].pos < 0 && slot < 0) slot = i;
      if (e_[i].pos >= 0 && e_[i].shared) {
        ++n_shared;
        ++per[static_cast<std::size_t>(e_[i].owner)];
      }
    }
    const int share = std::max(1, k / slots_);
    for (int pass = 0; slot < 0 && pass < 2; ++pass)
      for (int i = 0; i < k; ++i) {
        const bool may_go = pass == 1 || !e_[i].shared || n_shared > k / 2 ||
                            per[static_cast<std::size_t>(e_[i].owner)] > share / 2;
        if (may_go && (slot < 0 || e_[i].used < e_[slot].used)) slot = i;
      }
    return {slot, true, -1, shared ? SnapTier::root : SnapTier::tip};
  }

  // Pick the interior Mark whose removal leaves the smallest combined neighbor span (hi - lo), never evicting
  // the rightmost Mark when more than one exists. Returns the physical entry index of the victim, or -1 if the
  // incoming candidate itself (entry_idx == -1) is strictly the tightest interior point.
  int pick_mark_victim(int owner, std::int64_t cand_pos, int cand_idx, std::int64_t tip_bound) const {
    const int begin = owner * cfg_.entries_per_slot();
    const int end = begin + cfg_.entries_per_slot();
    std::vector<std::int64_t> roots;
    std::vector<std::pair<std::int64_t, int>> marks;
    for (int i = begin; i < end; ++i) {
      const Entry& x = e_[static_cast<std::size_t>(i)];
      if (x.pos < 0 || x.owner != owner) continue;
      if (x.tier == SnapTier::root) roots.push_back(x.pos);
      else if (x.tier == SnapTier::mark) marks.emplace_back(x.pos, i);
    }
    marks.emplace_back(cand_pos, cand_idx);
    std::sort(roots.begin(), roots.end());
    std::sort(marks.begin(), marks.end(), [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    });
    std::int64_t best_gap = INT64_MAX;
    int victim = marks.front().second;
    for (std::size_t i = 0; i < marks.size(); ++i) {
      if (i + 1 == marks.size() && marks.size() > 1) break;  // keep the newest interior mark
      const std::int64_t p = marks[i].first;
      std::int64_t lo = i == 0 ? 0 : marks[i - 1].first;
      for (const std::int64_t r : roots)
        if (r < p && r > lo) lo = r;
      std::int64_t hi = (i + 1 == marks.size()) ? std::max(tip_bound, p) : marks[i + 1].first;
      for (const std::int64_t r : roots)
        if (r > p && r < hi) hi = r;
      const std::int64_t gap = hi - lo;
      if (gap < best_gap) {
        best_gap = gap;
        victim = marks[i].second;
      }
    }
    return victim;
  }

  Take plan_tiered(int owner, std::int64_t pos, SnapTier requested) const {
    const int begin = owner * cfg_.entries_per_slot();
    const int end = begin + cfg_.entries_per_slot();
    int free_idx = -1;
    int n_roots = 0, n_marks = 0, n_tips = 0;
    std::int64_t last_root = 0, last_mark = 0;
    int oldest_tip = -1;
    for (int i = begin; i < end; ++i) {
      const Entry& x = e_[static_cast<std::size_t>(i)];
      if (x.pos < 0) {
        if (free_idx < 0) free_idx = i;
        continue;
      }
      if (x.owner != owner) throw std::logic_error("snapshot pool: foreign owner inside tiered partition");
      if (x.tier == SnapTier::root) {
        ++n_roots;
        if (x.pos > last_root) last_root = x.pos;
      } else if (x.tier == SnapTier::mark) {
        ++n_marks;
        if (x.pos > last_mark) last_mark = x.pos;
      } else {
        ++n_tips;
        if (oldest_tip < 0 || x.pos < e_[static_cast<std::size_t>(oldest_tip)].pos ||
            (x.pos == e_[static_cast<std::size_t>(oldest_tip)].pos &&
             x.used < e_[static_cast<std::size_t>(oldest_tip)].used))
          oldest_tip = i;
      }
    }
    // 1. Refresh existing snapshot at `pos` with zero GPU copy.
    for (int i = begin; i < end; ++i) {
      const Entry& x = e_[static_cast<std::size_t>(i)];
      if (x.pos == pos && x.owner == owner) {
        SnapTier target = x.tier;
        if (requested == SnapTier::root && x.tier != SnapTier::root && n_roots < cfg_.roots_per_slot)
          target = SnapTier::root;
        return {i, false, -1, target};
      }
    }
    // 2. Classify into Root (only up to roots_per_slot), Mark, or Tip.
    SnapTier eff = requested;
    if (eff == SnapTier::root && n_roots >= cfg_.roots_per_slot)
      eff = cfg_.marks_per_slot > 0 ? SnapTier::mark : SnapTier::tip;
    if (eff == SnapTier::mark && cfg_.marks_per_slot <= 0) eff = SnapTier::tip;

    if (eff == SnapTier::root) {
      if (free_idx < 0) throw std::logic_error("snapshot pool: tiered root partition unexpectedly full");
      return {free_idx, true, -1, SnapTier::root};
    }
    if (eff == SnapTier::mark) {
      if (n_marks < cfg_.marks_per_slot) {
        if (free_idx < 0) throw std::logic_error("snapshot pool: tiered mark partition unexpectedly full");
        return {free_idx, true, -1, SnapTier::mark};
      }
      const int victim = pick_mark_victim(owner, pos, -1, pos + 4096);
      if (victim < 0) return {-1, false, -1, SnapTier::mark};
      return {victim, true, -1, SnapTier::mark};
    }
    // eff == SnapTier::tip
    if (n_tips < cfg_.tips_per_slot) {
      if (free_idx < 0) throw std::logic_error("snapshot pool: tiered tip partition unexpectedly full");
      return {free_idx, true, -1, SnapTier::tip};
    }
    // Promote the oldest Tip in-place to Mark (zero GPU copy) if it clears mark_stride past the latest anchor.
    const std::int64_t anchor = std::max(last_root, last_mark);
    const std::int64_t oldest_pos = e_[static_cast<std::size_t>(oldest_tip)].pos;
    if (cfg_.marks_per_slot > 0 && cfg_.mark_stride > 0 && oldest_pos >= anchor + cfg_.mark_stride) {
      if (n_marks < cfg_.marks_per_slot) {
        if (free_idx < 0) throw std::logic_error("snapshot pool: tiered promote partition unexpectedly full");
        return {free_idx, true, oldest_tip, SnapTier::tip};
      }
      const int victim = pick_mark_victim(owner, oldest_pos, oldest_tip, std::max(pos, oldest_pos));
      if (victim >= 0 && victim != oldest_tip) return {victim, true, oldest_tip, SnapTier::tip};
    }
    return {oldest_tip, true, -1, SnapTier::tip};
  }

  std::vector<Entry> e_;
  int slots_;
  SnapConfig cfg_;
  std::uint64_t clock_ = 0;
};

// ------------------------------------------------------------------------------------------------ per-slot sizes
// The per-sequence device buffers of one slot, in bytes (engine.cu Engine::alloc_slots allocates exactly these; the
// single-slot engine allocated the same sizes in load / alloc / load_draft / alloc_sampling).
// entry_ring (memory M1, MIRAGE_GLM53_IDX_RING=1, docs/plans/glm-memory.md §2; entry_ring.h): the indexer entries in a
// ring of entry_ring rows per DSA layer instead of the [T][257] table -- packed = entry_ring x 257 BF16 per layer, then
// every layer's position tags (entry_ring int32 each) and one 16-B error record per slot (one allocation: entry_ring.h
// entry_ring_bytes); a snapshot entry also carries every layer's ring rows and tags. 0 (the default): today's sizes,
// field for field. Otherwise a power of two >= rows + 3 (a pool-key read reaches 3 rows behind a step's first row).
struct Dims {
  int kh = 16, kd = 128, kv_lora = 512, n_kda = 34, n_dsa = 11, rows = 16;
  long long max_tokens = 8192;
  int ring_layers = 0, ring_slots = 4096, ring_kh = 2;  // ring_layers 0: no drafter
  std::size_t sampler_bytes = 0;                         // sizeof(SamplerParams): the per-slot sampling template
  int entry_ring = 0;                                    // M1: indexer-entry ring rows per DSA layer; 0: the table
};
struct Layout {
  std::size_t state = 0, n_pend = 0, vlimit = 0, vstats = 0;  // the step header, the pending count, cutoff, stats
  std::size_t conv = 0, rec = 0;                              // per KDA layer
  std::size_t latent = 0, packed = 0, pool_keys = 0;          // per DSA layer
  std::size_t kda_raw = 0, kda_f = 0, kda_b = 0;              // every KDA layer's pending + new rows
  std::size_t ring = 0;                                       // the drafter's K ring (and as much again for V)
  std::size_t outs = 0;                                       // out_argmax, out_lp, out_forced, teacher (each)
  std::size_t smp_tmpl = 0;
  std::size_t ering_tags = 0, ering_err = 0;                  // M1: per DSA layer the ring's tags; per slot the record
  int n_kda = 0, n_dsa = 0;
  int entry_ring = 0;                                         // M1: the ring rows (0: the [T][257] table)

  std::size_t kda_live() const { return static_cast<std::size_t>(n_kda) * (conv + rec); }
  std::size_t dsa() const { return static_cast<std::size_t>(n_dsa) * (latent + packed + pool_keys); }
  std::size_t rows() const { return kda_raw + kda_f + kda_b; }
  std::size_t total() const {
    return state + n_pend + vlimit + vstats + kda_live() + dsa() + rows() + 2 * ring + 4 * outs + smp_tmpl +
           static_cast<std::size_t>(n_dsa) * ering_tags + ering_err;
  }
  // One snapshot entry (Serving::snap_bytes): every KDA layer's conv + recurrent state and both drafter rings; with
  // M1's ring also every DSA layer's ring rows and tags (the error record is not state).
  std::size_t snapshot() const {
    return kda_live() + 2 * ring + (entry_ring ? static_cast<std::size_t>(n_dsa) * (packed + ering_tags) : 0);
  }
};
inline Layout layout(const Dims& d) {
  if (d.entry_ring != 0 && (d.entry_ring < d.rows + 3 || (d.entry_ring & (d.entry_ring - 1)) != 0))
    throw std::invalid_argument("slot layout: the indexer-entry ring needs a power of two >= rows + 3 rows, got " +
                                std::to_string(d.entry_ring));
  Layout l;
  const std::size_t n = static_cast<std::size_t>(d.kh) * d.kd, R = static_cast<std::size_t>(d.rows);
  const std::size_t T = static_cast<std::size_t>(d.max_tokens);
  l.n_kda = d.n_kda;
  l.n_dsa = d.n_dsa;
  l.state = 32 * 4;
  l.n_pend = 4;
  l.vlimit = 4;
  l.vstats = 16;
  l.conv = 3 * n * 4 * 2;
  l.rec = static_cast<std::size_t>(d.kh) * d.kd * d.kd * 4;
  l.latent = T * static_cast<std::size_t>(d.kv_lora) * 2;
  l.packed = (d.entry_ring ? static_cast<std::size_t>(d.entry_ring) : T) * 257 * 2;
  l.ering_tags = static_cast<std::size_t>(d.entry_ring) * 4;
  l.ering_err = d.entry_ring ? 16 : 0;
  l.entry_ring = d.entry_ring;
  l.pool_keys = (T / 4 + 1) * 128 * 2;
  l.kda_raw = static_cast<std::size_t>(d.n_kda) * 2 * R * 3 * n * 2;
  l.kda_f = static_cast<std::size_t>(d.n_kda) * 2 * R * n * 2;
  l.kda_b = static_cast<std::size_t>(d.n_kda) * 2 * R * static_cast<std::size_t>(d.kh) * 2;
  l.ring = static_cast<std::size_t>(d.ring_layers) * d.ring_slots * d.ring_kh * 128 * 2;
  l.outs = T * 4;
  l.smp_tmpl = d.sampler_bytes;
  return l;
}

// Slots that fit beyond those allocated: what `available` leaves after `headroom` and `reserve` (e.g. the vision tower
// on rank 0), divided by the cost of one more slot (its buffers, its pool share, its graph set). 0 when nothing fits.
inline int extra_slots_fit(double available, double headroom, double reserve, double per_slot) {
  if (per_slot <= 0) return 0;
  const double left = available - headroom - reserve;
  return left <= 0 ? 0 : static_cast<int>(left / per_slot);
}

}  // namespace glm53_slots
