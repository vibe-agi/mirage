// CPU tests of the multi-slot GLM engine's host logic (slot_core.h, roadmap #3 phase 0), no GPU:
//   1. the command header: every op's scope, the slot word written for per-slot ops only, misuse refused on rank 0,
//      every malformed header refused on receipt (slot out of range, an engine-wide op with a slot, reserved words,
//      unknown ops), and with one slot every header byte-identical to the single-slot engine's;
//   2. the snapshot pool with one slot against a verbatim copy of the single-slot GlmSlot rule it replaces, over random
//      operation sequences: the same kOpSnapshot / kOpRestore / kOpReset commands (entry numbers, positions) and the same
//      bookkeeping after every operation;
//   3. isolation with 1 .. 8 slots sharing one pool: a simulated device (each entry's contents, each slot's history)
//      under random prefill / snapshot / truncate / restore / reset traffic; every restore yields the restoring slot's
//      own history prefix, every live entry holds its owner's current prefix (cross-slot eviction never leaves a stale
//      claim), and drop / forget / best never touch another slot's entries;
//   4. eviction: free entries first, LRU across slots, shared points kept within half the pool and half their owner's
//      share, refresh without a copy, release before a copy;
//   5. the per-slot device sizes (mem_model.py's numbers for TP4 at 131,072 positions) and the slots-that-fit rule;
//   6. memory M1's entries ring (docs/plans/glm-memory.md sections 2.4, 2.11 O-CPU): entry_ring = 0 is a verbatim copy
//      of the layout before M1, field for field, total() and snapshot(), at 131,072, 1M and 2^24 positions (with and
//      without the drafter); entry_ring = 32 gives the registered sizes (1M: total 12,642,475,016 B, snapshot
//      58,476,608 B; entry_ring.h's 182,352-B allocation and 182,336-B copy) and the start-up lines' digits MEM-1 and
//      MEM-2 pin (engine.cu's `slots:` and context-window lines); a ring that is no power of two or below rows + 3
//      rows is refused;
//   7. memory M1's test trip (entry_ring.h Trip / parse_trip, MIRAGE_GLM53_IDX_RING_TRIP; review fix 2026-11-29): the
//      accepted forms and the refusals, and on a model of rank 0's check stream (GlmSlot's call sites: the start-up
//      idle checks, each request's prefill end and verifies, a joint step's two banks, each slot at an idle period)
//      under two client timings: the bare count lands on different requests, <class>:n on the same check in both.
// Build (local or build.sh): g++ -O2 -std=c++20 -Ibackend/include backend/tests/slot_core_test.cpp
#include "mirage/backends/glm53_flash/ctx_limits.h"
#include "mirage/backends/glm53_flash/entry_ring.h"
#include "mirage/backends/glm53_flash/slot_core.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
int checks = 0;
void expect(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    if (failures <= 40) std::printf("FAIL %s\n", what.c_str());
  }
}
template <class E, class F>
bool throws(F&& f) {
  try {
    f();
  } catch (const E&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

namespace gs = glm53_slots;

// ------------------------------------------------------------------------------------------- 1. command header
// engine.cu's ops (kOpReset .. kOpVerifyExt); the engine static_asserts the same table
constexpr int kSlotOps[] = {1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 15};
constexpr int kEngineOps[] = {6, 9, 13};
constexpr int kJointOps[] = {14};  // roadmap #3 phase 1: the joint verify (no slot word; its banks name the slots)

void header_tests() {
  for (int op = -3; op <= 40; ++op) {
    const bool s = std::find(std::begin(kSlotOps), std::end(kSlotOps), op) != std::end(kSlotOps);
    const bool g = std::find(std::begin(kEngineOps), std::end(kEngineOps), op) != std::end(kEngineOps);
    const bool j = std::find(std::begin(kJointOps), std::end(kJointOps), op) != std::end(kJointOps);
    const gs::Scope want = s ? gs::Scope::slot : g ? gs::Scope::engine : j ? gs::Scope::joint : gs::Scope::invalid;
    expect(gs::scope(op) == want, "scope of op " + std::to_string(op));
  }
  expect(gs::scope(11) == gs::Scope::slot && gs::scope(15) == gs::Scope::slot,
         "op 11 (M7b verify) and op 15 (external/suffix verify) are per-slot");
  for (int slots = 1; slots <= gs::kMaxSlots; ++slots) {
    for (int op : kSlotOps)
      for (int k = 0; k < slots; ++k) {
        std::int32_t c[gs::kHeadWords];
        std::fill(c, c + gs::kHeadWords, 0x5a5a5a5a);  // garbage: fill_header must write every header word
        gs::fill_header(c, op, 1000 + k, -7, 3, k, slots);
        expect(c[0] == op && c[1] == 1000 + k && c[2] == -7 && c[3] == 3 && c[4] == k && c[5] == 0 && c[6] == 0 &&
                   c[7] == 0,
               "per-slot header words, op " + std::to_string(op) + " slot " + std::to_string(k));
        expect(gs::command_slot(c, slots) == k, "round trip slot " + std::to_string(k) + " of " + std::to_string(slots));
        if (slots == 1) {  // byte-identical to the single-slot engine's issue(): {op, a, b, n, 0, 0, 0, 0}
          const std::int32_t legacy[gs::kHeadWords] = {op, 1000 + k, -7, 3, 0, 0, 0, 0};
          expect(std::equal(c, c + gs::kHeadWords, legacy), "one slot: legacy header, op " + std::to_string(op));
        }
      }
    for (int op : kEngineOps) {
      std::int32_t c[gs::kHeadWords];
      std::fill(c, c + gs::kHeadWords, -1);
      gs::fill_header(c, op, 5, 6, 0, gs::kNoSlot, slots);
      expect(c[4] == 0 && c[5] == 0 && c[6] == 0 && c[7] == 0, "engine-wide header has no slot word");
      expect(gs::command_slot(c, slots) == -1, "engine-wide op binds nothing");
      for (int k = 0; k < slots; ++k)
        expect(throws<std::logic_error>([&] { gs::fill_header(c, op, 0, 0, 0, k, slots); }),
               "engine-wide op with a slot refused on rank 0");
    }
    // rank 0 misuse
    std::int32_t c[gs::kHeadWords] = {};
    for (int op : kSlotOps) {
      expect(throws<std::logic_error>([&] { gs::fill_header(c, op, 0, 0, 0, gs::kNoSlot, slots); }),
             "per-slot op without a slot refused");
      expect(throws<std::logic_error>([&] { gs::fill_header(c, op, 0, 0, 0, slots, slots); }),
             "per-slot op past the last slot refused");
      expect(throws<std::logic_error>([&] { gs::fill_header(c, op, 0, 0, 0, -2, slots); }), "negative slot refused");
    }
    for (int op : {0, 16, 17, 18, 99, -1})
      expect(throws<std::logic_error>([&] { gs::fill_header(c, op, 0, 0, 0, 0, slots); }) &&
                 throws<std::logic_error>([&] { gs::fill_header(c, op, 0, 0, 0, gs::kNoSlot, slots); }),
             "unknown op refused on rank 0: " + std::to_string(op));
    // receipt: malformed headers (a stale ring slot, a rank with another configuration)
    for (int op : kSlotOps) {
      std::int32_t h[gs::kHeadWords] = {op, 0, 0, 0, slots, 0, 0, 0};
      expect(throws<std::runtime_error>([&] { gs::command_slot(h, slots); }), "slot == slots refused on receipt");
      h[4] = -1;
      expect(throws<std::runtime_error>([&] { gs::command_slot(h, slots); }), "slot -1 refused on receipt");
      h[4] = 0;
      for (int w = 5; w < 8; ++w) {
        h[w] = 1;
        expect(throws<std::runtime_error>([&] { gs::command_slot(h, slots); }), "reserved word set refused");
        h[w] = 0;
      }
      expect(gs::command_slot(h, slots) == 0, "clean header accepted");
    }
    for (int op : kEngineOps) {
      std::int32_t h[gs::kHeadWords] = {op, 0, 0, 0, 1, 0, 0, 0};
      expect(throws<std::runtime_error>([&] { gs::command_slot(h, slots); }), "engine-wide op with a slot word refused");
    }
    {  // the joint op: rank 0 issues it with no slot; on receipt it binds none and refuses a slot word
      std::int32_t h[gs::kHeadWords];
      gs::fill_header(h, 14, 2, 0, 8, gs::kNoSlot, slots);
      expect(h[gs::kSlotWord] == 0 && gs::command_slot(h, slots) == -1, "joint op: no slot word, no slot bound");
      expect(throws<std::logic_error>([&] { gs::fill_header(h, 14, 2, 0, 8, 0, slots); }), "joint op with a slot refused");
      h[gs::kSlotWord] = 1;
      expect(throws<std::runtime_error>([&] { gs::command_slot(h, slots); }), "joint op with a slot word refused");
    }
    for (int op : {0, 16, 17, 99, -5}) {
      std::int32_t h[gs::kHeadWords] = {op, 0, 0, 0, 0, 0, 0, 0};
      expect(throws<std::runtime_error>([&] { gs::command_slot(h, slots); }), "unknown op refused on receipt");
    }
    // an FP32 reduction partial read as a command (the idle crash class): refused, never run
    std::int32_t junk[gs::kHeadWords];
    std::mt19937 rng(static_cast<unsigned>(slots));
    int accepted = 0;
    for (int t = 0; t < 20000; ++t) {
      for (auto& w : junk) w = static_cast<std::int32_t>(rng());
      try {
        gs::command_slot(junk, slots);
        ++accepted;
      } catch (const std::runtime_error&) {
      }
    }
    expect(accepted == 0, "random headers refused (" + std::to_string(accepted) + " accepted)");
  }
}

// ------------------------------------------------------------------------------------------- 2. one slot == before
// The single-slot GlmSlot's snapshot bookkeeping, copied verbatim from engine.cu at dedeae8 (GlmSlot::snapshot_here,
// drop_snapshots_after, the snapshot half of truncate, reset_device); `cmds` records the TP commands it issued.
struct Legacy {
  static constexpr int kSnaps = 8;
  std::int64_t snap_pos[kSnaps];
  std::uint64_t snap_used[kSnaps] = {}, clock = 0;
  bool snap_shared[kSnaps] = {};
  std::vector<std::string> cmds;
  Legacy() { std::fill(snap_pos, snap_pos + kSnaps, -1); }
  void reset_device() {
    cmds.push_back("reset");
    std::fill(snap_pos, snap_pos + kSnaps, -1);
  }
  void drop_snapshots_after(std::int64_t n) {
    for (auto& p : snap_pos)
      if (p > n) p = -1;
  }
  void snapshot_here(std::int64_t dev, bool shared) {
    for (int i = 0; i < kSnaps; ++i)
      if (snap_pos[i] == dev) {
        snap_used[i] = ++clock;
        snap_shared[i] = snap_shared[i] || shared;
        return;
      }
    int slot = -1, n_shared = 0;
    for (int i = 0; i < kSnaps; ++i) {
      if (snap_pos[i] < 0 && slot < 0) slot = i;
      n_shared += snap_pos[i] >= 0 && snap_shared[i];
    }
    for (int pass = 0; slot < 0 && pass < 2; ++pass)
      for (int i = 0; i < kSnaps; ++i)
        if ((pass == 1 || !snap_shared[i] || n_shared > kSnaps / 2) && (slot < 0 || snap_used[i] < snap_used[slot]))
          slot = i;
    cmds.push_back("snapshot " + std::to_string(slot));
    snap_pos[slot] = dev;
    snap_used[slot] = ++clock;
    snap_shared[slot] = shared;
  }
  std::int64_t restore(std::int64_t pos) {  // truncate() after drop_snapshots_after, outside the pending rows
    int best = -1;
    for (int i = 0; i < kSnaps; ++i)
      if (snap_pos[i] >= 0 && snap_pos[i] <= pos && (best < 0 || snap_pos[i] > snap_pos[best])) best = i;
    if (best < 0) {
      reset_device();
      return 0;
    }
    cmds.push_back("restore " + std::to_string(best) + " " + std::to_string(snap_pos[best]));
    snap_used[best] = ++clock;
    return snap_pos[best];
  }
};

// The pool-based GlmSlot (engine.cu): the same four methods over SnapPool, owner `id`.
struct Pooled {
  gs::SnapPool& pool;
  int id;
  std::vector<std::string> cmds;
  void reset_device() {
    cmds.push_back("reset");
    pool.forget(id);
  }
  void drop_snapshots_after(std::int64_t n) { pool.drop_after(id, n); }
  void snapshot_here(std::int64_t dev, bool shared) {
    const gs::SnapPool::Take t = pool.plan(id, dev, shared);
    if (t.copy) {
      pool.release(t.entry);
      cmds.push_back("snapshot " + std::to_string(t.entry));
    }
    pool.commit(t, id, dev, shared);
  }
  std::int64_t restore(std::int64_t pos) {
    const int best = pool.best(id, pos);
    if (best < 0) {
      reset_device();
      return 0;
    }
    const std::int64_t at = pool.entry(best).pos;
    cmds.push_back("restore " + std::to_string(best) + " " + std::to_string(at));
    pool.touch(best);
    return at;
  }
};

bool same_books(const Legacy& a, const gs::SnapPool& p) {
  for (int i = 0; i < Legacy::kSnaps; ++i) {
    const auto& e = p.entry(i);
    if (a.snap_pos[i] != e.pos || a.snap_used[i] != e.used || a.snap_shared[i] != e.shared) return false;
    if (e.pos >= 0 && e.owner != 0) return false;
  }
  return true;
}

void one_slot_differential() {
  std::mt19937_64 rng(20261117);
  long long ops = 0, snaps = 0, restores = 0, resets = 0, refreshes = 0, evictions = 0;
  for (int trial = 0; trial < 20000; ++trial) {
    Legacy a;
    gs::SnapPool pool(gs::pool_entries(1), 1);
    Pooled b{pool, 0, {}};
    expect(pool.size() == Legacy::kSnaps, "one slot: 8 entries");
    // narrow position ranges make repeats (refreshes) and full pools (evictions) frequent
    const int span = 4 + static_cast<int>(rng() % 60);
    const int len = 20 + static_cast<int>(rng() % 200);
    bool ok = true;
    for (int s = 0; s < len && ok; ++s) {
      const int kind = static_cast<int>(rng() % 100);
      const std::int64_t pos = 1 + static_cast<std::int64_t>(rng() % static_cast<unsigned>(span));
      if (kind < 55) {
        const bool shared = rng() % 3 == 0;
        const bool was_full = std::all_of(a.snap_pos, a.snap_pos + Legacy::kSnaps, [](std::int64_t p) { return p >= 0; });
        const bool repeat = std::find(a.snap_pos, a.snap_pos + Legacy::kSnaps, pos) != a.snap_pos + Legacy::kSnaps;
        a.snapshot_here(pos, shared);
        b.snapshot_here(pos, shared);
        ++snaps;
        refreshes += repeat;
        evictions += was_full && !repeat;
      } else if (kind < 75) {
        a.drop_snapshots_after(pos);
        b.drop_snapshots_after(pos);
      } else if (kind < 95) {
        const auto ra = a.restore(pos), rb = b.restore(pos);
        ok = ok && ra == rb;
        ++restores;
      } else {
        a.reset_device();
        b.reset_device();
        ++resets;
      }
      ++ops;
      ok = ok && a.cmds == b.cmds && same_books(a, pool);
    }
    expect(ok, "one slot == the single-slot rule, trial " + std::to_string(trial));
    if (!ok) break;
  }
  std::printf("one-slot differential: %lld operations (%lld snapshots, %lld refreshes, %lld evictions, %lld restores, "
              "%lld resets)\n", ops, snaps, refreshes, evictions, restores, resets);
  expect(refreshes > 1000 && evictions > 1000 && restores > 1000, "differential exercises every branch");
}

// ------------------------------------------------------------------------------------------- 3. isolation
// A simulated device under GlmSlot's traffic: hist[o] = slot o's committed history (its device state after the
// session's replay), dev_entry[i] = (owner, history prefix) entry i holds. Invariant: every live entry holds its owner's
// current history prefix, so a restore always yields the restoring slot's own state.
void isolation() {
  std::mt19937_64 rng(4242);
  long long restores = 0, cross_evictions = 0, ops = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    const int S = 1 + static_cast<int>(rng() % 8);
    const int K = trial % 3 == 0 ? 1 + static_cast<int>(rng() % 12) : gs::pool_entries(S);
    gs::SnapPool pool(K, S);
    std::vector<std::vector<int>> hist(static_cast<std::size_t>(S));
    std::vector<std::pair<int, std::vector<int>>> dev_entry(static_cast<std::size_t>(K), {-1, {}});
    bool ok = true;
    auto invariant = [&] {
      for (int i = 0; i < K; ++i) {
        const auto& e = pool.entry(i);
        if (e.pos < 0) continue;
        const auto& [owner, held] = dev_entry[static_cast<std::size_t>(i)];
        const auto& h = hist[static_cast<std::size_t>(e.owner)];
        if (owner != e.owner || static_cast<std::int64_t>(held.size()) != e.pos || e.pos > static_cast<std::int64_t>(h.size()) ||
            !std::equal(held.begin(), held.end(), h.begin()))
          return false;
      }
      return true;
    };
    for (int s = 0; s < 400 && ok; ++s, ++ops) {
      const int o = static_cast<int>(rng() % static_cast<unsigned>(S));
      auto& h = hist[static_cast<std::size_t>(o)];
      const int kind = static_cast<int>(rng() % 100);
      if (kind < 50) {  // a prefill piece, snapshot at its end (a rollback mark) half of the time
        const int n = 1 + static_cast<int>(rng() % 40);
        for (int t = 0; t < n; ++t) h.push_back(static_cast<int>(rng() % 7));
        if (rng() % 2) {
          const bool shared = rng() % 4 == 0;
          const auto t = pool.plan(o, static_cast<std::int64_t>(h.size()), shared);
          if (t.copy) {
            const int prev = pool.entry(t.entry).pos >= 0 ? pool.entry(t.entry).owner : -1;
            cross_evictions += prev >= 0 && prev != o;
            pool.release(t.entry);
            dev_entry[static_cast<std::size_t>(t.entry)] = {o, h};  // kOpSnapshot: the bound slot's state
          } else {
            ok = ok && dev_entry[static_cast<std::size_t>(t.entry)] == std::make_pair(o, h);  // a refresh holds it
          }
          pool.commit(t, o, static_cast<std::int64_t>(h.size()), shared);
        }
      } else if (kind < 85) {  // a later request keeps q tokens: truncate, restore or reset, replay to q
        const std::int64_t q = static_cast<std::int64_t>(rng() % (h.size() + 1));
        const int before_others = [&] {
          int n = 0;
          for (int x = 0; x < S; ++x) n += x != o ? pool.count(x) : 0;
          return n;
        }();
        pool.drop_after(o, q);
        if (q < static_cast<std::int64_t>(h.size())) {
          const int b = pool.best(o, q);
          if (b < 0) {
            pool.forget(o);  // reset_device
          } else {
            const auto& [owner, held] = dev_entry[static_cast<std::size_t>(b)];
            ok = ok && owner == o && static_cast<std::int64_t>(held.size()) == pool.entry(b).pos &&
                 std::equal(held.begin(), held.end(), h.begin());  // the restored state is this slot's own prefix
            pool.touch(b);
            ++restores;
          }
          h.resize(static_cast<std::size_t>(q));  // the session replays history[restored, q)
        }
        int after_others = 0;
        for (int x = 0; x < S; ++x) after_others += x != o ? pool.count(x) : 0;
        ok = ok && after_others == before_others;  // nothing of another slot dropped
      } else {  // recovery: the slot's history and device state are gone
        int others = 0;
        for (int x = 0; x < S; ++x) others += x != o ? pool.count(x) : 0;
        pool.forget(o);
        h.clear();
        int after = 0;
        for (int x = 0; x < S; ++x) after += x != o ? pool.count(x) : 0;
        ok = ok && after == others && pool.count(o) == 0;
      }
      ok = ok && invariant();
    }
    expect(ok, "isolation trial " + std::to_string(trial) + " (S " + std::to_string(S) + ", K " + std::to_string(K) + ")");
    if (!ok) break;
  }
  std::printf("isolation: %lld operations, %lld restores checked, %lld cross-slot evictions\n", ops, restores,
              cross_evictions);
  expect(restores > 10000 && cross_evictions > 1000, "isolation exercises restores and cross-slot evictions");
}

// ------------------------------------------------------------------------------------------- 4. eviction rules
int take(gs::SnapPool& p, int owner, std::int64_t pos, bool shared, bool* copied = nullptr) {
  const auto t = p.plan(owner, pos, shared);
  if (t.copy) p.release(t.entry);
  p.commit(t, owner, pos, shared);
  if (copied) *copied = t.copy;
  return t.entry;
}

void eviction_rules() {
  {  // free entries first, lowest index; a refresh copies nothing and keeps the entry
    gs::SnapPool p(8, 2);
    for (int i = 0; i < 8; ++i) expect(take(p, i % 2, 10 + i, false) == i, "free entries in index order");
    bool copied = true;
    expect(take(p, 1, 11, true, &copied) == 1 && !copied, "refresh of the owner's entry: no copy");
    expect(p.entry(1).shared, "refresh ORs the shared flag");
    expect(take(p, 0, 11, false, &copied) != 1 && copied, "another slot at the same position gets its own entry");
  }
  {  // LRU across slots: the oldest entry goes, whoever owns it
    gs::SnapPool p(8, 2);
    for (int i = 0; i < 8; ++i) take(p, i < 4 ? 0 : 1, 100 + i, false);
    p.touch(0);  // slot 0's first entry is now the most recent
    expect(take(p, 1, 500, false) == 1, "LRU across slots (slot 0's second entry, untouched)");
    expect(p.entry(1).owner == 1 && p.count(0) == 3 && p.count(1) == 5, "the evicted entry changed owner");
  }
  {  // one slot: shared points kept while they are at most half the pool
    gs::SnapPool p(8, 1);
    for (int i = 0; i < 4; ++i) take(p, 0, 10 + i, true);   // entries 0-3 shared (oldest)
    for (int i = 4; i < 8; ++i) take(p, 0, 10 + i, false);  // entries 4-7 turn points
    expect(take(p, 0, 99, false) == 4, "4 of 8 shared: the oldest turn point goes, not an older shared one");
    gs::SnapPool q(8, 1);
    for (int i = 0; i < 5; ++i) take(q, 0, 10 + i, true);
    for (int i = 5; i < 8; ++i) take(q, 0, 10 + i, false);
    expect(take(q, 0, 99, false) == 0, "5 of 8 shared: the oldest of all goes");
  }
  {  // two slots, share 4: a slot's shared points are kept while they are at most 2, the pool's while at most 4
    gs::SnapPool p(8, 2);
    take(p, 0, 1, true);
    take(p, 0, 2, true);
    for (int i = 0; i < 6; ++i) take(p, 1, 10 + i, false);
    expect(take(p, 1, 50, false) == 2, "slot 0 holds 2 shared (its half share): kept, slot 1's oldest turn goes");
    gs::SnapPool q(8, 2);
    take(q, 0, 1, true);
    take(q, 0, 2, true);
    take(q, 0, 3, true);
    for (int i = 0; i < 5; ++i) take(q, 1, 10 + i, false);
    expect(take(q, 1, 50, false) == 0, "slot 0 holds 3 shared (> half its share): its oldest may go");
    gs::SnapPool r(8, 2);
    take(r, 0, 1, true);
    take(r, 0, 2, true);
    take(r, 1, 3, true);
    take(r, 1, 4, true);
    take(r, 1, 5, false);
    take(r, 1, 6, false);
    take(r, 0, 7, false);
    take(r, 0, 8, false);
    expect(take(r, 0, 60, false) == 4, "4 shared (2 per slot): all kept, the oldest turn point goes");
  }
  {  // owner filters
    gs::SnapPool p(8, 3);
    take(p, 0, 100, false);
    take(p, 1, 50, false);
    take(p, 1, 80, false);
    take(p, 2, 90, false);
    expect(p.best(1, 95) == 2 && p.best(1, 60) == 1 && p.best(1, 40) == -1, "best: the owner's latest at or below");
    expect(p.best(0, 99) == -1 && p.best(0, 100) == 0, "best never returns another slot's entry");
    p.drop_after(1, 60);
    expect(p.count(1) == 1 && p.count(0) == 1 && p.count(2) == 1, "drop_after only the owner's entries past n");
    p.forget(2);
    expect(p.count(2) == 0 && p.count(0) == 1 && p.count(1) == 1, "forget only the owner's entries");
    expect(throws<std::logic_error>([&] { p.plan(3, 1, false); }) && throws<std::logic_error>([&] { p.best(-1, 1); }),
           "a slot outside the pool's slots refused");
    expect(throws<std::logic_error>([&] { p.plan(0, -1, false); }), "a negative position refused");
  }
  {  // release before the copy: a failed kOpSnapshot leaves the victim free, not claimed by its old owner
    gs::SnapPool p(2, 2);
    take(p, 0, 10, false);
    take(p, 0, 20, false);
    const auto t = p.plan(1, 30, false);
    expect(t.copy && t.entry == 0, "the plan evicts slot 0's oldest");
    p.release(t.entry);
    // (the copy throws here: no commit)
    expect(p.best(0, 15) == -1 && p.best(0, 25) == 1 && p.count(1) == 0, "the released entry restores into nobody");
  }
  for (int s = 1; s <= 8; ++s) expect(gs::pool_entries(s) == std::max(8, 4 * s), "pool size max(8, 4 S)");
}

// ------------------------------------------------------------------------------------------- 5. sizes
void sizes() {
  gs::Dims d;  // TP4: 64 / 4 KDA heads x 128, kv_lora 512, 34 KDA + 11 DSA layers, the DFlash2 ring 5 x 4096 x 2 heads
  d.max_tokens = 131072;
  d.ring_layers = 5;
  d.sampler_bytes = 48;
  const gs::Layout l = gs::layout(d);
  const double dsa_tok = static_cast<double>(l.dsa()) / static_cast<double>(d.max_tokens);
  std::printf("per slot at %lld positions: DSA %.0f B/token = %.3f GB, KDA live %.1f MB, KDA rows %.1f MB, rings "
              "%.1f MB, outputs %.1f MB, total %.4f GB; snapshot %.1f MB\n", d.max_tokens, dsa_tok, l.dsa() / 1e9,
              l.kda_live() / 1e6, l.rows() / 1e6, 2 * l.ring / 1e6, 4 * l.outs / 1e6, l.total() / 1e9,
              l.snapshot() / 1e6);
  // mem_model.py: DSA 17622 B/token/rank; KDA live 37.3 MB; KDA rows 17.9 MB; ring 21.0 MB; snapshot 58.3 MB
  expect(l.dsa() == 11ULL * (131072ULL * 1024 + 131072ULL * 514 + 32769ULL * 256), "DSA bytes at 131072");
  expect(std::fabs(dsa_tok - 17622.0) < 1.0, "DSA ~17,622 B per token");
  expect(l.kda_live() == 34ULL * (49152 + 1048576), "KDA live 37.3 MB");
  expect(l.rows() == 34ULL * 2 * 16 * (3 * 2048 + 2048 + 16) * 2, "KDA rows 17.9 MB");
  expect(2 * l.ring == 2ULL * 5 * 4096 * 2 * 128 * 2, "drafter rings 21.0 MB");
  expect(l.snapshot() == 58294272ULL, "snapshot 58.3 MB");
  expect(4 * l.outs == 4ULL * 4 * 131072, "outputs 2.1 MB");
  // mem_model.py: per extra slot = buffers + 20 MB graphs (estimate) + 4 pool entries = 2.64 GB at 131072
  const double per_extra = static_cast<double>(l.total()) + 20e6 + 4.0 * static_cast<double>(l.snapshot());
  expect(std::fabs(per_extra / 1e9 - 2.64) < 0.005, "per extra slot 2.64 GB at 131072 (mem_model.py)");
  // mem_model.py's budgets: free - 8 GB headroom - 1.9 GB vision: FP8 36 GB -> 9 extra slots, NVFP4 69 GB -> 22
  expect(gs::extra_slots_fit(36e9, 8e9, 1.9e9, per_extra) == 9, "FP8 planning budget: 9 extra slots at 131072");
  expect(gs::extra_slots_fit(69e9, 8e9, 1.9e9, per_extra) == 22, "NVFP4 planning budget: 22 extra slots at 131072");
  expect(gs::extra_slots_fit(5e9, 8e9, 0, per_extra) == 0 && gs::extra_slots_fit(1e12, 0, 0, 0) == 0,
         "nothing fits below the headroom / without a cost");
  gs::Dims small = d;
  for (long long t : {16384LL, 32768LL, 65536LL}) {  // mem_model.py: 0.62 / 0.91 / 1.49 GB per extra slot
    small.max_tokens = t;
    const gs::Layout s = gs::layout(small);
    const double pe = static_cast<double>(s.total()) + 20e6 + 4.0 * static_cast<double>(s.snapshot());
    const double want = t == 16384 ? 0.62 : t == 32768 ? 0.91 : 1.49;
    expect(std::fabs(pe / 1e9 - want) < 0.006, "per extra slot at " + std::to_string(t));
  }
  gs::Dims nodraft = d;
  nodraft.ring_layers = 0;
  expect(gs::layout(nodraft).ring == 0 && gs::layout(nodraft).snapshot() == l.kda_live(), "no drafter: no rings");
}

// ------------------------------------------------------------------------------------------- 6. M1's entries ring
// slot_core.h's Dims / Layout / layout() before memory M1 (glm/prefill3 16878c7, slot_core.h:198-245), verbatim but for
// the names.
namespace legacy {
struct Dims {
  int kh = 16, kd = 128, kv_lora = 512, n_kda = 34, n_dsa = 11, rows = 16;
  long long max_tokens = 8192;
  int ring_layers = 0, ring_slots = 4096, ring_kh = 2;  // ring_layers 0: no drafter
  std::size_t sampler_bytes = 0;                         // sizeof(SamplerParams): the per-slot sampling template
};
struct Layout {
  std::size_t state = 0, n_pend = 0, vlimit = 0, vstats = 0;  // the step header, the pending count, cutoff, stats
  std::size_t conv = 0, rec = 0;                              // per KDA layer
  std::size_t latent = 0, packed = 0, pool_keys = 0;          // per DSA layer
  std::size_t kda_raw = 0, kda_f = 0, kda_b = 0;              // every KDA layer's pending + new rows
  std::size_t ring = 0;                                       // the drafter's K ring (and as much again for V)
  std::size_t outs = 0;                                       // out_argmax, out_lp, out_forced, teacher (each)
  std::size_t smp_tmpl = 0;
  int n_kda = 0, n_dsa = 0;

  std::size_t kda_live() const { return static_cast<std::size_t>(n_kda) * (conv + rec); }
  std::size_t dsa() const { return static_cast<std::size_t>(n_dsa) * (latent + packed + pool_keys); }
  std::size_t rows() const { return kda_raw + kda_f + kda_b; }
  std::size_t total() const {
    return state + n_pend + vlimit + vstats + kda_live() + dsa() + rows() + 2 * ring + 4 * outs + smp_tmpl;
  }
  // One snapshot entry (Serving::snap_bytes): every KDA layer's conv + recurrent state and both drafter rings.
  std::size_t snapshot() const { return kda_live() + 2 * ring; }
};
inline Layout layout(const Dims& d) {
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
  l.packed = T * 257 * 2;
  l.pool_keys = (T / 4 + 1) * 128 * 2;
  l.kda_raw = static_cast<std::size_t>(d.n_kda) * 2 * R * 3 * n * 2;
  l.kda_f = static_cast<std::size_t>(d.n_kda) * 2 * R * n * 2;
  l.kda_b = static_cast<std::size_t>(d.n_kda) * 2 * R * static_cast<std::size_t>(d.kh) * 2;
  l.ring = static_cast<std::size_t>(d.ring_layers) * d.ring_slots * d.ring_kh * 128 * 2;
  l.outs = T * 4;
  l.smp_tmpl = d.sampler_bytes;
  return l;
}
}  // namespace legacy

// engine.cu's `slots:` start-up line, the parts MEM-1 / MEM-2 pin (the same expressions and formats; need = S x
// (total + 64e6) + 0.25e9), and its context-window line's per-slot figure (ctx_limits.h context_bytes)
std::string slots_line(const gs::Layout& l, int slots, long long T, double snap_bytes) {
  const double need = slots * (static_cast<double>(l.total()) + 64e6) + 0.25e9;
  char s[256];
  std::snprintf(s, sizeof s, "%d x %.3f GB at %lld positions (DSA %.3f GB, ...); snapshot pool %d x %.1f MB; need ~%.2f GB",
                slots, l.total() / 1e9, T, l.dsa() / 1e9, gs::pool_entries(slots), snap_bytes / 1e6, need / 1e9);
  return s;
}
std::string context_line(long long T, long long ring_rows) {
  char s[64];
  std::snprintf(s, sizeof s, "%.3f GB per slot", glm53_ctx::context_bytes(T, 11, 512, 1, ring_rows).per_slot() / 1e9);
  return s;
}

void entry_ring_sizes() {
  namespace er = glm53_entry_ring;
  // 6a. entry_ring = 0 == the layout before M1, every field (the production TP4 dims; sizeof(SamplerParams) = 32)
  for (const int ring_layers : {5, 0})
    for (const long long T : {131072LL, 1048576LL, 1LL << 24}) {
      gs::Dims d;
      legacy::Dims o;
      d.max_tokens = o.max_tokens = T;
      d.ring_layers = o.ring_layers = ring_layers;
      d.sampler_bytes = o.sampler_bytes = 32;
      const gs::Layout a = gs::layout(d);
      const legacy::Layout b = legacy::layout(o);
      const bool same = a.state == b.state && a.n_pend == b.n_pend && a.vlimit == b.vlimit && a.vstats == b.vstats &&
                        a.conv == b.conv && a.rec == b.rec && a.latent == b.latent && a.packed == b.packed &&
                        a.pool_keys == b.pool_keys && a.kda_raw == b.kda_raw && a.kda_f == b.kda_f &&
                        a.kda_b == b.kda_b && a.ring == b.ring && a.outs == b.outs && a.smp_tmpl == b.smp_tmpl &&
                        a.n_kda == b.n_kda && a.n_dsa == b.n_dsa && a.kda_live() == b.kda_live() && a.dsa() == b.dsa() &&
                        a.rows() == b.rows() && a.total() == b.total() && a.snapshot() == b.snapshot();
      expect(same && a.ering_tags == 0 && a.ering_err == 0 && a.entry_ring == 0,
             "entry_ring 0 == the layout before M1 at " + std::to_string(T) + " (drafter layers " +
                 std::to_string(ring_layers) + "): every field, total " + std::to_string(a.total()) + ", snapshot " +
                 std::to_string(a.snapshot()));
    }
  // 6b. entry_ring = 32: the registered sizes (glm-memory.md sections 2.2 and 2.9, the M1 registration)
  gs::Dims d;
  d.ring_layers = 5;
  d.sampler_bytes = 32;
  d.max_tokens = 1048576;
  gs::Dims r = d;
  r.entry_ring = er::kEntryRingRows;
  const gs::Layout t1 = gs::layout(d), r1 = gs::layout(r);
  expect(t1.total() == 18570941368ULL, "1M without the ring: total 18,570,941,368 B (" + std::to_string(t1.total()) + ")");
  expect(r1.total() == 12642475016ULL, "1M with the ring: total 12,642,475,016 B (" + std::to_string(r1.total()) + ")");
  expect(t1.total() - r1.total() == 5928466352ULL, "the ring saves 5,928,466,352 B per 1M slot (5.93 GB)");
  expect(t1.snapshot() == 58294272ULL && r1.snapshot() == 58476608ULL,
         "snapshot entry 58,294,272 B -> 58,476,608 B (+ 182,336 B: every layer's ring rows and tags)");
  expect(r1.packed == 32ULL * 257 * 2 && r1.ering_tags == 32ULL * 4 && r1.ering_err == 16 && r1.entry_ring == 32,
         "ring fields: 16,448 B rows and 128 B tags per DSA layer, a 16 B record per slot");
  expect(static_cast<std::size_t>(r1.n_dsa) * (r1.packed + r1.ering_tags) + r1.ering_err ==
                 er::entry_ring_bytes(r1.n_dsa, er::kEntryRingRows) &&
             er::entry_ring_bytes(11, er::kEntryRingRows) == 182352,
         "the layout's ring bytes == entry_ring.h's one allocation, 182,352 B");
  expect(r1.snapshot() - t1.snapshot() == er::entry_ring_copy_bytes(r1.n_dsa, er::kEntryRingRows) &&
             er::entry_ring_copy_bytes(11, er::kEntryRingRows) == 182336,
         "the snapshot grows by entry_ring.h's copy bytes, 182,336 B (the record is not state)");
  expect(er::tags_offset(11, 32) == 180928 && er::layer_bytes(32) == 16448,
         "entry_ring.h: layer l's rows at l x 16,448 B, the tags at 180,928 B, the record at 182,336 B");
  // per position per slot: 17,638 B -> 11,984 B (the outputs 16 B and the DSA latents + pool keys 11 x 1,088 B)
  {
    gs::Dims a = r, b = r;
    a.max_tokens = 1048576;
    b.max_tokens = 1048576 - 4;
    gs::Dims ta = d, tb = d;
    ta.max_tokens = 1048576;
    tb.max_tokens = 1048576 - 4;
    expect(gs::layout(a).total() - gs::layout(b).total() == 4 * 11984ULL &&
               gs::layout(ta).total() - gs::layout(tb).total() == 4 * 17638ULL,
           "per position per slot: 17,638 B without the ring, 11,984 B with it");
  }
  // 6c. the start-up lines' digits (MEM-1 at 131,072 x 2 slots; MEM-2 at 1M x 2 slots)
  {
    gs::Dims a = d, b = r;
    a.max_tokens = b.max_tokens = 131072;
    const gs::Layout la = gs::layout(a), lb = gs::layout(b);
    const std::string off = slots_line(la, 2, 131072, static_cast<double>(la.snapshot()));
    const std::string on = slots_line(lb, 2, 131072, static_cast<double>(lb.snapshot()));
    std::printf("      MEM-1 off: %s\n      MEM-1 on:  %s\n", off.c_str(), on.c_str());
    expect(off == "2 x 2.388 GB at 131072 positions (DSA 2.310 GB, ...); snapshot pool 8 x 58.3 MB; need ~5.15 GB",
           "MEM-1 without the ring: 2 x 2.388 GB, DSA 2.310 GB, 8 x 58.3 MB, need ~5.15 GB (w4 1122-2303's line)");
    expect(on == "2 x 1.647 GB at 131072 positions (DSA 1.569 GB, ...); snapshot pool 8 x 58.5 MB; need ~3.67 GB",
           "MEM-1 with the ring: 2 x 1.647 GB, DSA 1.569 GB, 8 x 58.5 MB, need ~3.67 GB");
    expect(context_line(131072, 0) == "2.312 GB per slot" && context_line(131072, 32) == "1.571 GB per slot",
           "MEM-1's context-window line: 2.312 GB per slot without the ring, 1.571 GB with it");
    const std::string m2 = slots_line(r1, 2, 1048576, static_cast<double>(r1.snapshot()));
    std::printf("      MEM-2:     %s\n", m2.c_str());
    expect(m2.rfind("2 x 12.642 GB at 1048576 positions", 0) == 0 && m2.find("need ~25.66 GB") != std::string::npos &&
               context_line(1048576, 32) == "12.566 GB per slot",
           "MEM-2: 2 x 12.642 GB at 1048576 positions, need ~25.66 GB, the context window 12.566 GB per slot");
  }
  // 6d. refused rings: no power of two, or below rows + 3 (a 16-row step reads its pool 3 rows behind its first row)
  for (const int bad : {1, 2, 3, 4, 8, 16, 18, 19, 24, 31, 33, 48, 96, 100}) {
    gs::Dims x = r;
    x.entry_ring = bad;
    expect(throws<std::invalid_argument>([&] { static_cast<void>(gs::layout(x)); }),
           "entry_ring " + std::to_string(bad) + " refused");
  }
  for (const int good : {32, 64, 256, 8192}) {
    gs::Dims x = r;
    x.entry_ring = good;
    expect(!throws<std::invalid_argument>([&] { static_cast<void>(gs::layout(x)); }) &&
               gs::layout(x).packed == static_cast<std::size_t>(good) * 514,
           "entry_ring " + std::to_string(good) + " accepted");
  }
  {  // 8-row launches (the joint bank) need >= 11 rows: 16 is accepted there, 8 is not
    gs::Dims x = r;
    x.rows = 8;
    x.entry_ring = 16;
    gs::Dims y = x;
    y.entry_ring = 8;
    expect(!throws<std::invalid_argument>([&] { static_cast<void>(gs::layout(x)); }) &&
               throws<std::invalid_argument>([&] { static_cast<void>(gs::layout(y)); }),
           "the bound is rows + 3: 8-row launches take a 16-row ring, not an 8-row one");
  }
  // 6e. entry_ring.h's launch rule (the host entry points refuse the rest): rows 1 .. 16, a power of two >= rows + 3
  expect(er::launch_ok(1, 32) && er::launch_ok(16, 32) && er::launch_ok(8, 32) && er::launch_ok(13, 16) &&
             er::launch_ok(1, 4),
         "launches accepted: rows 1 / 8 / 16 on 32, 13 on 16, 1 on 4");
  expect(!er::launch_ok(16, 24) && !er::launch_ok(1, 2) && !er::launch_ok(16, 16) && !er::launch_ok(0, 32) &&
             !er::launch_ok(17, 32) && !er::launch_ok(2, 4) && !er::launch_ok(1, 0) && !er::launch_ok(-1, 32),
         "launches refused: ring 24 and 2, 16 rows on 16, rows 0 and 17, 2 rows on 4");
}

// ------------------------------------------------------------------------------------------- 7. M1's test trip
struct CheckEvent {  // one of rank 0's ring checks: its class, the request it belongs to (-1: none), its slot
  glm53_entry_ring::Check cls;
  int request, slot;
};
// rank 0's ring checks for `requests` solo requests (request r on slot r % 2, 1 + r % 3 verifies), with request
// `joint_at` (if >= 0) followed by one joint step (bank 0 = slot 0, bank 1 = slot 1), two slots; an idle period
// (every slot's idle check, slot order) at start-up (main's kOpReset per slot) and, when idle_between, after every
// request, else only after the last.
std::vector<CheckEvent> check_stream(int requests, bool idle_between, int joint_at) {
  using C = glm53_entry_ring::Check;
  std::vector<CheckEvent> ev;
  const auto idle = [&] { for (int k = 0; k < 2; ++k) ev.push_back({C::idle, -1, k}); };
  idle();
  for (int r = 0; r < requests; ++r) {
    ev.push_back({C::prefill, r, r % 2});
    for (int v = 0; v < 1 + r % 3; ++v) ev.push_back({C::verify, r, r % 2});
    if (r == joint_at) for (int b = 0; b < 2; ++b) ev.push_back({C::joint, r, b});
    if (idle_between || r + 1 == requests) idle();
  }
  return ev;
}
// the index of the check that trips (-1: none), and how many trip (must be at most one)
std::pair<int, int> tripped(const char* sw, const std::vector<CheckEvent>& ev) {
  glm53_entry_ring::Trip t = glm53_entry_ring::parse_trip(sw);
  int at = -1, n = 0;
  for (size_t i = 0; i < ev.size(); ++i)
    if (t.count(ev[i].cls)) { if (at < 0) at = static_cast<int>(i); ++n; }
  return {at, n};
}
void entry_ring_trip() {
  namespace er = glm53_entry_ring;
  using C = er::Check;
  // 7a. the forms
  const auto is = [](const char* v, C c, long long n) {
    const er::Trip t = er::parse_trip(v);
    return t.cls == c && t.n == n && t.on();
  };
  expect(is("1", C::any, 1) && is("7", C::any, 7) && is("prefill:2", C::prefill, 2) && is("verify:5", C::verify, 5) &&
             is("joint:1", C::joint, 1) && is("idle:3", C::idle, 3) && is("1000000000000", C::any, 1000000000000LL),
         "MIRAGE_GLM53_IDX_RING_TRIP accepted: n, prefill:n, verify:n, joint:n, idle:n (n up to 10^12)");
  expect(er::parse_trip("prefill:2").text() == "prefill check 2" && er::parse_trip("5").text() == "ring check 5",
         "the start-up line's words: 'prefill check 2', 'ring check 5'");
  bool refused = true;
  for (const char* v : {"", "0", "-1", "+1", " 1", "1 ", "1x", "x", "0x10", "1e3", "prefill:", "prefill:0", ":3",
                        "ring:3", "any:3", "foo:3", "Prefill:3", "prefill:3:1", "prefill: 3", "prefill:-3", "idle:1.5",
                        "1000000000001", "99999999999999999999", "prefill:1 -e MIRAGE_GLM53_HASH_SERVE=1"})
    refused = throws<std::invalid_argument>([&] { static_cast<void>(er::parse_trip(v)); }) && refused;
  expect(refused, "refused: empty, 0, signs, spaces, suffixes, other bases, an unknown or empty class, a second colon, "
                  "n above 10^12");
  er::Trip off;
  bool none = true;
  for (int i = 0; i < 50; ++i) none = !off.count(i % 2 ? C::verify : C::idle) && none;
  expect(none && !off.on() && off.seen[0] == 50 && off.seen[static_cast<int>(C::verify)] == 25,
         "unset: no check trips; the checks are still counted (every class, per class)");
  // 7b. addressing on the model: request 3's first check (its prefill end) under two timings
  const std::vector<CheckEvent> a = check_stream(8, true, -1), b = check_stream(8, false, -1);
  const auto first_check = [](const std::vector<CheckEvent>& ev, int r) {
    for (size_t i = 0; i < ev.size(); ++i)
      if (ev[i].request == r) return static_cast<int>(i);
    return -1;
  };
  const int a3 = first_check(a, 3), b3 = first_check(b, 3);
  const std::string bare = std::to_string(a3 + 1);  // the bare count that names request 3's prefill under timing A
  const auto [ta, na] = tripped(bare.c_str(), a);
  const auto [tb, nb] = tripped(bare.c_str(), b);
  expect(ta == a3 && na == 1 && tb >= 0 && nb == 1 && !(b[static_cast<size_t>(tb)].request == 3 &&
                                                         b[static_cast<size_t>(tb)].cls == C::prefill),
         "the bare count " + bare + " names request 3's prefill end with an idle period between requests, and another "
         "check without them (the registered form cannot address a request)");
  const auto [pa, npa] = tripped("prefill:4", a);
  const auto [pb, npb] = tripped("prefill:4", b);
  expect(pa == a3 && pb == b3 && npa == 1 && npb == 1 && a[static_cast<size_t>(pa)].cls == C::prefill,
         "prefill:4 is request 3's first check (its prefill end, before any of its tokens) under both timings");
  // 7c. the other classes
  const auto [ia, nia] = tripped("idle:3", a);
  expect(nia == 1 && a[static_cast<size_t>(ia)].cls == C::idle && a[static_cast<size_t>(ia)].slot == 0 &&
             ia == first_check(a, 1) - 2,
         "idle:3 is slot 0's check in the first idle period after start-up's (idle:1 and idle:2)");
  const std::vector<CheckEvent> j = check_stream(4, true, 2);
  const auto [ja, nja] = tripped("joint:2", j);
  expect(nja == 1 && j[static_cast<size_t>(ja)].cls == C::joint && j[static_cast<size_t>(ja)].slot == 1,
         "joint:2 is the first joint step's bank 1");
  const auto [va, nva] = tripped("verify:3", a);
  int verifies = 0;
  for (int i = 0; i <= va; ++i) verifies += a[static_cast<size_t>(i)].cls == C::verify;
  expect(nva == 1 && a[static_cast<size_t>(va)].cls == C::verify && verifies == 3, "verify:3 is the third verify");
  const auto [xa, nxa] = tripped("prefill:9", a);
  expect(xa == -1 && nxa == 0, "prefill:9 with 8 requests: nothing trips");
}

// ------------------------------------------------------------------------------------------- 8. tiered 20-slot pool
void tiered_snapshot_pool() {
  // 8a. env parsers & pool sizing
  expect(gs::parse_snap_policy(nullptr) == gs::SnapPolicy::legacy &&
             gs::parse_snap_policy("") == gs::SnapPolicy::legacy &&
             gs::parse_snap_policy("legacy") == gs::SnapPolicy::legacy &&
             gs::parse_snap_policy("tiered") == gs::SnapPolicy::tiered,
         "parse_snap_policy accepts legacy/tiered/empty");
  for (const char* bad : {"1", "0", "TIERED", "chunk", "tiered "})
    expect(throws<std::invalid_argument>([&] { static_cast<void>(gs::parse_snap_policy(bad)); }),
           std::string("parse_snap_policy refuses ") + bad);
  expect(gs::parse_snap_stride(nullptr) == 32768 && gs::parse_snap_stride("") == 32768 &&
             gs::parse_snap_stride("0") == 0 && gs::parse_snap_stride("4096") == 4096 &&
             gs::parse_snap_stride("32768") == 32768 && gs::parse_snap_stride("1048576") == 1048576,
         "parse_snap_stride accepts 0 and [4096, 1048576]");
  for (const char* bad : {"-1", "1024", "4095", "1048577", "32768x", "abc"})
    expect(throws<std::invalid_argument>([&] { static_cast<void>(gs::parse_snap_stride(bad)); }),
           std::string("parse_snap_stride refuses ") + bad);

  gs::SnapConfig cfg;
  cfg.policy = gs::SnapPolicy::tiered;
  expect(cfg.entries_per_slot() == 10 && gs::pool_entries(2, cfg) == 20 && gs::pool_entries(1, cfg) == 10 &&
             gs::pool_entries(2) == 8,
         "tiered sizing: 10/slot (20 for 2 slots), legacy stays 8");
  expect(throws<std::invalid_argument>([&] { gs::SnapPool bad_pool(8, 2, cfg); }),
         "tiered pool refuses wrong total entry count");

  // 8b. strict 2-slot isolation + image_end_points never evict the 2 pinned Roots
  {
    gs::SnapPool pool(gs::pool_entries(2, cfg), 2, cfg);
    std::vector<std::pair<int, std::int64_t>> dev(20, {-1, -1});
    auto take = [&](int o, std::int64_t pos, gs::SnapTier tier) {
      const auto t = pool.plan(o, pos, tier);
      if (t.entry >= 0 && t.copy) {
        pool.release(t.entry);
        dev[static_cast<std::size_t>(t.entry)] = {o, pos};
      }
      pool.commit(t, o, pos, tier);
      return t;
    };
    take(0, 185, gs::SnapTier::root);
    take(0, 99385, gs::SnapTier::root);
    // 16 subsequent shared points (e.g. image_end_points) must go to Mark and never evict Roots 185/99385.
    for (int k = 1; k <= 16; ++k) take(0, 100000 + k * 15000, gs::SnapTier::root);
    take(0, 370000, gs::SnapTier::tip);
    take(0, 372000, gs::SnapTier::tip);
    expect(pool.count(0, gs::SnapTier::root) == 2 && pool.count(0, gs::SnapTier::mark) == 6 &&
               pool.count(0, gs::SnapTier::tip) == 2,
           "slot 0 holds exact 2R+6M+2T quotas");
    expect(pool.entry(pool.best(0, 185)).pos == 185 && pool.entry(pool.best(0, 99385)).pos == 99385,
           "both pinned Roots survive 16 image_end_points");

    // Capture slot 0's complete partition state [0..9].
    std::vector<gs::SnapPool::Entry> snap0;
    for (int i = 0; i < 10; ++i) snap0.push_back(pool.entry(i));

    // Hammer slot 1 with 300 turns, chunk marks, drops and resets.
    for (int step = 0; step < 300; ++step) {
      if (step % 60 == 0) pool.forget(1);
      if (step % 60 == 1) {
        take(1, 200, gs::SnapTier::root);
        take(1, 50000, gs::SnapTier::root);
      }
      const std::int64_t p = 52000 + (step % 60) * 5000;
      if (pool.should_mark_chunk(1, p - 1000)) take(1, p - 1000, gs::SnapTier::mark);
      take(1, p, gs::SnapTier::tip);
      if (step % 17 == 0) pool.drop_after(1, p - 10000);
    }
    bool untouched = true;
    for (int i = 0; i < 10; ++i) {
      const auto& a = snap0[static_cast<std::size_t>(i)];
      const auto& b = pool.entry(i);
      if (a.owner != b.owner || a.pos != b.pos || a.tier != b.tier || a.used != b.used) untouched = false;
    }
    expect(untouched, "slot 1 traffic never alters any entry in slot 0's partition");
  }

  // 8c. zero-copy Tip -> Mark promotion (free mark slot, full mark tier, and mid-copy exception safety)
  {
    gs::SnapPool pool(gs::pool_entries(2, cfg), 2, cfg);
    std::vector<std::int64_t> dev_pos(20, -1);
    int copies = 0;
    auto take = [&](int o, std::int64_t pos, gs::SnapTier tier) {
      const auto t = pool.plan(o, pos, tier);
      if (t.entry >= 0 && t.copy) {
        pool.release(t.entry);
        dev_pos[static_cast<std::size_t>(t.entry)] = pos;
        ++copies;
      }
      pool.commit(t, o, pos, tier);
      return t;
    };
    take(0, 185, gs::SnapTier::root);
    take(0, 99385, gs::SnapTier::root);
    take(0, 101000, gs::SnapTier::tip);
    const auto t_prom_cand = take(0, 135000, gs::SnapTier::tip);  // >= 99385 + 32768
    // Turn 3: oldest tip 101000 is within stride of 99385 -> evicted, NOT promoted.
    const auto t3 = take(0, 138000, gs::SnapTier::tip);
    expect(t3.promote_entry == -1 && pool.count(0, gs::SnapTier::mark) == 0,
           "tip within stride of root is evicted rather than promoted");
    // Turn 4: oldest tip 135000 clears 99385 + 32768 -> promoted in-place with ZERO extra GPU copy!
    const int copies_before = copies;
    const auto t4 = take(0, 140000, gs::SnapTier::tip);
    expect(t4.promote_entry == t_prom_cand.entry && t4.entry != t4.promote_entry && copies == copies_before + 1,
           "aging tip promotes in-place to Mark with zero extra copy");
    expect(pool.entry(t_prom_cand.entry).tier == gs::SnapTier::mark &&
               pool.entry(t_prom_cand.entry).pos == 135000 &&
               dev_pos[static_cast<std::size_t>(t_prom_cand.entry)] == 135000,
           "promoted Mark retains original physical entry and device state");
    expect(pool.count(0, gs::SnapTier::tip) == 2 && pool.entry(pool.best(0, 138000)).pos == 138000 &&
               pool.entry(pool.best(0, 140000)).pos == 140000,
           "both recent tips (138000, 140000) stay resident for 1-turn rollback");

    // Fill the remaining 5 Mark slots via zero-copy Tip promotions, then trigger thinning on the 7th Mark!
    std::int64_t p = 140000;
    int promotions = 1;
    for (int k = 0; k < 20; ++k) {
      p += 20000;
      const auto tk = take(0, p, gs::SnapTier::tip);
      if (tk.promote_entry >= 0) ++promotions;
    }
    expect(promotions >= 8 && pool.count(0, gs::SnapTier::root) == 2 &&
               pool.count(0, gs::SnapTier::mark) == 6 && pool.count(0, gs::SnapTier::tip) == 2,
           "repeated promotions keep 2R+6M+2T bounded while thinning interior marks");
    // Verify rollback anywhere in [100K .. p] never falls past ~90K (no 270K desert!)
    std::int64_t worst_gap = 0;
    for (std::int64_t q = 100000; q <= p; q += 5000) {
      const int idx = pool.best(0, q);
      expect(idx >= 0 && dev_pos[static_cast<std::size_t>(idx)] == pool.entry(idx).pos,
             "restored entry holds matching device position");
      worst_gap = std::max(worst_gap, q - pool.entry(idx).pos);
    }
    expect(worst_gap <= 95000, "bounded max rollback gap across 540K conversation (" + std::to_string(worst_gap) + ")");

    // Mid-copy failure safety: release() without commit() must keep promoted tip intact and counts valid.
    const auto fail_plan = pool.plan(0, p + 40000, gs::SnapTier::tip);
    expect(fail_plan.copy && fail_plan.entry >= 0, "planned copy before simulated failure");
    pool.release(fail_plan.entry);
    dev_pos[static_cast<std::size_t>(fail_plan.entry)] = -1;
    expect(pool.count(0, gs::SnapTier::root) == 2 && pool.count(0, gs::SnapTier::mark) <= 6 &&
               pool.count(0, gs::SnapTier::tip) <= 2,
           "aborted copy after release() preserves all tier invariants");
    if (fail_plan.promote_entry >= 0)
      expect(pool.entry(fail_plan.promote_entry).tier == gs::SnapTier::tip &&
                 pool.entry(fail_plan.promote_entry).pos >= 0,
             "aborted copy leaves unpromoted tip intact");
  }

  // 8d. randomized multi-slot tiered device invariant fuzz (1..4 slots, 1000 trials)
  {
    std::mt19937_64 rng(20261213);
    long long restores = 0, promotions = 0, chunk_marks = 0;
    for (int trial = 0; trial < 1000; ++trial) {
      const int S = 1 + static_cast<int>(rng() % 4);
      gs::SnapConfig tcfg = cfg;
      tcfg.mark_stride = 64;  // small stride so promotions & thinning fire densely
      gs::SnapPool pool(gs::pool_entries(S, tcfg), S, tcfg);
      std::vector<std::vector<int>> hist(static_cast<std::size_t>(S));
      std::vector<std::pair<int, std::vector<int>>> dev(static_cast<std::size_t>(pool.size()), {-1, {}});
      bool ok = true;
      auto check_invariants = [&] {
        for (int o = 0; o < S; ++o) {
          if (pool.count(o, gs::SnapTier::root) > tcfg.roots_per_slot ||
              pool.count(o, gs::SnapTier::mark) > tcfg.marks_per_slot ||
              pool.count(o, gs::SnapTier::tip) > tcfg.tips_per_slot)
            return false;
        }
        for (int i = 0; i < pool.size(); ++i) {
          const auto& e = pool.entry(i);
          if (e.pos < 0) continue;
          const int expected_owner = i / tcfg.entries_per_slot();
          if (e.owner != expected_owner) return false;
          const auto& [owner, held] = dev[static_cast<std::size_t>(i)];
          const auto& h = hist[static_cast<std::size_t>(e.owner)];
          if (owner != e.owner || static_cast<std::int64_t>(held.size()) != e.pos ||
              e.pos > static_cast<std::int64_t>(h.size()) || !std::equal(held.begin(), held.end(), h.begin()))
            return false;
        }
        return true;
      };
      for (int s = 0; s < 300 && ok; ++s) {
        const int o = static_cast<int>(rng() % static_cast<unsigned>(S));
        auto& h = hist[static_cast<std::size_t>(o)];
        const int kind = static_cast<int>(rng() % 100);
        if (kind < 55) {
          const int n = 1 + static_cast<int>(rng() % 48);
          for (int k = 0; k < n; ++k) h.push_back(static_cast<int>(rng() % 11));
          const std::int64_t pos = static_cast<std::int64_t>(h.size());
          gs::SnapTier req = (rng() % 5 == 0) ? gs::SnapTier::root : gs::SnapTier::tip;
          if (req == gs::SnapTier::tip && pool.should_mark_chunk(o, pos) && (rng() % 2 == 0)) {
            req = gs::SnapTier::mark;
            ++chunk_marks;
          }
          const auto t = pool.plan(o, pos, req);
          if (t.promote_entry >= 0) ++promotions;
          if (t.entry >= 0 && t.copy) {
            pool.release(t.entry);
            dev[static_cast<std::size_t>(t.entry)] = {o, h};
          } else if (t.entry >= 0) {
            ok = ok && dev[static_cast<std::size_t>(t.entry)] == std::make_pair(o, h);
          }
          pool.commit(t, o, pos, req);
        } else if (kind < 90) {
          const std::int64_t q = static_cast<std::int64_t>(rng() % (h.size() + 1));
          pool.drop_after(o, q);
          const int b = pool.best(o, q);
          if (b >= 0) {
            const auto& e = pool.entry(b);
            const auto& [owner, held] = dev[static_cast<std::size_t>(b)];
            ok = ok && owner == o && static_cast<std::int64_t>(held.size()) == e.pos &&
                 std::equal(held.begin(), held.end(), h.begin());
            pool.touch(b);
            ++restores;
          }
          h.resize(static_cast<std::size_t>(q));
        } else {
          h.clear();
          pool.forget(o);
        }
        ok = ok && check_invariants();
      }
      expect(ok, "tiered isolation & device invariants, trial " + std::to_string(trial));
      if (!ok) break;
    }
    std::printf("tiered pool fuzz: %lld restores, %lld zero-copy promotions, %lld chunk marks\n",
                restores, promotions, chunk_marks);
    expect(restores > 1000 && promotions > 200 && chunk_marks > 200,
           "tiered fuzz exercises restores, zero-copy promotions, and chunk marks");
  }
}

}  // namespace

int main() {
  header_tests();
  one_slot_differential();
  isolation();
  eviction_rules();
  sizes();
  entry_ring_sizes();
  entry_ring_trip();
  tiered_snapshot_pool();
  std::printf("slot_core_test: %d checks, %d failures -> %s\n", checks, failures, failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
