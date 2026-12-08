// Memory M1, gate K-M1 (docs/plans/glm-memory.md section 2.11; the M1 registration in glm-red-snow-native.md): the
// indexer entries' ring pair (cuda/entry_ring.cu: indexer_entry_ring + pool_key_ring) == step.cu's pair
// (indexer_entry + pool_key_step) on a full table, bit for bit, one GPU, no model.
//   1. Sequences driven as the engine drives a slot: spans of R = 1 .. 16 rows (the prefill paths' launches), verify
//      launches of 2 .. 16 rows (8: the joint bank) with a random acceptance and rewrite of the rejected rows, a
//      kOpTruncate inside a verify's pending rows, snapshots (a copy of the slot's ring rows and tags, as snap_copy /
//      prefix_state_copy) followed by more than 32 positions and a restore with the copy, resets; start residues
//      0 .. 3; positions near 0, near 2^20 and near 2^24 - 64, every ring wrap (launch starts at every residue mod
//      32). After every launch pair: the whole pool-key buffers of both arms byte-equal; the ring rows of the
//      committed positions they hold (the last 32 written) == the table's rows, the partial pool's rows tagged with
//      their positions; the error record 0; the slot ring's other DSA layers untouched (the engine's 11-layer
//      allocation, entry_ring.h's offsets). Two slots on two streams (the joint step's banks, 8 rows each) the same.
//      The ring's generality: 16-row rings with launches of <= 13 rows, 64-row rings.
//   2. The negative controls must trip with the exact record {1, layer, position, tag}: split launches (entries at
//      P, P + 16, P + 32 before the pool keys at P; and a one-row overwrite that leaves exactly one stale lane, for
//      each of the pool's lanes 0 .. 3); a
//      restore without the copy after >= 33 positions at residues 1, 2 and 3 (the stale lanes' positions, each found
//      tagged + 32); residue 0 does not trip and its pool keys equal the table arm's.
//   3. Refusals (cudaErrorInvalidValue, nothing launched, no sticky error): ring_rows 24 and 2, a 16-row ring with 16
//      rows, rows 0 and 17; accepted: rows 13 on a 16-row ring, rows 1 on a 4-row ring.
// The table arm sits in a window of the positions a case uses: its row q at window + (q - base) x 257 (the kernels'
// pointer is the window's minus base x 257 elements, in 64-bit address arithmetic), so positions near 2^24 need no
// 8.6 GB table; the kernels see the real positions, tags and pool indices.
// Prints one line per check and "entry_ring_test: PASS" / "entry_ring_test: FAIL"; exit code 0 only on PASS.
//   entry_ring_test [--quick]
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "mirage/backends/glm53_flash/entry_ring.h"
#include "mirage/backends/glm53_flash/step.h"

#define CK(x)                                                                                           \
  do {                                                                                                  \
    const cudaError_t e_ = (x);                                                                         \
    if (e_ != cudaSuccess) {                                                                            \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));           \
      std::exit(2);                                                                                     \
    }                                                                                                   \
  } while (0)

namespace {

namespace er = glm53_entry_ring;
constexpr int kElems = 257;                 // key 128 | gate 128 | valid 1
constexpr int kRowBytes = kElems * 2;
constexpr int kDsa = 11;                    // the engine's slot ring: 11 DSA layers
constexpr int kLayer = 5;                   // the layer the cases drive (the others must stay untouched)
constexpr int kSentinel = 0x5a;             // the slot ring's initial bytes
int failures = 0;
std::mt19937_64 rng(0x6d31ULL);

void check(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}
std::uint16_t bf16_bits(float f) {  // round to nearest even (finite inputs)
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffU + ((u >> 16) & 1U);
  return static_cast<std::uint16_t>(u >> 16);
}
std::uint16_t rand_bf16(double scale) {
  std::normal_distribution<double> n(0.0, scale);
  return bf16_bits(static_cast<float>(n(rng)));
}
void* shifted(void* p, long long bytes_back) {  // p - bytes_back as an address (the window's virtual origin)
  return reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(p) - static_cast<std::uintptr_t>(bytes_back));
}

// One slot in both arms: the table window [base, base + W) and its pool keys, the ring arm's slot allocation
// (entry_ring.h: kDsa layers, the tags, the record) and its pool keys, the step header and the launch inputs.
struct Slot {
  long long base = 0, W = 0;
  int ring_rows = er::kEntryRingRows, layer = kLayer;
  cudaStream_t s = nullptr;
  void *table = nullptr, *pk_ref = nullptr, *pk_new = nullptr, *ring_all = nullptr, *key = nullptr, *gate = nullptr;
  void* ape = nullptr;
  int* state = nullptr;
  size_t pk_bytes = 0, ring_bytes = 0;
  // the kernels' views
  void* table_v() const { return shifted(table, base * kRowBytes); }
  void* pk_ref_v() const { return shifted(pk_ref, base / 4 * 256); }
  void* pk_new_v() const { return shifted(pk_new, base / 4 * 256); }
  void* ring() const { return static_cast<char*>(ring_all) + static_cast<size_t>(layer) * er::layer_bytes(ring_rows); }
  int* tags() const {
    return reinterpret_cast<int*>(static_cast<char*>(ring_all) + er::tags_offset(kDsa, ring_rows)) +
           static_cast<size_t>(layer) * ring_rows;
  }
  int* err() const { return reinterpret_cast<int*>(static_cast<char*>(ring_all) + er::entry_ring_copy_bytes(kDsa, ring_rows)); }
  // host bookkeeping
  long long dev = 0;       // the committed position
  long long written = 0;   // one past the highest position written since the last reset
  std::vector<std::uint8_t> ring_init;
};

Slot make_slot(long long base, long long W, int ring_rows, const std::vector<std::uint16_t>& ape, cudaStream_t s) {
  Slot x;
  x.base = base;
  x.W = W;
  x.ring_rows = ring_rows;
  x.s = s;
  x.dev = x.written = base;
  CK(cudaMalloc(&x.table, static_cast<size_t>(W) * kRowBytes));
  x.pk_bytes = static_cast<size_t>(W / 4 + 8) * 256;
  CK(cudaMalloc(&x.pk_ref, x.pk_bytes));
  CK(cudaMalloc(&x.pk_new, x.pk_bytes));
  x.ring_bytes = er::entry_ring_bytes(kDsa, ring_rows);
  CK(cudaMalloc(&x.ring_all, x.ring_bytes));
  CK(cudaMalloc(&x.key, 16 * 128 * 2));
  CK(cudaMalloc(&x.gate, 16 * 128 * 2));
  CK(cudaMalloc(&x.ape, 4 * 128 * 2));
  CK(cudaMalloc(&x.state, 32 * 4));
  // the same garbage in both pool-key buffers (a write outside the reference's footprint differs), the table's
  // rows random (never read before written), the slot ring the sentinel bytes
  std::vector<std::uint16_t> g(x.pk_bytes / 2);
  for (auto& v : g) v = static_cast<std::uint16_t>(rng());
  CK(cudaMemcpy(x.pk_ref, g.data(), x.pk_bytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(x.pk_new, g.data(), x.pk_bytes, cudaMemcpyHostToDevice));
  std::vector<std::uint16_t> t(static_cast<size_t>(W) * kElems);
  for (auto& v : t) v = static_cast<std::uint16_t>(rng());
  CK(cudaMemcpy(x.table, t.data(), t.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(x.ring_all, kSentinel, x.ring_bytes));
  CK(cudaMemset(x.err(), 0, er::kErrWords * 4));
  x.ring_init.assign(x.ring_bytes, kSentinel);
  std::memset(x.ring_init.data() + er::entry_ring_copy_bytes(kDsa, ring_rows), 0, er::kErrWords * 4);
  CK(cudaMemcpy(x.ape, ape.data(), 4 * 128 * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(x.state, 0, 32 * 4));
  return x;
}
void free_slot(Slot& x) {
  for (void* p : {x.table, x.pk_ref, x.pk_new, x.ring_all, x.key, x.gate, x.ape, static_cast<void*>(x.state)})
    CK(cudaFree(p));
}

// The launch inputs: R rows of key / gate (random; scale varies so the logits span exp's range), the header at P.
void stage(Slot& x, long long P, int R) {
  const double scale = std::uniform_real_distribution<double>(0.05, 6.0)(rng);
  std::vector<std::uint16_t> k(static_cast<size_t>(R) * 128), g(static_cast<size_t>(R) * 128);
  for (auto& v : k) v = rand_bf16(scale);
  for (auto& v : g) v = rand_bf16(scale);
  int st[32] = {};
  st[1] = static_cast<int>(P);
  CK(cudaMemcpyAsync(x.key, k.data(), k.size() * 2, cudaMemcpyHostToDevice, x.s));
  CK(cudaMemcpyAsync(x.gate, g.data(), g.size() * 2, cudaMemcpyHostToDevice, x.s));
  CK(cudaMemcpyAsync(x.state, st, sizeof st, cudaMemcpyHostToDevice, x.s));
}
void launch_ref(Slot& x, int R) {
  CK(mirage_glm53_indexer_entry_rows(x.key, x.gate, R, x.state, x.table_v(), x.s));
  CK(mirage_glm53_pool_key_rows(x.table_v(), x.ape, R, x.state, x.pk_ref_v(), x.s));
}
void launch_ring(Slot& x, int R) {
  CK(mirage_glm53_indexer_entry_ring_rows(x.key, x.gate, R, x.state, x.ring(), x.tags(), x.ring_rows, x.s));
  CK(mirage_glm53_pool_key_ring_rows(x.ring(), x.ape, R, x.state, x.pk_new_v(), x.tags(), x.ring_rows, x.err(),
                                     x.layer, x.s));
}

// The checks after a launch pair (the stream synchronized): what the registration lists, with the ring's exact
// contract -- a ring row holds the latest write of its position class; for a committed position (< dev) that is the
// table's row; the partial pool's rows hold their own positions.
struct Tally {
  long long launches = 0, checks_failed = 0, pk_diff = 0, ring_diff = 0, tag_bad = 0, err_set = 0, other_layers = 0;
  std::vector<long long> by_rows = std::vector<long long>(17, 0);
  std::vector<long long> start_mod32 = std::vector<long long>(64, 0);
};
std::string err_text(const int* e) {
  return "{" + std::to_string(e[0]) + ", " + std::to_string(e[1]) + ", " + std::to_string(e[2]) + ", " +
         std::to_string(e[3]) + "}";
}
bool check_slot(Slot& x, Tally& t, const char* where) {
  CK(cudaStreamSynchronize(x.s));
  std::vector<std::uint8_t> a(x.pk_bytes), b(x.pk_bytes), ring(x.ring_bytes);
  CK(cudaMemcpy(a.data(), x.pk_ref, x.pk_bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(b.data(), x.pk_new, x.pk_bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ring.data(), x.ring_all, x.ring_bytes, cudaMemcpyDeviceToHost));
  bool ok = true;
  if (a != b) { ++t.pk_diff; ok = false; }
  const size_t lb = er::layer_bytes(x.ring_rows), to = er::tags_offset(kDsa, x.ring_rows);
  const int* tags = reinterpret_cast<const int*>(ring.data() + to) + static_cast<size_t>(x.layer) * x.ring_rows;
  const std::uint8_t* rows = ring.data() + static_cast<size_t>(x.layer) * lb;
  const int* err = reinterpret_cast<const int*>(ring.data() + er::entry_ring_copy_bytes(kDsa, x.ring_rows));
  if (err[0] || err[1] || err[2] || err[3]) { ++t.err_set; ok = false; }
  // the table rows the ring's committed positions can name: the ring holds the latest write of each class, so its
  // committed positions lie in [dev - ring_rows, dev) (after a kOpTruncate or a restore too); a margin of 16
  const long long lo = std::max(x.base, x.dev - x.ring_rows - 16), hi = x.dev;
  std::vector<std::uint8_t> tab(static_cast<size_t>(hi - lo) * kRowBytes);
  if (hi > lo)
    CK(cudaMemcpy(tab.data(), static_cast<char*>(x.table) + (lo - x.base) * kRowBytes, tab.size(), cudaMemcpyDeviceToHost));
  for (int i = 0; i < x.ring_rows; ++i) {
    const long long q = tags[i];
    if (q < x.base || q >= x.dev) continue;  // never written here, or a speculative row past the committed position
    if (q < lo || (q & (x.ring_rows - 1)) != i) { ++t.ring_diff; ok = false; continue; }
    if (std::memcmp(rows + static_cast<size_t>(i) * kRowBytes, tab.data() + (q - lo) * kRowBytes, kRowBytes) != 0) {
      ++t.ring_diff;
      ok = false;
    }
  }
  for (long long q = x.dev / 4 * 4; q < x.dev; ++q)  // the partial pool: its rows hold their own positions
    if (q >= x.base && tags[q & (x.ring_rows - 1)] != q) { ++t.tag_bad; ok = false; }
  // every other layer's rows and tags, the bytes past the copy (the record aside): the sentinel
  for (int l = 0; l < kDsa; ++l) {
    if (l == x.layer) continue;
    if (std::memcmp(ring.data() + static_cast<size_t>(l) * lb, x.ring_init.data() + static_cast<size_t>(l) * lb, lb) ||
        std::memcmp(ring.data() + to + static_cast<size_t>(l) * x.ring_rows * 4,
                    x.ring_init.data() + to + static_cast<size_t>(l) * x.ring_rows * 4,
                    static_cast<size_t>(x.ring_rows) * 4)) {
      ++t.other_layers;
      ok = false;
    }
  }
  if (!ok) {
    ++t.checks_failed;
    if (t.checks_failed <= 5)
      std::printf("      first failures: %s at dev %lld written %lld (record %s)\n", where, x.dev, x.written,
                  err_text(err).c_str());
  }
  return ok;
}

// One launch pair at the committed position: R rows, `commit` of them committed (a verify's accepted rows).
void step(Slot& x, Tally& t, int R, int commit) {
  stage(x, x.dev, R);
  launch_ref(x, R);
  launch_ring(x, R);
  ++t.launches;
  ++t.by_rows[static_cast<size_t>(R)];
  ++t.start_mod32[static_cast<size_t>(x.dev % 32)];
  x.written = std::max(x.written, x.dev + R);
  x.dev += commit;
}

// A ring snapshot: the slot ring's rows and tags (entry_ring_copy_bytes: what snap_copy / prefix_state_copy copy).
struct Snap {
  long long at = -1, written = 0;
  void* buf = nullptr;
};
void snap_take(Slot& x, Snap& p) {
  if (!p.buf) CK(cudaMalloc(&p.buf, er::entry_ring_copy_bytes(kDsa, x.ring_rows)));
  CK(cudaMemcpyAsync(p.buf, x.ring_all, er::entry_ring_copy_bytes(kDsa, x.ring_rows), cudaMemcpyDeviceToDevice, x.s));
  p.at = x.dev;
  p.written = x.written;
}
void snap_restore(Slot& x, const Snap& p, bool copy) {
  if (copy)
    CK(cudaMemcpyAsync(x.ring_all, p.buf, er::entry_ring_copy_bytes(kDsa, x.ring_rows), cudaMemcpyDeviceToDevice, x.s));
  x.dev = p.at;
}

struct Coverage {
  long long restores_far[4] = {0, 0, 0, 0}, restores_near[4] = {0, 0, 0, 0}, truncates = 0, resets = 0, verifies = 0;
};

// A random sequence on one slot, the engine's control in miniature (GlmSlot: spans / verify / kOpTruncate /
// kOpSnapshot / kOpRestore / kOpReset; snapshots only after a prefill, with nothing pending).
void drive(Slot& x, Tally& t, Coverage& cov, int ops, int max_rows, int start_residue) {
  std::uniform_int_distribution<int> pct(0, 99);
  std::vector<Snap> snaps(4);
  long long last_verify_at = -1, last_verify_dev = -1;
  if (start_residue > 0) {
    step(x, t, start_residue, start_residue);
    check_slot(x, t, "setup");
  }
  for (int op = 0; op < ops; ++op) {
    if (x.written + 16 > x.base + x.W) {  // the window's end: back to its start (kOpReset)
      x.dev = x.written = x.base;
      CK(cudaMemsetAsync(x.err(), 0, er::kErrWords * 4, x.s));
      for (Snap& p : snaps) p.at = -1;
      ++cov.resets;
      last_verify_at = -1;
      continue;
    }
    const int r = pct(rng);
    if (r < 35) {  // a prefill command: spans or a chunk's sub-spans, 1 .. max_rows rows each
      int n = 1 + static_cast<int>(rng() % 60);
      if (pct(rng) < 10) n += 100 + static_cast<int>(rng() % 200);
      n = static_cast<int>(std::min<long long>(n, x.base + x.W - 16 - x.written));
      const bool chunk = pct(rng) < 50;
      while (n > 0) {
        const int R = chunk ? std::min(n, max_rows) : (n >= max_rows ? max_rows : 1);
        step(x, t, R, R);
        check_slot(x, t, chunk ? "chunk sub-span" : "span");
        n -= R;
      }
      last_verify_at = -1;
      if (pct(rng) < 50) {  // a rollback point: a snapshot (refresh if one is at this position)
        Snap& p = snaps[rng() % snaps.size()];
        snap_take(x, p);
      }
    } else if (r < 75) {  // a verify: R rows, k commit; the session may take fewer (pending rows stay)
      const int widths[] = {2, 3, 4, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16};
      int R = widths[rng() % (sizeof widths / sizeof widths[0])];
      R = std::min(R, max_rows);
      R = std::max(R, 2);
      const int k = 1 + static_cast<int>(rng() % R);
      last_verify_at = x.dev;
      step(x, t, R, k);
      last_verify_dev = x.dev;
      ++cov.verifies;
      check_slot(x, t, "verify");
      if (pct(rng) < 40) {  // kOpTruncate inside the verify's pending rows: the history took fewer
        const long long n = last_verify_at + static_cast<long long>(rng() % (last_verify_dev - last_verify_at + 1));
        x.dev = n;
        ++cov.truncates;
        check_slot(x, t, "kOpTruncate");
      }
    } else if (r < 92) {  // kOpRestore from a snapshot at or below the position (positions after it rewritten next)
      Snap* best = nullptr;
      for (Snap& p : snaps)
        if (p.at >= 0 && p.at <= x.dev && (!best || p.at > best->at)) best = &p;
      if (!best) continue;
      const bool far = x.written - best->at > x.ring_rows;  // every ring row rewritten since the copy
      (far ? cov.restores_far : cov.restores_near)[best->at % 4]++;
      snap_restore(x, *best, true);
      // the positions past the restore point are about to hold other tokens: later snapshots go (drop_after)
      for (Snap& p : snaps)
        if (p.at > x.dev) p.at = -1;
      check_slot(x, t, "kOpRestore");
      last_verify_at = -1;
    } else {  // kOpReset: position base, the record cleared, no snapshot left
      x.dev = x.written = x.base;
      CK(cudaMemsetAsync(x.err(), 0, er::kErrWords * 4, x.s));
      for (Snap& p : snaps) p.at = -1;
      ++cov.resets;
      last_verify_at = -1;
      check_slot(x, t, "kOpReset");
    }
  }
  for (Snap& p : snaps)
    if (p.buf) CK(cudaFree(p.buf));
}

// Forced restores: at every residue, after >= 33 positions, with the copy (the random sequences hit them too).
void forced_restores(Slot& x, Tally& t, Coverage& cov) {
  x.dev = x.written = x.base;  // kOpReset first: the window's start
  CK(cudaMemsetAsync(x.err(), 0, er::kErrWords * 4, x.s));
  Snap p;
  for (int res = 0; res < 4; ++res)
    for (int rep = 0; rep < 3; ++rep) {
      while (x.dev % 4 != res) { step(x, t, 1, 1); check_slot(x, t, "forced: align"); }
      snap_take(x, p);
      const long long at = x.dev, adv = 33 + static_cast<long long>(rng() % 40);
      while (x.dev < at + adv) {
        const int R = static_cast<int>(std::min<long long>(16, at + adv - x.dev));
        step(x, t, R, R);
        check_slot(x, t, "forced: advance");
      }
      cov.restores_far[res]++;
      snap_restore(x, p, true);
      check_slot(x, t, "forced: restore");
      step(x, t, 16, 16);
      check_slot(x, t, "forced: after the restore");
    }
  CK(cudaFree(p.buf));
}

// ---------------------------------------------------------------- negative controls (the ring arm alone)
// A fresh slot whose ring holds positions [base, base + n) as written in order (16-row launches from base).
void prefill_ring(Slot& x, long long n) {
  while (x.dev < x.base + n) {
    const int R = static_cast<int>(std::min<long long>(16, x.base + n - x.dev));
    stage(x, x.dev, R);
    launch_ring(x, R);
    x.dev += R;
    x.written = x.dev;
  }
  CK(cudaStreamSynchronize(x.s));
}
void read_err(Slot& x, int* e) {
  CK(cudaStreamSynchronize(x.s));
  CK(cudaMemcpy(e, x.err(), er::kErrWords * 4, cudaMemcpyDeviceToHost));
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  CK(cudaSetDevice(0));
  cudaStream_t s0, s1;
  CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
  std::vector<std::uint16_t> ape(4 * 128);
  for (auto& v : ape) v = rand_bf16(1.0);
  const int ops = quick ? 300 : 1500;

  // ---- 1. the sequences: windows near 0, 2^20 and 2^24 - 64, start residues 0 .. 3
  {
    Tally t;
    Coverage cov;
    const long long bases[] = {0, (1LL << 20) - 2048, (1LL << 24) - 4096};
    for (const long long base : bases)
      for (int res = 0; res < 4; ++res) {
        Slot x = make_slot(base, 4096, er::kEntryRingRows, ape, s0);
        drive(x, t, cov, ops, 16, res);
        forced_restores(x, t, cov);
        free_slot(x);
      }
    bool rows_all = true, mod_all = true;
    for (int R = 1; R <= 16; ++R) rows_all = rows_all && t.by_rows[static_cast<size_t>(R)] > 0;
    for (int m = 0; m < 32; ++m) mod_all = mod_all && t.start_mod32[static_cast<size_t>(m)] > 0;
    bool far_all = true, near_all = true;
    for (int r = 0; r < 4; ++r) { far_all = far_all && cov.restores_far[r] > 0; near_all = near_all && cov.restores_near[r] > 0; }
    std::printf("      %lld launch pairs, %lld verifies, %lld kOpTruncates, %lld resets; restores > 32 back by residue "
                "%lld / %lld / %lld / %lld, within 32: %lld / %lld / %lld / %lld\n", t.launches, cov.verifies,
                cov.truncates, cov.resets, cov.restores_far[0], cov.restores_far[1], cov.restores_far[2],
                cov.restores_far[3], cov.restores_near[0], cov.restores_near[1], cov.restores_near[2],
                cov.restores_near[3]);
    check(t.checks_failed == 0,
          "ring pair == table pair after every launch: pool keys byte-equal (" + std::to_string(t.pk_diff) +
              " differ), ring rows == table rows (" + std::to_string(t.ring_diff) + "), partial-pool tags (" +
              std::to_string(t.tag_bad) + " bad), record 0 (" + std::to_string(t.err_set) +
              " set), other layers untouched (" + std::to_string(t.other_layers) + ")");
    check(rows_all && mod_all && far_all && cov.truncates > 0 && cov.resets > 0,
          "coverage: R = 1 .. 16, launch starts at every residue mod 32, restores > 32 back at residues 0 .. 3, "
          "kOpTruncates, resets");
    check(near_all || quick, "coverage: restores within 32 positions at residues 0 .. 3");
  }
  // ---- 1b. two slots on two streams (the joint step's banks: 8 rows each, its own ring, concurrent)
  {
    Tally t;
    Slot a = make_slot(0, 4096, er::kEntryRingRows, ape, s0), b = make_slot((1LL << 20) - 1024, 4096, er::kEntryRingRows, ape, s1);
    step(a, t, 3, 3);
    step(b, t, 1, 1);
    bool ok = check_slot(a, t, "joint setup") && check_slot(b, t, "joint setup");
    for (int i = 0; i < (quick ? 150 : 600) && a.written + 16 < a.base + a.W && b.written + 16 < b.base + b.W; ++i) {
      const int ka = 1 + static_cast<int>(rng() % 8), kb = 1 + static_cast<int>(rng() % 8);
      step(a, t, 8, ka);  // both banks queued before either is checked
      step(b, t, 8, kb);
      ok = check_slot(a, t, "joint bank 0") && ok;
      ok = check_slot(b, t, "joint bank 1") && ok;
    }
    check(ok && t.checks_failed == 0, "joint banks: two slots, 8-row launches on two streams, each == its table arm (" +
                                          std::to_string(t.launches) + " launch pairs)");
    free_slot(a);
    free_slot(b);
  }
  // ---- 1c. the kernels' generality: a 16-row ring with <= 13 rows, a 64-row ring
  {
    Tally t;
    Coverage cov;
    Slot x = make_slot(4096, 4096, 16, ape, s0);
    drive(x, t, cov, quick ? 150 : 600, 13, 2);
    free_slot(x);
    Slot y = make_slot(8192, 4096, 64, ape, s0);
    drive(y, t, cov, quick ? 150 : 600, 16, 1);
    free_slot(y);
    check(t.checks_failed == 0, "16-row ring (launches <= 13 rows) and 64-row ring == the table arm (" +
                                    std::to_string(t.launches) + " launch pairs)");
  }

  // ---- 2. negative controls
  {  // split launches, the design's example: entries at P, P + 16, P + 32, then the pool keys at P
    Slot x = make_slot(0, 4096, er::kEntryRingRows, ape, s0);
    prefill_ring(x, 1000 + 2);  // P = 1002: residue 2
    const long long P = x.dev;
    for (int i = 0; i < 3; ++i) {
      stage(x, P + 16 * i, 16);
      CK(mirage_glm53_indexer_entry_ring_rows(x.key, x.gate, 16, x.state, x.ring(), x.tags(), x.ring_rows, x.s));
    }
    stage(x, P, 16);
    CK(mirage_glm53_pool_key_ring_rows(x.ring(), x.ape, 16, x.state, x.pk_new_v(), x.tags(), x.ring_rows, x.err(),
                                       x.layer, x.s));
    int e[4];
    read_err(x, e);
    // every pool the 16 rows complete reads positions in [P - 2, P + 16): those < P + 16 were overwritten + 32
    check(e[0] == 1 && e[1] == kLayer && e[2] >= P - 2 && e[2] < P + 16 && e[3] == e[2] + 32,
          "split launches (entries at P, P + 16, P + 32 before the pool keys at P): tripped, record " + err_text(e));
    free_slot(x);
  }
  // split launches, one stale lane, for each of the pool's 4 lanes L (review fix, 2026-11-29: every lane's tag check,
  // not only lane 2's): entries P .. P + 3, then one row at P + 32 + L (ring row (P + L) & 31), then the pool keys at
  // P; the record must name exactly lane L's row
  for (int lane = 0; lane < 4; ++lane) {
    Slot x = make_slot(0, 4096, er::kEntryRingRows, ape, s0);
    prefill_ring(x, 2048);
    const long long P = x.dev;  // a multiple of 4
    stage(x, P, 4);
    CK(mirage_glm53_indexer_entry_ring_rows(x.key, x.gate, 4, x.state, x.ring(), x.tags(), x.ring_rows, x.s));
    stage(x, P + 32 + lane, 1);
    CK(mirage_glm53_indexer_entry_ring_rows(x.key, x.gate, 1, x.state, x.ring(), x.tags(), x.ring_rows, x.s));
    stage(x, P, 4);
    CK(mirage_glm53_pool_key_ring_rows(x.ring(), x.ape, 4, x.state, x.pk_new_v(), x.tags(), x.ring_rows, x.err(),
                                       x.layer, x.s));
    int e[4];
    read_err(x, e);
    check(e[0] == 1 && e[1] == kLayer && e[2] == P + lane && e[3] == P + 32 + lane,
          "split launches with one stale lane (" + std::to_string(lane) + "): the exact record {1, " +
              std::to_string(kLayer) + ", " + std::to_string(P + lane) + ", " + std::to_string(P + 32 + lane) +
              "}: " + err_text(e));
    free_slot(x);
  }
  for (int res = 0; res < 4; ++res) {  // a restore without the copy after >= 33 positions
    for (const long long base : {0LL, (1LL << 24) - 4096}) {
      Slot x = make_slot(base, 4096, er::kEntryRingRows, ape, s0);
      Tally t;
      while ((x.dev - x.base) < 2000 || x.dev % 4 != res) step(x, t, x.dev % 4 != res ? 1 : 16, x.dev % 4 != res ? 1 : 16);
      // (the table arm runs alongside: residue 0's pool keys must still equal it)
      const long long at = x.dev;
      while (x.dev < at + 40) step(x, t, 16, 16);  // 40 positions: every ring row rewritten (16, 16, 8)
      CK(cudaStreamSynchronize(x.s));
      x.dev = at;  // the restore, without the ring's copy
      step(x, t, 16, 16);
      int e[4];
      read_err(x, e);
      std::vector<std::uint8_t> a(x.pk_bytes), b(x.pk_bytes);
      CK(cudaMemcpy(a.data(), x.pk_ref, x.pk_bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), x.pk_new, x.pk_bytes, cudaMemcpyDeviceToHost));
      const long long p0 = at / 4 * 4;
      const std::string where = "restore without the copy at residue " + std::to_string(res) + " (position " +
                                std::to_string(at) + "): ";
      if (res == 0)
        check(e[0] == 0 && e[1] == 0 && e[2] == 0 && e[3] == 0 && a == b,
              where + "no trip, the pool keys equal the table arm's");
      else if (res == 1)
        check(e[0] == 1 && e[1] == kLayer && e[2] == p0 && e[3] == p0 + 32,
              where + "the exact record {1, " + std::to_string(kLayer) + ", " + std::to_string(p0) + ", " +
                  std::to_string(p0 + 32) + "}: " + err_text(e));
      else
        check(e[0] == 1 && e[1] == kLayer && e[2] >= p0 && e[2] < at && e[3] == e[2] + 32,
              where + "tripped on a stale lane (position in [" + std::to_string(p0) + ", " + std::to_string(at) +
                  "), tag = position + 32): " + err_text(e));
      free_slot(x);
    }
  }

  // ---- 3. refusals
  {
    Slot x = make_slot(0, 4096, er::kEntryRingRows, ape, s0);
    stage(x, 100, 16);
    CK(cudaStreamSynchronize(x.s));
    std::vector<std::uint8_t> before(x.ring_bytes), after(x.ring_bytes);
    CK(cudaMemcpy(before.data(), x.ring_all, x.ring_bytes, cudaMemcpyDeviceToHost));
    const int bad[][2] = {{16, 24}, {1, 2}, {16, 16}, {0, 32}, {17, 32}, {2, 4}, {1, 0}};
    bool refused = true;
    for (const auto& b : bad) {
      refused = refused &&
                mirage_glm53_indexer_entry_ring_rows(x.key, x.gate, b[0], x.state, x.ring(), x.tags(), b[1], x.s) ==
                    cudaErrorInvalidValue &&
                mirage_glm53_pool_key_ring_rows(x.ring(), x.ape, b[0], x.state, x.pk_new_v(), x.tags(), b[1], x.err(),
                                                x.layer, x.s) == cudaErrorInvalidValue;
    }
    CK(cudaStreamSynchronize(x.s));
    CK(cudaMemcpy(after.data(), x.ring_all, x.ring_bytes, cudaMemcpyDeviceToHost));
    check(refused && before == after && cudaGetLastError() == cudaSuccess,
          "refused (cudaErrorInvalidValue, nothing launched, no sticky error): ring_rows 24 and 2, 16 rows on a "
          "16-row ring, rows 0 and 17, 2 rows on 4, ring_rows 0");
    Slot y = make_slot(0, 4096, 16, ape, s0);
    Slot z = make_slot(0, 4096, 4, ape, s0);
    stage(y, 0, 13);
    stage(z, 0, 1);
    check(mirage_glm53_indexer_entry_ring_rows(y.key, y.gate, 13, y.state, y.ring(), y.tags(), 16, y.s) == cudaSuccess &&
              mirage_glm53_pool_key_ring_rows(y.ring(), y.ape, 13, y.state, y.pk_new_v(), y.tags(), 16, y.err(),
                                              y.layer, y.s) == cudaSuccess &&
              mirage_glm53_indexer_entry_ring_rows(z.key, z.gate, 1, z.state, z.ring(), z.tags(), 4, z.s) == cudaSuccess &&
              mirage_glm53_pool_key_ring_rows(z.ring(), z.ape, 1, z.state, z.pk_new_v(), z.tags(), 4, z.err(), z.layer,
                                              z.s) == cudaSuccess,
          "accepted: 13 rows on a 16-row ring, 1 row on a 4-row ring");
    CK(cudaStreamSynchronize(y.s));
    CK(cudaStreamSynchronize(z.s));
    free_slot(x);
    free_slot(y);
    free_slot(z);
  }
  CK(cudaDeviceSynchronize());
  std::printf("entry_ring_test: %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
