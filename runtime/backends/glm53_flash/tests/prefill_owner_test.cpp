// CPU tests of prefill phase 3's row-owner indexer host logic (prefill_owner.h, P3.1 of
// docs/plans/glm-prefill-phase3.md; its section 13, step 2), no GPU. For every command size C of the design's list, at
// world 1 .. 4 (production: 4):
//   1. the switch: a command engages iff C >= the minimum; the minimum's parse refuses anything below 64 or malformed;
//   2. when engaged: the ranks' sub-spans tile [0, nsub) exactly once and every rank owns at least one; each part holds
//      s4 slots (the most any rank owns); each rank's in-place gather input (idx_part_offset, engine.cu gather_lists'
//      pointer) is output + rank x part bytes, the inputs are disjoint and inside the world x part output; every owned
//      sub-span's lists lie inside its owner's input; part bytes are a multiple of 16;
//      the sub-span -> lists-row map is a bijection onto valid rows; c_lists sized for the largest command holds every
//      shorter command's gather;
//   3. lockstep: every rank's gather sequence over a command's DSA layers (count and bytes) is identical;
//   4. the chunk state header (a model of engine.cu chunk_set_state: 8 header words, then `rows` token words of the
//      32-word buffer): loop 1's position writes and loop 2's selections see today's header words for their sub-span,
//      and after the exit re-seed every rank's 32 words equal today's loop's exit bytes; control: the last sub-span's
//      call alone leaves some rank's words different whenever the last sub-span is partial.
// Prints one line per check group and "prefill_owner_test: PASS" / "FAIL"; exit code 0 only on PASS.
// Build (local or build.sh): g++ -O2 -std=c++20 -Ibackend/include backend/tests/prefill_owner_test.cpp
#include "mirage/backends/glm53_flash/prefill_owner.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace o = glm53_owner;

int failures = 0;
long long checks = 0;
void expect(bool ok, const std::string& what) {
  ++checks;
  if (ok) return;
  if (failures < 30) std::printf("  FAIL %s\n", what.c_str());
  ++failures;
}

constexpr int kKw = 2048 + 3;  // GLM-5.3-Flash index_topk + 3: a row's selected tokens
constexpr int kDsaLayers = 11; // the DSA layers of one command (one lists gather each)
const std::vector<int> kSizes = {1, 16, 17, 48, 63, 64, 65, 241, 255, 256, 783, 983, 1000, 1023, 1024, 2864, 3008,
                                 3312, 3344, 4096, 8192};

std::string at(int C, int world) { return " (C " + std::to_string(C) + ", world " + std::to_string(world) + ")"; }

// 1. the switch and its minimum
void test_switch() {
  const int before = failures;
  for (int world = 1; world <= 4; ++world)
    for (int C : kSizes) {
      expect(o::idx_plan(C, world, 64).on == (C >= 64), "engages iff C >= 64" + at(C, world));
      expect(o::idx_plan(C, world, 256).on == (C >= 256), "engages iff C >= 256" + at(C, world));
      expect(o::idx_plan(C, world, 64).nsub == (C + 15) / 16, "nsub" + at(C, world));
    }
  const auto refused = [](const char* v) {
    try {
      (void)o::idx_min_rows(v);
    } catch (const std::runtime_error&) {
      return true;
    }
    return false;
  };
  expect(o::idx_min_rows(nullptr) == 64 && o::idx_min_rows("") == 64, "unset / empty minimum -> 64");
  expect(o::idx_min_rows("64") == 64 && o::idx_min_rows("100") == 100 && o::idx_min_rows("0064") == 64 &&
             o::idx_min_rows("4096") == 4096,
         "valid minimums parse");
  for (const char* bad : {"63", "0", "1", "16", "-64", "64x", "x64", " 64", "64 ", "1e3", "abc", "6.4e1", "9999999999"})
    expect(refused(bad), std::string("minimum '") + bad + "' refused");
  expect(o::kIdxMinRowsFloor == 64, "the floor is 64");
  std::printf("1 the switch (C >= minimum) and the minimum's parse (below 64 / malformed refused): %d failures\n",
              failures - before);
}

// 2. ownership, parts, offsets and the lists-row map of one engaged command
void test_layout() {
  const int before = failures;
  int engaged = 0;
  for (int world = 1; world <= 4; ++world)
    for (int C : kSizes) {
      const o::IdxPlan p = o::idx_plan(C, world, 64);
      if (!p.on) continue;
      ++engaged;
      const std::size_t part = o::idx_part_bytes(p.s4, kKw), all = static_cast<std::size_t>(world) * part;
      expect(part % 16 == 0 && part % 64 == 0, "part bytes a multiple of 16 (and 64)" + at(C, world));
      std::vector<int> owner_of(static_cast<size_t>(p.nsub), -1);
      std::vector<long long> input(static_cast<size_t>(world));  // each rank's gather input, int32 elements in c_lists
      const long long part_elems = static_cast<long long>(part / 4);
      int most = 0;
      for (int r = 0; r < world; ++r) {
        const std::vector<int> mine = o::idx_owned(r, world, p.nsub);
        expect(!mine.empty(), "rank " + std::to_string(r) + " owns a sub-span" + at(C, world));
        most = std::max(most, static_cast<int>(mine.size()));
        expect(std::is_sorted(mine.begin(), mine.end()), "a rank's sub-spans in order" + at(C, world));
        // the in-place gather's input, as engine.cu gather_lists passes it (c_lists + idx_part_offset): the bulk ring
        // gathers in place only when input == output + rank x bytes (rdma_gather.hpp), and the input lies in world x part
        const long long in = o::idx_part_offset(r, p.s4, kKw);
        input[static_cast<size_t>(r)] = in;
        expect(in * 4 == static_cast<long long>(r) * static_cast<long long>(part),
               "rank " + std::to_string(r) + "'s gather input == c_lists + rank x part bytes" + at(C, world));
        expect(in >= 0 && in + part_elems <= static_cast<long long>(all / 4),
               "the rank's gather input inside the gather's output" + at(C, world));
        for (int s : mine) {
          expect(s >= 0 && s < p.nsub && owner_of[static_cast<size_t>(s)] < 0, "sub-span owned once" + at(C, world));
          if (s >= 0 && s < p.nsub) owner_of[static_cast<size_t>(s)] = r;
          expect(o::idx_owner(s, world) == r, "idx_owner agrees with the enumeration" + at(C, world));
          // the sub-span's lists (16 rows of kw) inside the part the gather sends: a selection writes its rank's input
          const long long e0 = o::idx_lists_row(s, world, p.s4) * kKw, e1 = e0 + 16LL * kKw;
          expect(e0 >= in && e1 <= in + part_elems, "lists inside the owner's gather input" + at(C, world));
        }
      }
      for (int r = 1; r < world; ++r)  // the inputs disjoint, in rank order
        expect(input[static_cast<size_t>(r - 1)] + part_elems <= input[static_cast<size_t>(r)],
               "the ranks' gather inputs disjoint" + at(C, world));
      expect(std::count(owner_of.begin(), owner_of.end(), -1) == 0, "sub-spans tile [0, nsub)" + at(C, world));
      expect(most == p.s4, "s4 = the most sub-spans a rank owns" + at(C, world));
      // the sub-span -> lists-row map: a bijection onto valid rows (distinct slots inside world x s4 x 16)
      std::vector<long long> rows;
      for (int s = 0; s < p.nsub; ++s) {
        const long long row = o::idx_lists_row(s, world, p.s4);
        expect(row % 16 == 0 && row >= 0 && row + 16 <= static_cast<long long>(world) * p.s4 * 16,
               "lists row valid" + at(C, world));
        rows.push_back(row);
      }
      std::sort(rows.begin(), rows.end());
      expect(std::adjacent_find(rows.begin(), rows.end()) == rows.end(), "lists rows distinct" + at(C, world));
      // c_lists sized for the largest command (alloc_chunk's C = chunk) holds this command's gather
      const int chunk = C <= 4096 ? 4096 : 8192;
      expect(all <= o::idx_lists_bytes(chunk, world, kKw), "c_lists holds the gather" + at(C, world));
    }
  expect(o::idx_lists_bytes(4096, 4, kKw) == 33603584ULL, "c_lists at C = 4,096: 33.6 MB per rank");
  expect(o::idx_part_bytes(o::idx_plan(4096, 4, 64).s4, kKw) == 8400896ULL, "part at C = 4,096: 8.4 MB");
  std::printf("2 ownership tiles [0, nsub), every rank owns >= 1, parts / offsets disjoint and in range, the lists-row "
              "map a bijection, c_lists covers every command: %d engaged commands, %d failures\n",
              engaged, failures - before);
}

// 3. lockstep: each rank's gather calls over one command (one per DSA layer when engaged; their byte counts)
void test_lockstep() {
  const int before = failures;
  for (int world = 1; world <= 4; ++world)
    for (int C : kSizes)
      for (int min_rows : {64, 256}) {
        std::vector<std::vector<std::size_t>> seq(static_cast<size_t>(world));
        for (int r = 0; r < world; ++r) {
          const o::IdxPlan p = o::idx_plan(C, world, min_rows);  // each rank's own decision, from C alone
          for (int layer = 0; layer < kDsaLayers; ++layer)
            if (p.on) seq[static_cast<size_t>(r)].push_back(o::idx_part_bytes(p.s4, kKw));
        }
        for (int r = 1; r < world; ++r)
          expect(seq[static_cast<size_t>(r)] == seq[0],
                 "rank " + std::to_string(r) + "'s gather sequence" + at(C, world));
        expect(seq[0].size() == (C >= min_rows ? static_cast<size_t>(kDsaLayers) : 0U), "gather count" + at(C, world));
      }
  std::printf("3 every rank's gather sequence (count and bytes) identical: %d failures\n", failures - before);
}

// 4. the chunk state header: a model of chunk_set_state on the 32-word buffer
struct Header {
  std::vector<std::int32_t> w = std::vector<std::int32_t>(32);
  void set(int pos, int n, const std::vector<std::int32_t>& teacher) {  // engine.cu chunk_set_state
    const std::int32_t hdr[8] = {0, pos, 0, pos + n, 0, 0, 0, 0};
    for (int i = 0; i < 8; ++i) w[static_cast<size_t>(i)] = hdr[i];
    for (int i = 0; i < n; ++i) w[static_cast<size_t>(8 + i)] = teacher[static_cast<size_t>(pos + i)];
  }
  bool prefix_equal(const Header& other, int n) const { return std::equal(w.begin(), w.begin() + n, other.w.begin()); }
};

void test_header() {
  const int before = failures;
  int partial = 0, control_seen = 0;
  for (int world = 1; world <= 4; ++world)
    for (int C : kSizes)
      for (int cs : {0, 178, 4096, 131072 - 9000}) {
        const o::IdxPlan p = o::idx_plan(C, world, 64);
        if (!p.on) continue;
        std::vector<std::int32_t> teacher(static_cast<size_t>(cs + C + 16));
        for (size_t i = 0; i < teacher.size(); ++i) teacher[i] = static_cast<std::int32_t>(1000003 * i + 7);
        Header start;
        for (size_t i = 0; i < start.w.size(); ++i) start.w[i] = static_cast<std::int32_t>(0x5a5a0000 + i);  // stale
        // today's loop: one chunk_set_state per sub-span, in order; record what each sub-span's selection sees
        Header today = start;
        std::vector<Header> today_at(static_cast<size_t>(p.nsub));
        for (int s = 0; s < p.nsub; ++s) {
          today.set(cs + s * 16, std::min(16, C - s * 16), teacher);
          today_at[static_cast<size_t>(s)] = today;
        }
        const int last = C - (p.nsub - 1) * 16;
        if (last < 16) ++partial;
        bool control_differs = false;
        for (int r = 0; r < world; ++r) {
          Header h = start;
          for (int s = 0; s < p.nsub; ++s) {  // loop 1: the position writes see today's header for their sub-span
            const int R = std::min(16, C - s * 16);
            h.set(cs + s * 16, R, teacher);
            expect(h.prefix_equal(today_at[static_cast<size_t>(s)], 8 + R), "loop 1's header" + at(C, world));
          }
          for (int s : o::idx_owned(r, world, p.nsub)) {  // loop 2: the selections read the position word (state[1])
            const int R = std::min(16, C - s * 16);
            h.set(cs + s * 16, R, teacher);
            expect(h.prefix_equal(today_at[static_cast<size_t>(s)], 8 + R), "loop 2's header" + at(C, world));
          }
          Header single = h;  // the control: the last sub-span's call alone
          single.set(cs + (p.nsub - 1) * 16, last, teacher);
          if (single.w != today.w) control_differs = true;
          for (const o::SetState& c : o::idx_reseed(C)) h.set(cs + c.off, c.rows, teacher);  // the exit re-seed
          expect(h.w == today.w, "rank " + std::to_string(r) + "'s header after the re-seed == today's exit" +
                                     at(C, world) + " cs " + std::to_string(cs));
        }
        if (last < 16 && world > 1) {
          expect(control_differs, "control: the single call differs somewhere" + at(C, world));
          control_seen += control_differs ? 1 : 0;
        }
      }
  // the re-seed's calls: the last sub-span's, preceded by the second-to-last's when the last is partial
  for (int C : kSizes) {
    const std::vector<o::SetState> v = o::idx_reseed(C);
    const int nsub = (C + 15) / 16, last = C - (nsub - 1) * 16;
    expect(!v.empty() && v.back().off == (nsub - 1) * 16 && v.back().rows == last, "re-seed ends on the last sub-span");
    expect(v.size() == (last < 16 && nsub >= 2 ? 2U : 1U), "re-seed call count");
  }
  std::printf("4 the header after the exit re-seed == today's exit on every rank (loops 1-2 see today's words); "
              "control (the last call alone) differs in %d of the partial-last-sub-span cases at world > 1: %d "
              "failures\n",
              control_seen, failures - before);
  (void)partial;
}

// 5. Track P2: mHC SP & Prefill Overlap group-wave layout (world == 4)
void test_sp_groups() {
  const int before = failures;
  constexpr int kGather = 1024;
  std::vector<int> sizes = kSizes;
  for (int extra : {2, 3, 4, 5, 15, 257, 512, 513, 1025, 1029, 2048, 4095, 4097, 65520}) sizes.push_back(extra);
  for (bool overlap : {false, true}) {
    for (int C : sizes) {
      const int chunk = C <= 1024 ? 1024 : (C <= 4096 ? 4096 : (C <= 8192 ? 8192 : 65520));
      const int s_alloc = o::sp_slice_rows_max(chunk);
      const int c_pad_alloc = o::sp_pad_rows(chunk);
      const int mhcpart_alloc = o::sp_mhcpart_rows(chunk, kGather);
      std::vector<int> owner_of(static_cast<size_t>(C), -1);
      const auto g0_ref = o::sp_groups(C, 0, kGather, overlap);
      expect(!g0_ref.empty(), "sp_groups non-empty (C " + std::to_string(C) + ")");
      if (overlap && (C == 512 || C == 1024 || C == 2048 || C == 4096 || C == 8192))
        expect(g0_ref.size() >= 2U, "overlap creates >= 2 waves (C " + std::to_string(C) + ")");
      for (int r = 0; r < 4; ++r) {
        const auto gs = o::sp_groups(C, r, kGather, overlap);
        expect(gs.size() == g0_ref.size(), "lockstep group count across ranks");
        int local_cursor = 0;
        for (size_t gi = 0; gi < gs.size(); ++gi) {
          const auto& g = gs[gi];
          // Lockstep geometry across ranks
          expect(g.g0 == g0_ref[gi].g0 && g.Rg == g0_ref[gi].Rg && g.Sg == g0_ref[gi].Sg && g.s_off == g0_ref[gi].s_off,
                 "lockstep group geometry across ranks");
          // Alignment for gemm_exact (128-row CTA boundaries) and RS/AG (4-row multiple)
          expect(g.g0 % 128 == 0, "g0 multiple of 128");
          expect(g.Sg >= 1 && g.Sg <= kGather / 4, "Sg in [1, gather_rows/4]");
          expect(g.Sg <= mhcpart_alloc, "Sg fits in c_mhcpart");
          expect(g.s_off == local_cursor, "s_off contiguous");
          expect(g.s_off + g.Sg <= s_alloc, "owned slice fits in c_streams/c_mid");
          expect(g.g0 + 4 * g.Sg <= c_pad_alloc, "padded group fits in c_ain/c_f/c_part/c_dX");
          expect(4 * g.Sg >= g.Rg && 4 * g.Sg - g.Rg < 4, "minimal padding (< 4 rows)");
          expect(g.r_valid >= 0 && g.r_valid <= g.Sg, "r_valid in [0, Sg]");
          for (int k = 0; k < g.r_valid; ++k) {
            const int row = g.r_start + k;
            expect(row >= g.g0 && row < g.g0 + g.Rg && row < C, "owned global row in range");
            if (row >= 0 && row < C) {
              expect(owner_of[static_cast<size_t>(row)] < 0, "row owned by single rank");
              owner_of[static_cast<size_t>(row)] = r;
            }
          }
          local_cursor += g.Sg;
        }
        expect(local_cursor == o::sp_slice_rows_max(C), "sum(Sg) == ceil(C / 4)");
      }
      expect(std::count(owner_of.begin(), owner_of.end(), -1) == 0, "SP groups tile [0, C) exactly once");
    }
  }
  // Verify exact VRAM savings at C = 4096 (H = 4096, HC = 4): c_streams + c_mid + c_mhcpart + post/comb + c_gath
  const size_t full_bytes = 4096ULL * 4 * 4096 * 2 * 2 + 4096ULL * 64 * 25 * 4 + 4096ULL * (4 + 16) * 4 * 2 +
                            1024ULL * 4096 * 2;
  const size_t sp_bytes = static_cast<size_t>(o::sp_slice_rows_max(4096)) * 4 * 4096 * 2 * 2 +
                          static_cast<size_t>(o::sp_mhcpart_rows(4096, kGather)) * 64 * 25 * 4 +
                          static_cast<size_t>(o::sp_slice_rows_max(4096)) * (4 + 16) * 4 * 2 +
                          2ULL * (kGather / 4) * 4096 * 2;
  expect(full_bytes - sp_bytes >= (200ULL << 20), "SP saves >= 200 MiB/rank at C = 4096");
  std::printf("5 mHC SP & overlap group layout (even & uneven C, 128-row alignment, exact tiling, VRAM savings %.2f MiB @ C=4096): %d failures\n",
              static_cast<double>(full_bytes - sp_bytes) / (1024.0 * 1024.0), failures - before);
}

}  // namespace

int main() {
  test_switch();
  test_layout();
  test_lockstep();
  test_header();
  test_sp_groups();
  std::printf("prefill_owner_test: %lld checks, %d failures\n", checks, failures);
  std::printf("prefill_owner_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
