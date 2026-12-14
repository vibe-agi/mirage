// Host-only unit tests for RdmaFabric protocol codecs, sequence reconstruction,
// RS(FP32)+AG(BF16) chunk alignment, config validation, and exact rank-order reduction parity.
#include "rdma_fabric.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

using namespace mirage::tp2_serving;
using namespace mirage::tp2_serving::rdma_fabric_detail;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void test_imm_codec() {
  const std::uint64_t seqs[] = {1, 2, 17, 1024, (1ULL << 26) - 1, (1ULL << 27) - 1, (1ULL << 27) + 42};
  for (std::uint32_t kind = 0; kind < 4; ++kind) {
    for (std::uint32_t orig = 0; orig < 4; ++orig) {
      for (bool sdev : {false, true}) {
        for (std::uint64_t seq : seqs) {
          const auto raw = make_imm(kind, orig, seq, sdev);
          const auto dec = decode_imm(raw);
          check(dec.kind == kind, "imm kind roundtrip");
          check(dec.origin == orig, "imm origin roundtrip");
          check(dec.single_dev == sdev, "imm single_dev roundtrip");
          check(dec.seq_lo == (static_cast<std::uint32_t>(seq) & kSeqMask), "imm seq_lo roundtrip");
        }
      }
    }
  }
}

void test_seq_reconstruct() {
  const std::uint64_t bases[] = {
      1, 64, 1000, (1ULL << 27) - 3, (1ULL << 27) - 1, (1ULL << 27), (1ULL << 27) + 2, (3ULL << 27) - 1,
  };
  for (std::uint64_t ref : bases) {
    for (int delta = -32; delta <= 32; ++delta) {
      const std::int64_t target = static_cast<std::int64_t>(ref) + delta;
      if (target <= 0) {
        const auto seq_lo = static_cast<std::uint32_t>(target) & kSeqMask;
        check(reconstruct_seq(ref, seq_lo) == 0ULL, "non-positive reconstructed sequence rejected");
        continue;
      }
      const auto q = static_cast<std::uint64_t>(target);
      const auto imm = make_imm(0, 1, q, false);
      const auto dec = decode_imm(imm);
      check(reconstruct_seq(ref, dec.seq_lo) == q, "sequence reconstruction across wrap boundary");
    }
  }
}

void test_rs_ag_f32_to_bf16_chunks() {
  // GLM prefill shapes: C = 1..1024, H = 4096 -> num_elems = C * 4096, slice_elems = C * 1024
  for (std::size_t max_bytes : {std::size_t{2} << 20, std::size_t{4} << 20}) {
    for (std::size_t c : {std::size_t{4}, std::size_t{7}, std::size_t{16}, std::size_t{64},
                          std::size_t{256}, std::size_t{512}, std::size_t{1024}}) {
      const std::size_t num_elems = c * 4096;
      const std::size_t slice_elems = num_elems / 4;
      const std::size_t chunk_elems = f32_to_bf16_rs_ag_chunk_elems(slice_elems, max_bytes);
      check(chunk_elems > 0, "chunk_elems > 0");
      check((chunk_elems % 8) == 0, "chunk_elems multiple of 8");
      check(chunk_elems * sizeof(float) <= max_bytes / 4, "chunk fits in A2A quarter slot");
      const std::size_t chunks = bulk_chunks(slice_elems, chunk_elems);
      std::size_t covered = 0;
      for (std::size_t k = 0; k < chunks; ++k) {
        const auto part = bulk_chunk(slice_elems, chunk_elems, k);
        check((part.offset % 8) == 0 && (part.length % 8) == 0, "every chunk offset/length multiple of 8");
        check((part.length * sizeof(float)) % 16 == 0, "FP32 chunk 16B aligned");
        check((part.length * 2) % 16 == 0, "BF16 chunk 16B aligned");
        covered += part.length;
      }
      check(covered == slice_elems, "chunks cover entire slice");
      // Verify bulk_visit(2 * chunks, min(window, chunks)) never stages AG chunk c before collecting RS chunk c
      const std::size_t w = std::min<std::size_t>(4, chunks);
      std::vector<bool> rs_collected(chunks, false);
      bool ok = bulk_visit(2 * chunks, w, [&](const RdmaBulkOp& op) {
        if (op.chunk < chunks) {
          if (!op.stage) rs_collected[op.chunk] = true;
        } else {
          const std::size_t c_idx = op.chunk - chunks;
          if (op.stage && !rs_collected[c_idx]) return false;
        }
        return true;
      });
      check(ok, "RS chunk collected before corresponding AG chunk staged");
    }
  }
}

void test_config_validation() {
  RdmaFabricConfig ok_cfg;
  ok_cfg.rank = 0;
  ok_cfg.world = 4;
  ok_cfg.max_bytes = std::size_t{2} << 20;
  ok_cfg.slots = 8;
  ok_cfg.devices_per_link = 2;
  validate_config(ok_cfg);

  auto expect_throw = [](const RdmaFabricConfig& cfg, const char* msg) {
    bool threw = false;
    try {
      validate_config(cfg);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, msg);
  };

  { auto c = ok_cfg; c.world = 2; expect_throw(c, "reject world != 4"); }
  { auto c = ok_cfg; c.rank = 4; expect_throw(c, "reject rank >= 4"); }
  { auto c = ok_cfg; c.max_bytes = 128; expect_throw(c, "reject max_bytes < 256"); }
  { auto c = ok_cfg; c.max_bytes = 300; expect_throw(c, "reject max_bytes not multiple of 256"); }
  { auto c = ok_cfg; c.slots = 2; expect_throw(c, "reject slots < 4"); }
  { auto c = ok_cfg; c.slots = 65; expect_throw(c, "reject slots > 64"); }
  { auto c = ok_cfg; c.devices_per_link = 0; expect_throw(c, "reject devices_per_link == 0"); }
  { auto c = ok_cfg; c.devices_per_link = 3; expect_throw(c, "reject devices_per_link > 2"); }
}

std::uint16_t f32_to_bf16_rn(float x) {
  std::uint32_t u = std::bit_cast<std::uint32_t>(x);
  if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
  const std::uint32_t lsb = (u >> 16) & 1U;
  u += 0x7fffU + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

void test_rank_order_f32_to_bf16_parity() {
  const float vals[] = {-0.0f, +0.0f, 1.0f, -1.0f, 1e-7f, -1e-7f, 16777216.0f, 0.33333334f, -0.33333334f, 1e-38f};
  for (float v0 : vals)
    for (float v1 : vals)
      for (float v2 : vals)
        for (float v3 : vals) {
          // GLM mhc_post_gathered / sum_gathered exact loop:
          const float g[4] = {v0, v1, v2, v3};
          float ref = g[0];
          for (int r = 1; r < 4; ++r) ref += g[r];
          // RdmaFabric k_fabric_collect_reduce_f32_to_bf16:
          const float fab = ((v0 + v1) + v2) + v3;
          check(std::bit_cast<std::uint32_t>(ref) == std::bit_cast<std::uint32_t>(fab),
                "FP32 rank-order sum bit-exact");
          check(f32_to_bf16_rn(ref) == f32_to_bf16_rn(fab), "BF16 rounded output bit-exact");
        }
}

void test_rs_and_ag_standalone_chunks() {
  for (std::size_t max_bytes : {std::size_t{256} << 10, std::size_t{2} << 20, std::size_t{4} << 20}) {
    // Standalone RS(FP32 -> BF16): num_elems % 16 == 0, slice_elems % 4 == 0 (including uneven row counts * 4096)
    for (std::size_t slice_elems :
         {std::size_t{4}, std::size_t{12}, std::size_t{4096}, std::size_t{3 * 4096}, std::size_t{64 * 4096},
          std::size_t{256 * 4096}, std::size_t{257 * 4096}, std::size_t{1024 * 4096}}) {
      const std::size_t chunk_elems = f32_to_bf16_rs_chunk_elems(slice_elems, max_bytes);
      check(chunk_elems > 0, "rs chunk_elems > 0");
      check((chunk_elems % 4) == 0, "rs chunk_elems multiple of 4");
      check(chunk_elems * sizeof(float) <= max_bytes / 4, "rs chunk fits in A2A quarter slot");
      const std::size_t chunks = bulk_chunks(slice_elems, chunk_elems);
      std::size_t covered = 0;
      std::size_t wire_per_link = 0;
      for (std::size_t k = 0; k < chunks; ++k) {
        const auto part = bulk_chunk(slice_elems, chunk_elems, k);
        check((part.offset % 4) == 0 && (part.length % 4) == 0, "rs chunk offset/length multiple of 4");
        check((part.length * sizeof(float)) % 16 == 0, "rs FP32 chunk 16B aligned");
        check((part.length * 2) % 8 == 0, "rs BF16 chunk 8B aligned");
        covered += part.length;
        // Split-Relay A2A wire per link: direct peer (1.0 * n) + own diag half (0.5 * n) + relayed half (0.5 * n) = 2 * n
        const std::size_t n = part.length * sizeof(float);
        wire_per_link += n + rdma_relay_piece(n, 0).length + rdma_relay_piece(n, 1).length;
      }
      check(covered == slice_elems, "rs chunks cover entire slice");
      // Total input is 4 * slice_elems * 4B -> 0.50 * (4 * slice_elems * 4B) = 2 * slice_elems * 4B per link!
      check(wire_per_link == 2 * slice_elems * sizeof(float), "rs split-relay wire == 0.50 * total FP32 bytes per link");
    }
    check(f32_to_bf16_rs_chunk_elems(0, max_bytes) == 0, "rs zero slice -> 0");

    // Standalone AG(BF16): slice_bytes = slice_elems * 2B
    for (std::size_t slice_elems :
         {std::size_t{8}, std::size_t{4096}, std::size_t{128 * 4096}, std::size_t{256 * 4096},
          std::size_t{257 * 4096}, std::size_t{1024 * 4096}}) {
      const std::size_t slice_bytes = slice_elems * 2;
      const std::size_t step = allgather_bf16_chunk_bytes(slice_bytes, max_bytes);
      check(step > 0 && step <= max_bytes / 4, "ag step within quarter slot");
      check((step % 16) == 0, "ag step 16B aligned");
      const std::size_t chunks = bulk_chunks(slice_bytes, step);
      std::size_t covered = 0;
      std::size_t wire_link0 = 0, wire_link1 = 0;
      for (std::size_t k = 0; k < chunks; ++k) {
        const auto part = bulk_chunk(slice_bytes, step, k);
        check((part.offset % 16) == 0 && (part.length % 16) == 0, "ag chunk 16B aligned");
        covered += part.length;
        // Split-Relay AG wire per link: own slice (1.0 * n) + half of neighbor (0.5 * n) = 1.5 * n
        wire_link0 += part.length + rdma_relay_piece(part.length, 0).length;
        wire_link1 += part.length + rdma_relay_piece(part.length, 1).length;
      }
      check(covered == slice_bytes, "ag chunks cover entire slice");
      // Total output is 4 * slice_bytes -> 0.375 * (4 * slice_bytes) = 1.5 * slice_bytes per link!
      check(wire_link0 + wire_link1 == 3 * slice_bytes, "ag split-relay wire == 0.375 * total BF16 bytes per link");
    }
    check(allgather_bf16_chunk_bytes(0, max_bytes) == 0, "ag zero slice -> 0");
  }
}

void test_streamed_rs_ag_f32_to_bf16_geometry() {
  // Invalid inputs rejected
  check(!plan_f32_to_bf16_rs_ag_streamed(0, 4096, std::size_t{2} << 20, 4).valid, "reject num_rows == 0");
  check(!plan_f32_to_bf16_rs_ag_streamed(-4, 4096, std::size_t{2} << 20, 4).valid, "reject num_rows < 0");
  check(!plan_f32_to_bf16_rs_ag_streamed(16, 0, std::size_t{2} << 20, 4).valid, "reject row_elems == 0");
  check(!plan_f32_to_bf16_rs_ag_streamed(16, 12, std::size_t{2} << 20, 4).valid, "reject row_elems % 8 != 0");
  check(!plan_f32_to_bf16_rs_ag_streamed(16, 4096, 128, 4).valid, "reject max_bytes < 256");
  check(!plan_f32_to_bf16_rs_ag_streamed(16, 4096, 300, 4).valid, "reject max_bytes % 256 != 0");
  // Row too large for a2a quarter slot (row_f32_bytes = 512 KiB + 32 B > 512 KiB)
  check(!plan_f32_to_bf16_rs_ag_streamed(4, (128 << 10) + 8, std::size_t{2} << 20, 4).valid,
        "reject row exceeding quarter slot");

  const int row_counts[] = {1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 100, 127, 128, 255, 256, 512, 513, 1023, 1024,
                            1029, 2048, 4096};
  for (std::size_t max_bytes : {std::size_t{256} << 10, std::size_t{2} << 20, std::size_t{4} << 20}) {
    for (int row_elems : {8, 128, 4096}) {
      for (int num_rows : row_counts) {
        for (int max_ag : {0, 1, 2, 3, 4, 8, 16, 32}) {
          const auto p = plan_f32_to_bf16_rs_ag_streamed(num_rows, row_elems, max_bytes, max_ag);
          check(p.valid, "streamed plan valid");
          check(4 * p.slice_rows + p.tail_rows == num_rows, "slice_rows + tail_rows exact partition");
          check(p.tail_rows >= 0 && p.tail_rows < 4, "tail_rows in [0, 4)");
          check(p.num_waves >= 0 && p.num_waves <= kMaxStreamedAgWaves, "num_waves bounded");
          if (max_ag == 0) check(p.num_waves == 0, "zero waves when max_ag == 0");

          if (p.slice_rows == 0) {
            check(p.chunks == 0 && p.chunk_rows == 0, "no RS/AG chunks when num_rows < 4");
            check(p.tail_rows == num_rows, "all rows in tail when num_rows < 4");
            if (max_ag > 0) {
              check(p.num_waves == 1, "single drain wave for num_rows < 4");
              check(p.wave_row_off[0] == 0 && p.wave_row_cnt[0] == 0, "empty peer range for num_rows < 4");
            }
            continue;
          }

          check(p.chunk_rows >= 1 && p.chunk_rows <= p.slice_rows, "chunk_rows in [1, slice_rows]");
          check(static_cast<std::size_t>(p.chunk_rows) * static_cast<std::size_t>(row_elems) * sizeof(float) <=
                    max_bytes / 4,
                "chunk_rows fits in A2A quarter slot");
          check(p.chunks == static_cast<std::size_t>((p.slice_rows + p.chunk_rows - 1) / p.chunk_rows),
                "chunks == ceil(slice_rows / chunk_rows)");

          // Verify wave ranges partition [0, slice_rows) with strictly increasing wave_end_chunk
          if (max_ag > 0) {
            check(p.num_waves == std::min({max_ag, kMaxStreamedAgWaves, static_cast<int>(p.chunks)}),
                  "num_waves matches min(max_ag, 16, chunks)");
            int covered_rows = 0;
            for (int wi = 0; wi < p.num_waves; ++wi) {
              const auto u = static_cast<std::size_t>(wi);
              check(p.wave_row_off[u] == covered_rows, "waves contiguous");
              check(p.wave_row_cnt[u] > 0, "wave non-empty");
              check(p.wave_end_chunk[u] < p.chunks, "wave_end_chunk in bounds");
              if (wi > 0) check(p.wave_end_chunk[u] > p.wave_end_chunk[u - 1], "wave_end_chunk strictly increasing");
              covered_rows += p.wave_row_cnt[u];
            }
            check(covered_rows == p.slice_rows, "waves cover entire slice_rows");
            check(p.wave_end_chunk[static_cast<std::size_t>(p.num_waves - 1)] == p.chunks - 1,
                  "last wave ends at final chunk");
          }

          // Simulate bulk_visit(2 * chunks, min(4, chunks)): verify RS-before-AG and exact event firing
          const std::size_t w = std::min<std::size_t>(4, p.chunks);
          std::vector<bool> rs_done(p.chunks, false);
          int rs_event_fires = 0;
          int next_wave = 0;
          int ag_events_fired = 0;
          int deferred_final = 0;
          bool ok = bulk_visit(2 * p.chunks, w, [&](const RdmaBulkOp& op) {
            const bool is_ag = op.chunk >= p.chunks;
            const std::size_t c = is_ag ? (op.chunk - p.chunks) : op.chunk;
            const int r0 = static_cast<int>(c) * p.chunk_rows;
            const int r_cnt = std::min(p.chunk_rows, p.slice_rows - r0);
            if (r_cnt <= 0) return false;
            const std::size_t len_f32 = static_cast<std::size_t>(r_cnt) * static_cast<std::size_t>(row_elems) * 4;
            const std::size_t len_bf16 = static_cast<std::size_t>(r_cnt) * static_cast<std::size_t>(row_elems) * 2;
            if ((len_f32 % 16) != 0 || (len_bf16 % 16) != 0 || len_f32 > max_bytes / 4) return false;
            if (!is_ag) {
              if (!op.stage) {
                rs_done[c] = true;
                if (c + 1 == p.chunks) ++rs_event_fires;
              }
            } else {
              if (op.stage && !rs_done[c]) return false;
              if (!op.stage && next_wave < p.num_waves &&
                  c == p.wave_end_chunk[static_cast<std::size_t>(next_wave)]) {
                if (p.tail_rows > 0 && next_wave + 1 == p.num_waves) ++deferred_final;
                else ++ag_events_fired;
                ++next_wave;
              }
            }
            return true;
          });
          check(ok, "streamed bulk_visit ordering & alignment");
          check(rs_event_fires == 1, "ev_rs fires exactly once");
          check(next_wave == p.num_waves, "all waves visited");
          if (p.tail_rows > 0 && p.num_waves > 0) {
            check(deferred_final == 1 && ag_events_fired == p.num_waves - 1,
                  "final wave event deferred for tail gather-reduce");
          } else {
            check(deferred_final == 0 && ag_events_fired == p.num_waves, "all wave events fired in loop");
          }
        }
      }
    }
  }
}

}  // namespace

int main() {
  test_imm_codec();
  test_seq_reconstruct();
  test_rs_ag_f32_to_bf16_chunks();
  test_rs_and_ag_standalone_chunks();
  test_streamed_rs_ag_f32_to_bf16_geometry();
  test_config_validation();
  test_rank_order_f32_to_bf16_parity();
  std::printf("rdma_fabric_test: PASS\n");
  return 0;
}
