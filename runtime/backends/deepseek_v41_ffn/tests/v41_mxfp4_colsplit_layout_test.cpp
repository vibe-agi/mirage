// CPU gate of the MXFP4 colsplit4 layout (include/.../mxfp4_colsplit.hpp):
//   - the numbers M2's Python mirror pins (src/mirage/adapters/
//     deepseek_v41_nvfp4_colsplit.py, _check4_mxfp4): per-rank view offsets,
//     payloads, the uniform 5,050,368 B slot, 256-byte aligned views;
//   - pieces are row ranges of the official full block's row-major tensors
//     (weights [N][K/2], UE8M0 scales [N][K/32]); the four ranks' pieces
//     partition every full tensor and tile each rank's payload;
//   - a literal cut of a synthetic full block puts every output row's weight
//     and scale bytes at the documented place.
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace {

namespace mx = mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4;

int failures = 0;
void expect(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what);
  ++failures;
}

void test_numbers() {
  expect(std::strcmp(mx::kernel_id, "deepseek_v41.fp4_routed_expert.colsplit4.v1") == 0 &&
             std::strcmp(mx::layout_id, "mirage.mxfp4.sm121.colsplit4.v1") == 0 &&
             std::strcmp(mx::quantization_id, "fp4-e2m1-ue8m0-group32-v1") == 0,
         "ids");
  constexpr std::array<std::size_t, 6> full{0, 5'898'240, 6'266'880, 12'165'120, 12'533'760, 18'432'000};
  constexpr std::array<std::size_t, 6> wide{0, 1'638'400, 1'740'800, 3'215'360, 3'307'520, 4'945'920};
  constexpr std::array<std::size_t, 6> narrow{0, 1'310'720, 1'392'640, 2'867'200, 2'959'360, 4'270'080};
  for (std::size_t v = 0; v < 6; ++v) {
    expect(mx::full_offset(v) == full[v], "full offsets (plugin.cpp block_offsets)");
    for (std::uint32_t r = 0; r < 4; ++r) {
      expect(mx::view_offset(v, r) == (r < 2 ? wide[v] : narrow[v]), "rank view offsets");
      expect(mx::view_offset(v, r) % 256 == 0, "views 256-byte aligned");
    }
  }
  expect(mx::full_block_bytes == 18'800'640, "full block");
  expect(mx::payload_bytes(0) == 5'048'320 && mx::payload_bytes(1) == 5'048'320 &&
             mx::payload_bytes(2) == 4'352'000 && mx::payload_bytes(3) == 4'352'000,
         "payloads");
  expect(mx::slot_bytes == 5'050'368 && mx::slot_bytes % 4096 == 0, "uniform slot");
  // Rows: W1/W3 640/640/512/512 from 0/640/1280/1792, W2 1280 r (+1280).
  expect(mx::rows(0, 2).first == 1280 && mx::rows(0, 2).second == 512 && mx::rows(2, 3).first == 1792 &&
             mx::rows(1, 3).first == 3840 && mx::rows(1, 3).second == 1280,
         "row ranges");
}

void test_pieces() {
  for (std::size_t v = 0; v < 6; ++v) {
    std::size_t end = mx::full_offset(v);
    for (std::uint32_t r = 0; r < 4; ++r) {
      const auto piece = mx::piece(v, r);
      expect(piece.source == end, "ranks' pieces consecutive in the full tensor");
      end += piece.bytes;
      expect(piece.destination == mx::view_offset(v, r), "piece destination");
    }
    expect(end == mx::full_offset(v) + mx::full_view_bytes(v), "pieces partition the full tensor");
  }
  for (std::uint32_t r = 0; r < 4; ++r) {
    std::size_t at = 0;
    for (std::size_t v = 0; v < 6; ++v) {
      expect(mx::piece(v, r).destination == at, "pieces tile the payload");
      at += mx::piece(v, r).bytes;
    }
    expect(at == mx::payload_bytes(r) && at <= mx::slot_bytes, "payload");
  }
}

void test_cut() {
  std::vector<unsigned char> full(mx::full_block_bytes);
  for (std::size_t i = 0; i < full.size(); ++i) full[i] = static_cast<unsigned char>((i * 131 + (i >> 9)) & 0xff);
  for (std::uint32_t r = 0; r < 4; ++r) {
    const auto block = mx::cut(full.data(), r);
    expect(block.size() == mx::slot_bytes, "cut size");
    for (std::size_t v = 0; v < 6; ++v) {
      const auto [first, count] = mx::rows(v / 2, r);
      const std::size_t row_bytes = mx::row_bytes(v);
      for (std::size_t j = 0; j < count; j += 37)
        expect(std::memcmp(block.data() + mx::view_offset(v, r) + j * row_bytes,
                           full.data() + mx::full_offset(v) + (first + j) * row_bytes, row_bytes) == 0,
               "output row bytes");
    }
    for (std::size_t i = mx::payload_bytes(r); i < block.size(); ++i)
      if (block[i] != 0) {
        expect(false, "zero padding");
        break;
      }
  }
}

}  // namespace

int main() {
  test_numbers();
  test_pieces();
  test_cut();
  if (failures != 0) {
    std::fprintf(stderr, "v41_mxfp4_colsplit_layout_test: %d failures\n", failures);
    return 1;
  }
  std::printf("v41_mxfp4_colsplit_layout_test: PASS\n");
  return 0;
}
