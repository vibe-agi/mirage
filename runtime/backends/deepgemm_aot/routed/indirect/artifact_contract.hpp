#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace mirage::backends::deepgemm_aot::routed::indirect {

struct TmaRecipe final {
  std::array<std::uint64_t, 2> dimensions;
  std::array<std::uint32_t, 2> box;
  std::uint64_t outer_stride_bytes;
  std::uint32_t element_bytes;
  std::uint32_t swizzle_bytes;
};

struct GemmArtifact final {
  const unsigned char* cubin;
  std::size_t cubin_bytes;
  const char* entry;
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t smem_bytes;
  std::array<TmaRecipe, 5> tma;
};

// Eight independent Expert Blocks share one physical 512-row grouped launch.
// W2 output reuses dead W13 storage, but stays disjoint from live A2/SFA2 and
// grouped_layout. This is a private prefix of the existing 12,582,912-byte
// GLM decode workspace; it does not change Package, Plan or Plugin ABI v1.
struct Workspace final {
  static constexpr std::size_t rows = 512;
  static constexpr std::size_t local_rows = 64;
  static constexpr std::size_t a1 = 0;
  static constexpr std::size_t sf1 = 3'145'728;
  static constexpr std::size_t gate_up = 3'170'304;
  static constexpr std::size_t a2 = 7'364'608;
  static constexpr std::size_t sf2 = 8'413'184;
  static constexpr std::size_t indices = 8'421'376;
  static constexpr std::size_t route_rows = 0;
  static constexpr std::size_t bytes = 8'423'424;
};

static_assert(Workspace::sf1 == Workspace::a1 + Workspace::rows * 6'144);
static_assert(Workspace::gate_up == Workspace::sf1 + Workspace::rows * 12 * 4);
static_assert(Workspace::a2 == Workspace::gate_up + Workspace::rows * 4'096 * 2);
static_assert(Workspace::sf2 == Workspace::a2 + Workspace::rows * 2'048);
static_assert(Workspace::indices == Workspace::sf2 + Workspace::rows * 4 * 4);
static_assert(Workspace::bytes == Workspace::indices + Workspace::rows * 4);
static_assert(Workspace::route_rows + Workspace::rows * 6'144 * 2 <=
              Workspace::a2);
static_assert(Workspace::bytes <= 12'582'912);

}  // namespace mirage::backends::deepgemm_aot::routed::indirect
