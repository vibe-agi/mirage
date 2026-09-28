#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace mirage::backends::qwen3_moe_resident::routed_embedded {
struct TmaRecipe {
  std::array<std::uint64_t,2> dimensions;
  std::array<std::uint32_t,2> box;
  std::uint64_t outer_stride_bytes;
  std::uint32_t element_bytes, swizzle_bytes;
};
struct GemmArtifact {
  const unsigned char* cubin;
  const char* entry;
  std::uint32_t n,k,smem_bytes;
  std::array<TmaRecipe,5> tma;
  // Private AOT launch geometry. Legacy retained artifacts remain384 threads;
  // new tile receipts must explicitly bind their compiled launch bound.
  std::uint32_t threads{384};
};
// Workspace stores full TMA footprints, including all padded rows. Gate/up and
// A2 are reused in stream order; the eight unweighted route outputs remain
// separate until ordinal reduction. No model or public ABI lives here.
struct Workspace {
  std::size_t rows, a1=0, sf1, indices, gate_up, a2, sf2, route_rows, bytes;
  constexpr explicit Workspace(std::size_t r)
      : rows(r), sf1(r*2048), indices(sf1+r*4*4), gate_up(indices+r*4),
        a2(gate_up+r*1536*2), sf2(a2+r*768), route_rows(sf2+r*2*4),
        bytes(route_rows+8*r*2048*2) {}
};
// C1024's complete allocation, independent of the actual T and of each Expert's
// padded M. T1 still uses Workspace's original prefix and original kernels.
struct BatchWorkspace {
  static constexpr std::size_t capacity=1024;
  std::size_t quant=0, quant_sf=capacity*2048;
  std::size_t a1=quant_sf+capacity*16, sf1=a1+capacity*2048;
  std::size_t indices=sf1+capacity*16, gate_up=indices+capacity*4;
  std::size_t a2=gate_up+capacity*3072, sf2=a2+capacity*768;
  std::size_t expert_output=sf2+capacity*8, route_rows=expert_output+capacity*4096;
  std::size_t bytes=route_rows+capacity*8*4096;
};
// Private CUDA by-value parameter: the Driver copies it during cuLaunchKernel,
// not asynchronously from borrowed host memory. Valid entries are token-major
// route ordinals in [0,T*8), unused entries are initialized to zero.
struct BatchOrdinals { std::uint16_t values[1024]{}; };
static_assert(sizeof(BatchOrdinals)==2048);
static_assert(sizeof(BatchOrdinals)+6*sizeof(std::uint64_t)+5*sizeof(std::uint32_t)<4096);
// Private C1024/T1 candidate: eight independent Experts share one512-row GEMM.
// It uses a prefix of the existing batch allocation, not a new Package budget.
struct IndirectWorkspace {
  static constexpr std::size_t rows=512,local_rows=64;
  std::size_t a1=0,sf1=1048576,indices=1056768,gate_up=1058816;
  std::size_t a2=2631680,sf2=3024896,route_rows=3028992,bytes=5126144;
};
static_assert(IndirectWorkspace{}.route_rows+512*2048*2==IndirectWorkspace{}.bytes);
static_assert(IndirectWorkspace{}.bytes<=BatchWorkspace{}.bytes);
}  // namespace mirage::backends::qwen3_moe_resident::routed_embedded
