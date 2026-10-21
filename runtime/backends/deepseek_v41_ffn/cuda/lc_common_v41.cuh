#pragma once
// Shared device helpers of the DeepSeek-V4.1 long-context kernels
// (indexer_score_v41.cu, candidates_v41.cu, long_context_v41.cu).
//
// Every rounding step is explicit PTX (add.rn / mul.rn / cvt.rn), so compiler
// flags (FMA contraction, -ftz, fast math) cannot change a result.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mirage_v41_lc {

constexpr int kIndexHeadsTotal = 32;  // index_n_heads; one rank holds 32 / world of them
constexpr int kIndexDim = 128;     // index_head_dim
constexpr int kIndexRowBytes = kIndexDim * 2;
constexpr int kIndexTopK = 512;    // index_topk
constexpr int kBlockSize = 8;      // candidate_block_size
constexpr int kTopBlocks = 2048;   // candidate_topk_blocks
constexpr int kWindow = 128;       // window_size
constexpr unsigned short kBf16NegInf = 0xff80;
constexpr unsigned short kBf16PosInf = 0x7f80;
// TopKTypeConfig<bf16> keys of -inf and +inf, and the key of every NaN.
constexpr unsigned kKeyNegInf = 0x007f;
constexpr unsigned kKeyPosInf = 0xff80;
constexpr unsigned kKeyNaN = 0xffff;

__device__ __forceinline__ unsigned smem_addr(const void* pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int Pending>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending) : "memory");
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float f_add(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_mul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
// cvt.rn.bf16.f32 (what c10::BFloat16(float) compiles to on sm_80+).
__device__ __forceinline__ unsigned short bf16_rn(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float bf16_value(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16);
}
__device__ __forceinline__ bool bf16_nan(unsigned short bits) {
  return (bits & 0x7f80U) == 0x7f80U && (bits & 0x7fU) != 0U;
}
// at::native::TopKTypeConfig<at::BFloat16>::convert: order-preserving key,
// every NaN above +inf, -0 below +0.
__device__ __forceinline__ unsigned topk_key(unsigned short bits) {
  if (bf16_nan(bits)) return kKeyNaN;
  const unsigned mask = (bits & 0x8000U) ? 0xffffU : 0x8000U;
  return (static_cast<unsigned>(bits) ^ mask) & 0xffffU;
}
// torch relu_ (clamp_min(0)): NaN stays NaN, everything below zero becomes 0.
__device__ __forceinline__ float torch_relu(float x) {
  return x > 0.0F ? x : (x != x ? x : 0.0F);
}

// Position of query s: the device cursor (graph replay) or the host value.
__device__ __forceinline__ long long query_position(const std::uint64_t* cursor, long long position,
                                                    int s) {
  return (cursor ? static_cast<long long>(*cursor) : position) + s;
}
// Compressed rows visible to the query at position p (official compress_len
// = (p + 1) // ratio), bounded by the rows the caller has stored.
__device__ __forceinline__ int visible_rows(long long position, int ratio, int rows) {
  const long long c = (position + 1) / ratio;
  return c < rows ? static_cast<int>(c) : rows;
}
// Official decode window list entry i of 128 (get_window_topk_idxs with
// start_pos = p >= 1): slots oldest first, slots still empty are -1, i.e.
// [-1] * (127 - p) + [0 .. p] for p < 127, [(p % 128) + 1 .. 127, 0 .. p % 128]
// after. Position 0 goes through the prefill branch: the single entry [0].
__device__ __forceinline__ int window_entry(long long position, int i) {
  if (position == 0) return i == 0 ? 0 : -1;
  const int slot = static_cast<int>((position % kWindow + 1 + i) % kWindow);
  return slot <= position ? slot : -1;
}

}  // namespace mirage_v41_lc
