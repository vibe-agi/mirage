// Mirage L2 Shared SM121a (Blackwell GB10) PTX, Tensor Core & Fused RDMA Staging Primitives.
// Header-only: shared across Kimi K3.1 V2, GLM-5.3-Flash, and future native engines.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

namespace mirage::cuda_core {

// Plain POD descriptor for caller-fused producer+stage RDMA kernels (no verbs/C++ header dependency).
struct RdmaStageView final {
  char* send_ring{};
  std::uint64_t* sizes{};
  std::uint64_t* doorbell{};
  const std::uint64_t* sent{};
  std::uint64_t* seq{};
  const std::uint64_t* abort_word{};
  unsigned* staged{};
  std::uint32_t slots{};
  std::uint64_t max_bytes{};
};

#if defined(__CUDACC__)

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

template <int L2Hint = 0>
__device__ __forceinline__ uint4 ld_stream_v4(const void* p) {
  uint4 v;
  if constexpr (L2Hint == 2) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
  } else if constexpr (L2Hint == 1) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
  } else {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
  }
  return v;
}

__device__ __forceinline__ unsigned ld_stream_u32(const void* p) {
  unsigned v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// L2-cached weight load for expert-loop tiles where multiple token groups reuse the same weights.
__device__ __forceinline__ uint4 ld_l2_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned ld_l2_u32(const void* p) {
  unsigned v;
  asm volatile("ld.global.nc.L2::128B.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, const void* ptr) {
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                  const void* ptr) {
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ std::uint64_t load_sys_u64(const std::uint64_t* p) {
  std::uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void store_relaxed_sys_u64(std::uint64_t* p, std::uint64_t v) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

// Acquire next RdmaFabric send slot inside a fused producer+stage CTA.
// Must be called uniformly by all threads in the CTA; broadcasts `q` via caller's shared word.
__device__ __forceinline__ std::uint64_t rdma_stage_acquire_slot(const RdmaStageView& rv, std::uint64_t bytes,
                                                                 bool is_first_tile, std::uint64_t& s_seq) {
  if (threadIdx.x == 0) {
    const std::uint64_t q = *rv.seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % rv.slots);
    if (q > rv.slots) {
      for (std::uint32_t i = 1; load_sys_u64(rv.sent + slot) + rv.slots < q; ++i)
        if ((i & 1023U) == 0 && load_sys_u64(rv.abort_word)) break;
    }
    s_seq = q;
    if (is_first_tile) store_relaxed_sys_u64(rv.sizes + slot, bytes);
  }
  __syncthreads();
  return s_seq;
}

// Publish one completed producer+stage tile; the last tile (`total_tiles`) advances `*seq` and rings `doorbell`.
__device__ __forceinline__ void rdma_stage_publish_tile(const RdmaStageView& rv, std::uint64_t q,
                                                        unsigned total_tiles) {
  __syncthreads();
  if (total_tiles == 1U) {
    if (threadIdx.x == 0) {
      __threadfence_system();
      *rv.seq = q;
      store_relaxed_sys_u64(rv.doorbell, q);
    }
    return;
  }
  if (threadIdx.x == 0) {
    __threadfence_system();
    if (atomicAdd(rv.staged, 1U) == total_tiles - 1U) {
      __threadfence_system();
      *rv.staged = 0;
      *rv.seq = q;
      store_relaxed_sys_u64(rv.doorbell, q);
    }
  }
}

#endif  // __CUDACC__

}  // namespace mirage::cuda_core
