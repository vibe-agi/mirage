// Mirage Kimi K3.1 V2 High-Throughput Dual-Rail RoCE Ring (`world == 4`).
// Supports split-relay AllGather, 3x-less-wire split-relay AllToAll, zero-copy-own
// decode AllReduce (BF16 & exact FP32), 2-phase Ring RS+AG bulk BF16 AllReduce,
// and single-stream CUDA-Graph PDL without external event barriers.
#include "v2_rdma.hpp"
#include "rdma_idle_gate.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <infiniband/verbs.h>

#include <arpa/inet.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mirage::k31::v2 {
namespace {

namespace tp = mirage::tp2_serving;
using BF = __nv_bfloat16;

constexpr std::uint32_t kWorld = 4;
constexpr unsigned kStageThreads = 512;
constexpr unsigned kCollectThreads = 256;
constexpr unsigned kStageMaxBlocks = 16;
constexpr unsigned kCollectMaxBlocks = 48;
constexpr int kRecvDepth = 256;

// Immediate layout (32-bit host order -> htonl on wire):
//   bits 30..31: kind (0=gather, 1=a2a_final, 2=a2a_relay_h0, 3=a2a_relay_h1)
//   bits 28..29: origin (0..3)
//   bit  27:     single_dev (1=sent on device 0 only for tiny decode ops <= 16 KiB, 0=dual-rail)
//   bits  0..26: seq & 0x07ffffff
constexpr unsigned kSeqBits = 27;
constexpr std::uint32_t kSeqMask = (1U << kSeqBits) - 1;
constexpr std::uint32_t kSingleDevBit = 1U << 27;
constexpr std::uint64_t kRelayWr = std::uint64_t{1} << 63;
constexpr std::uint64_t kOpA2ABit = std::uint64_t{1} << 63;

inline std::uint32_t make_imm(std::uint32_t kind, std::uint32_t origin, std::uint64_t seq,
                              bool single_dev = false) noexcept {
  return (kind << 30) | (origin << 28) | (single_dev ? kSingleDevBit : 0U) |
         (static_cast<std::uint32_t>(seq) & kSeqMask);
}

[[noreturn]] void fail_with(const std::string& why) { throw std::runtime_error("V2 RDMA: " + why); }
void require(bool ok, const std::string& why) {
  if (!ok) fail_with(why);
}
void ck_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) fail_with(std::string(what) + ": " + cudaGetErrorString(status));
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}
__device__ __forceinline__ std::uint64_t load_sys(const std::uint64_t* p) {
  std::uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void store_relaxed_sys(std::uint64_t* p, std::uint64_t v) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

// Wave-6C 1-Warp SM-Free Bulk RDMA Wait Kernels:
// Occupy ONLY 1 warp on 1 SM (leaving 47.9/48 = 99.5% of GB10 SMs FREE for concurrent cuBLAS/prefill!)
// instead of spinning all 48 CTAs of k_v2_collect_* on high-priority bulk_stream!
__global__ void __launch_bounds__(32)
k_v2_wait_recv_flags(const std::uint64_t* flags, const std::uint64_t* seq, std::uint64_t lag,
                     std::uint32_t rank, std::uint32_t slots, const std::uint64_t* abort_word) {
  const std::uint64_t q = *seq - lag;
  const auto slot = static_cast<std::uint32_t>(q % slots);
  if (threadIdx.x < kWorld && threadIdx.x != rank) {
    for (std::uint32_t i = 1; load_sys(flags + static_cast<std::size_t>(slot) * kWorld + threadIdx.x) < q; ++i)
      if ((i & 1023U) == 0 && load_sys(abort_word)) break;
  }
}

__global__ void __launch_bounds__(32)
k_v2_wait_sent_slot(const std::uint64_t* sent, const std::uint64_t* seq, std::uint32_t slots,
                    const std::uint64_t* abort_word) {
  if (threadIdx.x == 0) {
    const std::uint64_t q = *seq + 1;
    if (q > slots) {
      const auto slot = static_cast<std::uint32_t>(q % slots);
      for (std::uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i)
        if ((i & 1023U) == 0 && load_sys(abort_word)) break;
    }
  }
}

// ---------------------------------------------------------------------------
// Staging Kernels (Gather & AllToAll)
// ---------------------------------------------------------------------------

template <class Unit>
__global__ void __launch_bounds__(kStageThreads)
k_v2_stage_gather(const Unit* __restrict__ src, std::size_t units, std::uint64_t bytes,
                  char* send_ring, std::uint64_t* sizes, std::uint64_t* doorbell,
                  const std::uint64_t* sent, std::uint64_t* seq, std::uint32_t slots,
                  std::uint64_t max_bytes, const std::uint64_t* abort_word, unsigned* staged,
                  Unit* __restrict__ own) {
  pdl_wait();
  __shared__ std::uint64_t s_seq;
  __shared__ int s_last;
  if (threadIdx.x == 0) {
    const std::uint64_t q = *seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % slots);
    if (q > slots)
      for (std::uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i)
        if ((i & 1023U) == 0 && load_sys(abort_word)) break;
    s_seq = q;
    if (blockIdx.x == 0) store_relaxed_sys(sizes + slot, bytes);
  }
  __syncthreads();
  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % slots);
  Unit* dst = reinterpret_cast<Unit*>(send_ring + static_cast<std::size_t>(slot) * max_bytes);
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::size_t i = first; i < units; i += stride) dst[i] = src[i];
  __syncthreads();
  if (gridDim.x == 1) {
    if (threadIdx.x == 0) {
      __threadfence_system();
      *seq = q;
      store_relaxed_sys(doorbell, q);
    }
    if (own != nullptr) {
      __syncthreads();
      for (std::size_t i = first; i < units; i += stride) own[i] = src[i];
    }
  } else {
    if (threadIdx.x == 0) {
      __threadfence_system();
      s_last = atomicAdd(staged, 1U) == gridDim.x - 1;
    }
    __syncthreads();
    if (threadIdx.x == 0 && s_last) {
      __threadfence_system();
      *staged = 0;
      *seq = q;
      store_relaxed_sys(doorbell, q);
    }
    if (own != nullptr) {
      if (s_last) __syncthreads();
      for (std::size_t i = first; i < units; i += stride) own[i] = src[i];
    }
  }
}

// Stage 3 peer slices [d != rank] of length `chunk_units` (uint4) at `src + d * slice_stride_u + off_u`
// into `send_ring[slot * max_bytes + d * chunk_bytes]`, ring doorbell with `chunk_bytes | kOpA2ABit`,
// and optionally copy own slice (`d == rank`) into `own` behind the doorbell.
__global__ void __launch_bounds__(kStageThreads)
k_v2_stage_a2a(const uint4* __restrict__ src, std::size_t chunk_units, std::size_t slice_stride_u,
               std::size_t off_u, std::uint64_t chunk_bytes, std::uint32_t rank,
               char* send_ring, std::uint64_t* sizes, std::uint64_t* doorbell,
               const std::uint64_t* sent, std::uint64_t* seq, std::uint32_t slots,
               std::uint64_t max_bytes, const std::uint64_t* abort_word, unsigned* staged,
               uint4* __restrict__ own) {
  pdl_wait();
  __shared__ std::uint64_t s_seq;
  __shared__ int s_last;
  if (threadIdx.x == 0) {
    const std::uint64_t q = *seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % slots);
    if (q > slots)
      for (std::uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i)
        if ((i & 1023U) == 0 && load_sys(abort_word)) break;
    s_seq = q;
    if (blockIdx.x == 0) store_relaxed_sys(sizes + slot, chunk_bytes | kOpA2ABit);
  }
  __syncthreads();
  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % slots);
  uint4* dst_base = reinterpret_cast<uint4*>(send_ring + static_cast<std::size_t>(slot) * max_bytes);
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::uint32_t d = 0; d < kWorld; ++d) {
    if (d == rank) continue;
    const uint4* sptr = src + static_cast<std::size_t>(d) * slice_stride_u + off_u;
    uint4* dptr = dst_base + static_cast<std::size_t>(d) * chunk_units;
    for (std::size_t i = first; i < chunk_units; i += stride) dptr[i] = sptr[i];
  }
  __syncthreads();
  if (gridDim.x == 1) {
    if (threadIdx.x == 0) {
      __threadfence_system();
      *seq = q;
      store_relaxed_sys(doorbell, q);
    }
    if (own != nullptr) {
      __syncthreads();
      const uint4* sptr = src + static_cast<std::size_t>(rank) * slice_stride_u + off_u;
      for (std::size_t i = first; i < chunk_units; i += stride) own[i] = sptr[i];
    }
  } else {
    if (threadIdx.x == 0) {
      __threadfence_system();
      s_last = atomicAdd(staged, 1U) == gridDim.x - 1;
    }
    __syncthreads();
    if (threadIdx.x == 0 && s_last) {
      __threadfence_system();
      *staged = 0;
      *seq = q;
      store_relaxed_sys(doorbell, q);
    }
    if (own != nullptr) {
      if (s_last) __syncthreads();
      const uint4* sptr = src + static_cast<std::size_t>(rank) * slice_stride_u + off_u;
      for (std::size_t i = first; i < chunk_units; i += stride) own[i] = sptr[i];
    }
  }
}

// ---------------------------------------------------------------------------
// Collecting Kernels (Gather/A2A Copy, Fused BF16 Reduce, Fused Exact FP32 Reduce)
// ---------------------------------------------------------------------------

template <class Unit>
__global__ void __launch_bounds__(kCollectThreads)
k_v2_collect_copy(Unit* __restrict__ dst, std::size_t units, std::size_t origin_stride,
                  const char* recv_ring, const std::uint64_t* flags, const std::uint64_t* seq,
                  std::uint64_t lag, std::uint32_t rank, std::uint32_t slots,
                  std::uint64_t max_bytes, const std::uint64_t* abort_word) {
  pdl_wait();
  const std::uint64_t q = *seq - lag;
  const auto slot = static_cast<std::uint32_t>(q % slots);
  if (threadIdx.x < kWorld && threadIdx.x != rank)
    for (std::uint32_t i = 1; load_sys(flags + static_cast<std::size_t>(slot) * kWorld + threadIdx.x) < q; ++i)
      if ((i & 1023U) == 0 && load_sys(abort_word)) break;
  __syncthreads();
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    if (p == rank) continue;
    Unit* out = dst + static_cast<std::size_t>(p) * origin_stride;
    const Unit* in =
        reinterpret_cast<const Unit*>(recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * max_bytes);
    for (std::size_t b = first; b < units; b += 4 * stride) {
      Unit v[4] = {};
#pragma unroll
      for (unsigned u = 0; u < 4; ++u)
        if (b + u * stride < units) v[u] = __ldcv(in + b + u * stride);
#pragma unroll
      for (unsigned u = 0; u < 4; ++u)
        if (b + u * stride < units) out[b + u * stride] = v[u];
    }
  }
}

// Wait for 3 peers and sum `own_src` + 3 peers from `recv_ring` in deterministic rank order 0,1,2,3!
// Each `uint4` = 8 BF16 elements (16 bytes).
// OutF32 == false -> writes BF16 (`uint4` -> 8 BF16s) to `dst`.
// OutF32 == true  -> writes FP32 (`2 x float4` -> 8 floats) to `dst`.
template <bool OutF32>
__global__ void __launch_bounds__(kCollectThreads)
k_v2_collect_reduce_bf16(const uint4* __restrict__ own_src, void* __restrict__ dst,
                         std::size_t units_u4, const char* recv_ring, const std::uint64_t* flags,
                         const std::uint64_t* seq, std::uint64_t lag, std::uint32_t rank,
                         std::uint32_t slots, std::uint64_t max_bytes, const std::uint64_t* abort_word) {
  pdl_wait();
  const std::uint64_t q = *seq - lag;
  const auto slot = static_cast<std::uint32_t>(q % slots);
  if (threadIdx.x < kWorld && threadIdx.x != rank)
    for (std::uint32_t i = 1; load_sys(flags + static_cast<std::size_t>(slot) * kWorld + threadIdx.x) < q; ++i)
      if ((i & 1023U) == 0 && load_sys(abort_word)) break;
  __syncthreads();
  const uint4* ptrs[kWorld];
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    ptrs[p] = (p == rank)
                  ? own_src
                  : reinterpret_cast<const uint4*>(recv_ring +
                                                   (static_cast<std::size_t>(slot) * kWorld + p) * max_bytes);
  }
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::size_t i = first; i < units_u4; i += stride) {
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
    for (std::uint32_t p = 0; p < kWorld; ++p) {
      uint4 v = (p == rank) ? ptrs[p][i] : __ldcv(ptrs[p] + i);
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
      float2 f0 = __bfloat1622float2(b[0]);
      float2 f1 = __bfloat1622float2(b[1]);
      float2 f2 = __bfloat1622float2(b[2]);
      float2 f3 = __bfloat1622float2(b[3]);
      s0 += f0.x; s1 += f0.y;
      s2 += f1.x; s3 += f1.y;
      s4 += f2.x; s5 += f2.y;
      s6 += f3.x; s7 += f3.y;
    }
    if constexpr (OutF32) {
      float4* out = static_cast<float4*>(dst);
      out[2 * i + 0] = make_float4(s0, s1, s2, s3);
      out[2 * i + 1] = make_float4(s4, s5, s6, s7);
    } else {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(s0, s1);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(s2, s3);
      __nv_bfloat162 o2 = __floats2bfloat162_rn(s4, s5);
      __nv_bfloat162 o3 = __floats2bfloat162_rn(s6, s7);
      static_cast<uint4*>(dst)[i] = make_uint4(
          *reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1),
          *reinterpret_cast<const unsigned*>(&o2), *reinterpret_cast<const unsigned*>(&o3));
    }
  }
}

// ---------------------------------------------------------------------------
// Verbs & Host Helpers
// ---------------------------------------------------------------------------

struct Nic final {
  std::string name;
  ibv_context* ctx{};
  ibv_pd* pd{};
  ibv_cq* cq{};
  ibv_mr* send{};
  ibv_mr* recv{};
  ibv_qp* qp{};
  std::uint32_t psn{};
  ibv_gid gid{};
  std::uint8_t port{1}, gid_index{};
  ibv_mtu mtu{IBV_MTU_1024};
  std::uint32_t max_inline{0};
};

struct Remote final {
  std::uint64_t recv{};
  std::uint32_t qpn{}, psn{}, rkey{};
  ibv_gid gid{};
};

char* alloc_pinned(std::size_t bytes) {
  void* p = nullptr;
  require(posix_memalign(&p, std::size_t{1} << 16, bytes) == 0 && p != nullptr,
          "no memory for " + std::to_string(bytes) + " pinned bytes");
  std::memset(p, 0, bytes);
  static_cast<void>(mlock(p, bytes));
  ck_cuda(cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable), "cudaHostRegister");
  return static_cast<char*>(p);
}

template <class T>
T* device_alias(T* host) {
  void* d = nullptr;
  ck_cuda(cudaHostGetDevicePointer(&d, const_cast<void*>(static_cast<const void*>(host)), 0),
          "cudaHostGetDevicePointer");
  return static_cast<T*>(d);
}

bool post_recvs(ibv_qp* qp, int count) {
  while (count > 0) {
    constexpr int kBatch = 32;
    const int n = std::min(count, kBatch);
    ibv_recv_wr wrs[kBatch]{};
    for (int i = 0; i < n; ++i) wrs[i].next = (i + 1 < n) ? &wrs[i + 1] : nullptr;
    ibv_recv_wr* bad = nullptr;
    if (ibv_post_recv(qp, &wrs[0], &bad) != 0) return false;
    count -= n;
  }
  return true;
}

std::vector<tp::RdmaAddress> enumerate_addresses() {
  int count = 0;
  ibv_device** list = ibv_get_device_list(&count);
  require(list != nullptr && count > 0, "no RDMA devices");
  std::vector<tp::RdmaAddress> out;
  for (int i = 0; i < count; ++i) {
    const char* name = ibv_get_device_name(list[i]);
    ibv_context* ctx = ibv_open_device(list[i]);
    if (ctx == nullptr || name == nullptr) continue;
    ibv_port_attr port{};
    if (ibv_query_port(ctx, 1, &port) == 0 && port.state == IBV_PORT_ACTIVE &&
        port.link_layer == IBV_LINK_LAYER_ETHERNET) {
      for (int g = 0; g < port.gid_tbl_len; ++g) {
        ibv_gid_entry entry{};
        if (ibv_query_gid_ex(ctx, 1, static_cast<std::uint32_t>(g), &entry, 0) != 0) continue;
        if (entry.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
        const auto* raw = entry.gid.raw;
        bool mapped = raw[10] == 0xff && raw[11] == 0xff;
        for (int k = 0; k < 10; ++k) mapped = mapped && raw[k] == 0;
        if (!mapped) continue;
        tp::RdmaAddress address;
        address.device = name;
        address.port = 1;
        address.gid_index = static_cast<std::uint8_t>(g);
        address.ipv4 = (std::uint32_t{raw[12]} << 24) | (std::uint32_t{raw[13]} << 16) |
                       (std::uint32_t{raw[14]} << 8) | std::uint32_t{raw[15]};
        std::memcpy(address.gid.data(), raw, 16);
        out.push_back(std::move(address));
      }
    }
    ibv_close_device(ctx);
  }
  ibv_free_device_list(list);
  std::sort(out.begin(), out.end(), [](const tp::RdmaAddress& a, const tp::RdmaAddress& b) {
    return a.device != b.device ? a.device < b.device : a.gid_index < b.gid_index;
  });
  return out;
}

void release_nic(Nic& nic) noexcept {
  if (nic.qp) ibv_destroy_qp(nic.qp);
  if (nic.send) ibv_dereg_mr(nic.send);
  if (nic.recv) ibv_dereg_mr(nic.recv);
  if (nic.cq) ibv_destroy_cq(nic.cq);
  if (nic.pd) ibv_dealloc_pd(nic.pd);
  if (nic.ctx) ibv_close_device(nic.ctx);
}

Nic open_nic(const tp::RdmaAddress& address, std::random_device& random, char* send_ring,
             std::size_t send_bytes, char* recv_ring, std::size_t recv_bytes, std::vector<Nic>& partial) {
  int count = 0;
  ibv_device** list = ibv_get_device_list(&count);
  require(list != nullptr && count > 0, "no RDMA devices");
  ibv_device* chosen = nullptr;
  for (int i = 0; i < count; ++i)
    if (address.device == ibv_get_device_name(list[i])) chosen = list[i];
  Nic nic;
  nic.name = address.device;
  nic.ctx = chosen != nullptr ? ibv_open_device(chosen) : nullptr;
  ibv_free_device_list(list);
  require(nic.ctx != nullptr, "cannot open RDMA device " + address.device);
  auto& slot = partial.emplace_back(std::move(nic));
  slot.port = address.port;
  slot.gid_index = address.gid_index;
  slot.pd = ibv_alloc_pd(slot.ctx);
  require(slot.pd != nullptr, "ibv_alloc_pd failed on " + address.device);
  slot.cq = ibv_create_cq(slot.ctx, 4096, nullptr, nullptr, 0);
  require(slot.cq != nullptr, "ibv_create_cq failed on " + address.device);
  slot.send = ibv_reg_mr(slot.pd, send_ring, send_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  require(slot.send != nullptr, "ibv_reg_mr send failed on " + address.device);
  slot.recv = ibv_reg_mr(slot.pd, recv_ring, recv_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  require(slot.recv != nullptr, "ibv_reg_mr recv failed on " + address.device);
  require(ibv_query_gid(slot.ctx, slot.port, slot.gid_index, &slot.gid) == 0 &&
              std::memcmp(slot.gid.raw, address.gid.data(), 16) == 0,
          "GID changed on " + address.device);
  ibv_port_attr port{};
  require(ibv_query_port(slot.ctx, slot.port, &port) == 0 && port.state == IBV_PORT_ACTIVE,
          "port not active on " + address.device);
  slot.mtu = port.active_mtu;
  ibv_qp_init_attr attr{};
  attr.send_cq = slot.cq;
  attr.recv_cq = slot.cq;
  attr.qp_type = IBV_QPT_RC;
  attr.cap.max_send_wr = 512;
  attr.cap.max_recv_wr = kRecvDepth;
  attr.cap.max_send_sge = 1;
  attr.cap.max_recv_sge = 1;
  attr.cap.max_inline_data = 128;
  attr.sq_sig_all = 0;
  slot.qp = ibv_create_qp(slot.pd, &attr);
  if (slot.qp == nullptr) {
    attr.cap.max_inline_data = 0;
    slot.qp = ibv_create_qp(slot.pd, &attr);
  }
  require(slot.qp != nullptr, "ibv_create_qp failed on " + address.device);
  slot.max_inline = attr.cap.max_inline_data;
  ibv_qp_attr init{};
  init.qp_state = IBV_QPS_INIT;
  init.pkey_index = 0;
  init.port_num = slot.port;
  init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
  require(ibv_modify_qp(slot.qp, &init, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
          "QP to INIT failed on " + address.device);
  require(post_recvs(slot.qp, kRecvDepth), "ibv_post_recv failed on " + address.device);
  slot.psn = random() & 0xffffffU;
  Nic done = slot;
  partial.pop_back();
  return done;
}

void bring_up(Nic& nic, const Remote& remote, std::size_t link, std::size_t device) {
  ibv_qp_attr rtr{};
  rtr.qp_state = IBV_QPS_RTR;
  rtr.path_mtu = nic.mtu;
  rtr.dest_qp_num = remote.qpn;
  rtr.rq_psn = remote.psn;
  rtr.max_dest_rd_atomic = 1;
  rtr.min_rnr_timer = 12;
  rtr.ah_attr.is_global = 1;
  rtr.ah_attr.grh.dgid = remote.gid;
  rtr.ah_attr.grh.sgid_index = nic.gid_index;
  rtr.ah_attr.grh.hop_limit = 64;
  rtr.ah_attr.port_num = nic.port;
  require(ibv_modify_qp(nic.qp, &rtr,
                        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                            IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
          "QP to RTR failed (link " + std::to_string(link) + ", dev " + std::to_string(device) + ")");
  ibv_qp_attr rts{};
  rts.qp_state = IBV_QPS_RTS;
  rts.timeout = 14;
  rts.retry_cnt = 7;
  rts.rnr_retry = 7;
  rts.sq_psn = nic.psn;
  rts.max_rd_atomic = 1;
  require(ibv_modify_qp(nic.qp, &rts,
                        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                            IBV_QP_MAX_QP_RD_ATOMIC) == 0,
          "QP to RTS failed (link " + std::to_string(link) + ", dev " + std::to_string(device) + ")");
}

bool post_write(Nic& nic, std::uint32_t lkey, const char* local, std::uint64_t remote_address,
                std::uint32_t rkey, std::uint32_t length, std::uint32_t imm_host, std::uint64_t wr_id) noexcept {
  ibv_sge sge{reinterpret_cast<std::uint64_t>(local), length, lkey};
  ibv_send_wr wr{};
  wr.wr_id = wr_id;
  wr.sg_list = &sge;
  wr.num_sge = length != 0 ? 1 : 0;
  wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr.send_flags = static_cast<unsigned>(IBV_SEND_SIGNALED) |
                  ((length > 0 && length <= nic.max_inline) ? static_cast<unsigned>(IBV_SEND_INLINE) : 0U);
  wr.imm_data = htonl(imm_host);
  wr.wr.rdma.remote_addr = remote_address;
  wr.wr.rdma.rkey = rkey;
  ibv_send_wr* bad = nullptr;
  return ibv_post_send(nic.qp, &wr, &bad) == 0;
}

bool post_write_pair(Nic& nic, std::uint32_t lkey,
                     const char* loc0, std::uint64_t rem0, std::uint32_t rkey, std::uint32_t len0, std::uint32_t imm0,
                     const char* loc1, std::uint64_t rem1, std::uint32_t len1, std::uint32_t imm1,
                     std::uint64_t wr_id) noexcept {
  ibv_sge sges[2]{
      {reinterpret_cast<std::uint64_t>(loc0), len0, lkey},
      {reinterpret_cast<std::uint64_t>(loc1), len1, lkey},
  };
  ibv_send_wr wrs[2]{};
  wrs[0].wr_id = wr_id;
  wrs[0].next = &wrs[1];
  wrs[0].sg_list = &sges[0];
  wrs[0].num_sge = len0 != 0 ? 1 : 0;
  wrs[0].opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wrs[0].send_flags = static_cast<unsigned>(IBV_SEND_SIGNALED) |
                      ((len0 > 0 && len0 <= nic.max_inline) ? static_cast<unsigned>(IBV_SEND_INLINE) : 0U);
  wrs[0].imm_data = htonl(imm0);
  wrs[0].wr.rdma.remote_addr = rem0;
  wrs[0].wr.rdma.rkey = rkey;

  wrs[1].wr_id = wr_id;
  wrs[1].next = nullptr;
  wrs[1].sg_list = &sges[1];
  wrs[1].num_sge = len1 != 0 ? 1 : 0;
  wrs[1].opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wrs[1].send_flags = static_cast<unsigned>(IBV_SEND_SIGNALED) |
                      ((len1 > 0 && len1 <= nic.max_inline) ? static_cast<unsigned>(IBV_SEND_INLINE) : 0U);
  wrs[1].imm_data = htonl(imm1);
  wrs[1].wr.rdma.remote_addr = rem1;
  wrs[1].wr.rdma.rkey = rkey;
  ibv_send_wr* bad = nullptr;
  return ibv_post_send(nic.qp, &wrs[0], &bad) == 0;
}

int proxy_cpu(int configured) {
  if (configured >= 0) return configured;
  const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
  const long chosen = cpus + configured;
  return chosen >= 0 ? static_cast<int>(chosen) : -1;
}

void pin_thread(int cpu) {
  if (cpu < 0) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  static_cast<void>(pthread_setaffinity_np(pthread_self(), sizeof(set), &set));
}

// ---------------------------------------------------------------------------
// Unified World-4 Split-Relay Dual-Rail V2 Ring
// ---------------------------------------------------------------------------
class V2RingImpl final : public V2RdmaRing {
 public:
  explicit V2RingImpl(const V2RdmaConfig& config)
      : config_(config),
        gated_(tp::idle_gated(config.idle_gate, tp::park_bound(config.idle_nap, config.progress_timeout))),
        window_(config.slots / 2) {
    require(config.world == kWorld && config.rank < kWorld, "V2RdmaRing requires world == 4");
    require(config.max_bytes >= 256 && config.max_bytes % 256 == 0, "max_bytes must be a multiple of 256");
    require(config.slots >= 4 && config.slots <= 64, "slots must be 4..64");
    require(config.devices_per_link >= 1 && config.devices_per_link <= 2, "devices_per_link must be 1 or 2");
    const auto slots = config.slots;
    send_bytes_ = slots * config.max_bytes;
    recv_bytes_ = slots * kWorld * config.max_bytes;
    const std::size_t meta_words = slots * kWorld + 1 + 2 * slots + 1;
    meta_bytes_ = ((meta_words * 8) + 4095) / 4096 * 4096;
    send_ring_ = alloc_pinned(send_bytes_);
    recv_ring_ = alloc_pinned(recv_bytes_);
    meta_ = alloc_pinned(meta_bytes_);
    auto* meta = reinterpret_cast<std::uint64_t*>(meta_);
    flags_ = meta;
    doorbell_ = flags_ + slots * kWorld;
    sizes_ = doorbell_ + 1;
    sent_ = sizes_ + slots;
    abort_word_ = sent_ + slots;
    ck_cuda(cudaMalloc(reinterpret_cast<void**>(&seq_), 8), "cudaMalloc seq");
    ck_cuda(cudaMemset(seq_, 0, 8), "cudaMemset seq");
    ck_cuda(cudaMalloc(reinterpret_cast<void**>(&staged_), 8), "cudaMalloc staged");
    ck_cuda(cudaMemset(staged_, 0, 8), "cudaMemset staged");
    ck_cuda(cudaEventCreateWithFlags(&consumed_, cudaEventDisableTiming), "cudaEventCreate");
    send_ring_dev_ = device_alias(send_ring_);
    recv_ring_dev_ = device_alias(recv_ring_);
    flags_dev_ = device_alias(flags_);
    doorbell_dev_ = device_alias(doorbell_);
    sizes_dev_ = device_alias(sizes_);
    sent_dev_ = device_alias(sent_);
    abort_dev_ = device_alias(abort_word_);
    if (const char* pdl_env = std::getenv("MIRAGE_K31_RDMA_PDL"); pdl_env && pdl_env[0] != '\0')
      config_.use_pdl_attr = (pdl_env[0] != '0');
    cpu_ = proxy_cpu(config.cpu);
  }

  ~V2RingImpl() override {
    if (abort_word_ != nullptr) __atomic_store_n(abort_word_, std::uint64_t{1}, __ATOMIC_RELEASE);
    running_.store(false);
    if (gated_) config_.idle_gate->wake_all();
    if (proxy_.joinable()) proxy_.join();
    for (auto& link : nics_)
      for (auto& nic : link) release_nic(nic);
    for (auto& nic : partial_) release_nic(nic);
    if (consumed_) static_cast<void>(cudaEventDestroy(consumed_));
    if (seq_) static_cast<void>(cudaFree(seq_));
    if (staged_) static_cast<void>(cudaFree(staged_));
    for (char* ring : {send_ring_, recv_ring_, meta_}) {
      if (ring == nullptr) continue;
      static_cast<void>(cudaHostUnregister(ring));
      std::free(ring);
    }
  }
  V2RingImpl(const V2RingImpl&) = delete;
  V2RingImpl& operator=(const V2RingImpl&) = delete;

  [[nodiscard]] std::vector<tp::RdmaAddress> addresses() const override { return enumerate_addresses(); }

  [[nodiscard]] std::vector<std::byte> open(const tp::RdmaPlan& plan,
                                            const std::vector<std::vector<tp::RdmaAddress>>& addresses) override {
    require(!opened_, "already open");
    require(plan.world == kWorld && addresses.size() == kWorld && plan.links.size() == kWorld &&
                plan.devices_per_link == config_.devices_per_link,
            "plan mismatch");
    const auto& mine = plan.links[config_.rank];
    require(mine.size() == 2, "world-4 rank must have 2 links");
    plan_ = plan;
    addresses_ = addresses;
    std::random_device random;
    nics_.assign(2, {});
    for (std::size_t link = 0; link < 2; ++link)
      for (std::size_t device = 0; device < plan.devices_per_link; ++device) {
        require(mine[link].devices.size() == plan.devices_per_link, "link devices differ");
        const auto local = mine[link].devices[device].local;
        require(local < addresses[config_.rank].size(), "unknown local address");
        nics_[link].push_back(
            open_nic(addresses[config_.rank][local], random, send_ring_, send_bytes_, recv_ring_, recv_bytes_, partial_));
      }
    tp::rdma_plan_detail::Writer w;
    w.u64(reinterpret_cast<std::uint64_t>(recv_ring_));
    for (const auto& link : nics_)
      for (const auto& nic : link) {
        w.u32(nic.qp->qp_num);
        w.u32(nic.psn);
        w.u32(nic.recv->rkey);
      }
    opened_ = true;
    return w.take();
  }

  void connect(const std::vector<std::vector<std::byte>>& infos) override {
    require(opened_ && !connected_, "open first, connect once");
    require(infos.size() == kWorld, "need 4 infos");
    std::vector<std::uint64_t> recv(kWorld);
    std::vector<std::vector<std::array<std::uint32_t, 3>>> qps(kWorld);
    for (std::uint32_t r = 0; r < kWorld; ++r) {
      tp::rdma_plan_detail::Reader reader(infos[r]);
      recv[r] = reader.u64();
      for (std::size_t n = plan_.links[r].size() * plan_.devices_per_link; n > 0; --n) {
        std::array<std::uint32_t, 3> qp{};
        for (auto& v : qp) v = reader.u32();
        qps[r].push_back(qp);
      }
      require(reader.done(), "trailing bytes in info");
    }
    const auto& mine = plan_.links[config_.rank];
    remote_.assign(2, {});
    for (std::size_t link = 0; link < 2; ++link) {
      const auto peer = mine[link].peer;
      const auto back = plan_.peer_link(config_.rank, peer);
      require(back < plan_.links[peer].size(), "peer missing back link");
      for (std::size_t device = 0; device < plan_.devices_per_link; ++device) {
        const auto& qp = qps[peer].at(back * plan_.devices_per_link + device);
        Remote remote;
        remote.recv = recv[peer];
        remote.qpn = qp[0];
        remote.psn = qp[1];
        remote.rkey = qp[2];
        const auto index = mine[link].devices[device].peer;
        require(index < addresses_[peer].size(), "unknown peer address");
        std::memcpy(remote.gid.raw, addresses_[peer][index].gid.data(), 16);
        remote_[link].push_back(remote);
        bring_up(nics_[link][device], remote, link, device);
      }
    }
    connected_ = true;
  }

  void start() override {
    require(connected_ && !running_.load() && !started_, "connect first, start once");
    running_.store(true);
    proxy_ = std::thread([this] {
      if (gated_) proxy_loop<true>();
      else proxy_loop<false>();
    });
    started_ = true;
  }

  // ---- Stream ordering helper (PDL-aware, zero external events on single-stream capture!) ----
  bool sync_before(cudaStream_t s, bool& capturing, bool& lazy) noexcept {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &capture) != cudaSuccess) return false;
    capturing = (capture != cudaStreamCaptureStatusNone);
    // In single-stream PDL mode, both eager same-stream calls AND captures on the same stream
    // skip consumed_ event nodes completely so hardware PDL stays active across RDMA barriers!
    lazy = config_.single_stream_pdl && (!capturing || last_stream_ == nullptr || last_stream_ == s);
    if (lazy) {
      if (s != last_stream_) {
        if (last_stream_ != nullptr && !capturing) {
          if (cudaEventRecordWithFlags(consumed_, last_stream_, cudaEventRecordDefault) != cudaSuccess) return false;
          if (cudaStreamWaitEvent(s, consumed_, 0U) != cudaSuccess) return false;
        }
      }
      return true;
    }
    if (last_stream_ != nullptr && last_stream_ != s &&
        cudaEventRecordWithFlags(consumed_, last_stream_, cudaEventRecordDefault) != cudaSuccess)
      return false;
    return cudaStreamWaitEvent(s, consumed_, capturing ? cudaEventWaitExternal : 0U) == cudaSuccess;
  }

  bool sync_after(cudaStream_t s, bool capturing, bool lazy) noexcept {
    if (lazy) {
      last_stream_ = s;
      return true;
    }
    last_stream_ = nullptr;
    return cudaEventRecordWithFlags(consumed_, s, capturing ? cudaEventRecordExternal : cudaEventRecordDefault) ==
           cudaSuccess;
  }

  // ---- PDL launch wrapper (only sets PDL attr when opt-in; keeps zero-event single_stream_pdl!) ----
  template <class Kernel, class... Args>
  bool launch_pdl(Kernel kernel, dim3 grid, dim3 block, cudaStream_t s, Args... args) noexcept {
    if (config_.use_pdl_attr && config_.single_stream_pdl && !config_.bulk) {
      cudaLaunchAttribute attr{};
      attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr.val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = grid;
      cfg.blockDim = block;
      cfg.stream = s;
      cfg.attrs = &attr;
      cfg.numAttrs = 1;
      return cudaLaunchKernelEx(&cfg, kernel, args...) == cudaSuccess;
    }
    kernel<<<grid, block, 0, s>>>(args...);
    return cudaGetLastError() == cudaSuccess;
  }

  // ---- Gather ----
  [[nodiscard]] bool gather(const void* input, void* output, std::size_t bytes, void* stream) noexcept override {
    if (!started_ || failed_.load() || !input || !output || bytes == 0 || !stream) return false;
    if (!config_.bulk && bytes > config_.max_bytes) return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    const bool in_place = (in == out + static_cast<std::size_t>(config_.rank) * bytes);
    if (!in_place && in < out + static_cast<std::size_t>(kWorld) * bytes && out < in + bytes) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    bool ok = config_.bulk ? launch_bulk_gather(in, out, bytes, in_place, s)
                           : launch_single_gather(in, out, bytes, in_place, s);
    return ok && sync_after(s, capturing, lazy);
  }

  [[nodiscard]] bool gather_begin(const void* input, void* output, std::size_t bytes,
                                  void* stream) noexcept override {
    if (config_.bulk) return true;
    if (!started_ || failed_.load() || !input || !output || bytes == 0 || bytes > config_.max_bytes || !stream)
      return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    const bool in_place = (in == out + static_cast<std::size_t>(config_.rank) * bytes);
    if (!in_place && in < out + static_cast<std::size_t>(kWorld) * bytes && out < in + bytes) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    split_capturing_ = capturing;
    split_lazy_ = lazy;
    const auto align = reinterpret_cast<std::uintptr_t>(in) | reinterpret_cast<std::uintptr_t>(out) | bytes;
    if ((align & 15U) == 0) return launch_stage_u<uint4>(in, out, bytes / 16, bytes, in_place, s);
    if ((align & 3U) == 0) return launch_stage_u<unsigned int>(in, out, bytes / 4, bytes, in_place, s);
    return launch_stage_u<unsigned char>(in, out, bytes, bytes, in_place, s);
  }

  [[nodiscard]] bool gather_end(const void* input, void* output, std::size_t bytes,
                                void* stream) noexcept override {
    if (config_.bulk) return gather(input, output, bytes, stream);
    if (!started_ || failed_.load() || !input || !output || bytes == 0 || bytes > config_.max_bytes || !stream)
      return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    const auto s = static_cast<cudaStream_t>(stream);
    const auto align = reinterpret_cast<std::uintptr_t>(in) | reinterpret_cast<std::uintptr_t>(out) | bytes;
    bool ok = false;
    if ((align & 15U) == 0) ok = launch_collect_u<uint4>(out, bytes / 16, bytes / 16, 0, s);
    else if ((align & 3U) == 0) ok = launch_collect_u<unsigned int>(out, bytes / 4, bytes / 4, 0, s);
    else ok = launch_collect_u<unsigned char>(out, bytes, bytes, 0, s);
    return ok && sync_after(s, split_capturing_, split_lazy_);
  }

  // ---- BF16 All-Reduce (Zero-Own-Copy Decode OR 2-Phase Ring RS+AG Bulk!) ----
  [[nodiscard]] bool allreduce_bf16(const void* input, void* output_bf16, std::size_t bytes,
                                    void* stream) noexcept override {
    if (!started_ || failed_.load() || !input || !output_bf16 || bytes == 0 || !stream) return false;
    const auto align = reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(output_bf16) | bytes;
    if ((align & 15U) != 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    bool ok = false;
    if (!config_.bulk) {
      if (bytes > config_.max_bytes) return false;
      ok = launch_stage_u<uint4>(static_cast<const std::byte*>(input), nullptr, bytes / 16, bytes, true, s) &&
           launch_collect_reduce<false>(input, output_bf16, bytes / 16, 0, s);
    } else if (bytes >= (64u << 10) && (bytes & 63U) == 0) {
      ok = launch_bulk_rs_ag_bf16(static_cast<const std::byte*>(input), static_cast<std::byte*>(output_bf16), bytes, s);
    } else {
      ok = launch_bulk_gather_reduce_bf16(static_cast<const std::byte*>(input),
                                          static_cast<std::byte*>(output_bf16), bytes, s);
    }
    return ok && sync_after(s, capturing, lazy);
  }

  [[nodiscard]] bool allreduce_bf16_begin(const void* input, std::size_t bytes, void* stream) noexcept override {
    if (config_.bulk) return true;
    if (!started_ || failed_.load() || !input || bytes == 0 || bytes > config_.max_bytes || !stream) return false;
    if (((reinterpret_cast<std::uintptr_t>(input) | bytes) & 15U) != 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    split_capturing_ = capturing;
    split_lazy_ = lazy;
    return launch_stage_u<uint4>(static_cast<const std::byte*>(input), nullptr, bytes / 16, bytes, true, s);
  }

  [[nodiscard]] bool allreduce_bf16_end(const void* input, void* output_bf16, std::size_t bytes,
                                        void* stream) noexcept override {
    if (config_.bulk) return allreduce_bf16(input, output_bf16, bytes, stream);
    if (!started_ || failed_.load() || !input || !output_bf16 || bytes == 0 || bytes > config_.max_bytes || !stream)
      return false;
    if (((reinterpret_cast<std::uintptr_t>(output_bf16) | bytes) & 15U) != 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    return launch_collect_reduce<false>(input, output_bf16, bytes / 16, 0, s) &&
           sync_after(s, split_capturing_, split_lazy_);
  }

  [[nodiscard]] bool allreduce_bf16_rs_ag_streamed(
      const void* input, void* output_bf16, int num_rows, int row_bytes, void* stream,
      void* ev_rs, void** ev_ag, AgWaveRange* ag_ranges, int max_ag_events, int* out_num_ag) noexcept override {
    if (!config_.bulk || !started_ || failed_.load() || !input || !output_bf16 || !stream ||
        num_rows <= 0 || (num_rows & 3) != 0 || row_bytes <= 0 || (row_bytes & 15) != 0)
      return false;
    const std::size_t bytes = static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(row_bytes);
    if (bytes < (64u << 10) || ((reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(output_bf16)) & 15U) != 0)
      return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    const bool ok = launch_bulk_rs_ag_pipelined(
        static_cast<const std::byte*>(input), static_cast<std::byte*>(output_bf16),
        num_rows, row_bytes, s, static_cast<cudaEvent_t>(ev_rs),
        reinterpret_cast<cudaEvent_t*>(ev_ag), ag_ranges, max_ag_events, out_num_ag);
    return ok && sync_after(s, capturing, lazy);
  }

  // ---- Decode Exact BF16 -> FP32 All-Reduce ----
  [[nodiscard]] bool allreduce_bf16_to_f32(const void* input_bf16, float* output_f32,
                                           std::size_t bytes_bf16, void* stream) noexcept override {
    if (config_.bulk || !started_ || failed_.load() || !input_bf16 || !output_f32 || bytes_bf16 == 0 ||
        bytes_bf16 > config_.max_bytes || !stream)
      return false;
    if (((reinterpret_cast<std::uintptr_t>(input_bf16) | reinterpret_cast<std::uintptr_t>(output_f32) | bytes_bf16) &
         15U) != 0)
      return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    bool ok = launch_stage_u<uint4>(static_cast<const std::byte*>(input_bf16), nullptr, bytes_bf16 / 16, bytes_bf16,
                                    true, s) &&
              launch_collect_reduce<true>(input_bf16, output_f32, bytes_bf16 / 16, 0, s);
    return ok && sync_after(s, capturing, lazy);
  }

  [[nodiscard]] bool allreduce_bf16_to_f32_begin(const void* input_bf16, std::size_t bytes_bf16,
                                                 void* stream) noexcept override {
    return allreduce_bf16_begin(input_bf16, bytes_bf16, stream);
  }

  [[nodiscard]] bool allreduce_bf16_to_f32_end(const void* input_bf16, float* output_f32,
                                               std::size_t bytes_bf16, void* stream) noexcept override {
    if (config_.bulk || !started_ || failed_.load() || !input_bf16 || !output_f32 || bytes_bf16 == 0 ||
        bytes_bf16 > config_.max_bytes || !stream)
      return false;
    if (((reinterpret_cast<std::uintptr_t>(output_f32) | bytes_bf16) & 15U) != 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    return launch_collect_reduce<true>(input_bf16, output_f32, bytes_bf16 / 16, 0, s) &&
           sync_after(s, split_capturing_, split_lazy_);
  }

  [[nodiscard]] V2RingDevView dev_view() const noexcept override {
    return V2RingDevView{static_cast<const char*>(recv_ring_dev_),
                         static_cast<const std::uint64_t*>(flags_dev_),
                         static_cast<const std::uint64_t*>(seq_),
                         static_cast<const std::uint64_t*>(abort_dev_),
                         config_.rank,
                         static_cast<std::uint32_t>(config_.slots),
                         static_cast<std::uint64_t>(config_.max_bytes),
                         send_ring_dev_,
                         sizes_dev_,
                         doorbell_dev_,
                         static_cast<const std::uint64_t*>(sent_dev_),
                         seq_,
                         staged_};
  }

  [[nodiscard]] bool begin_fused(void* stream) noexcept override {
    if (config_.bulk || !started_ || failed_.load() || !stream) return false;
    bool capturing = false, lazy = false;
    if (!sync_before(static_cast<cudaStream_t>(stream), capturing, lazy)) return false;
    split_capturing_ = capturing;
    split_lazy_ = lazy;
    return true;
  }

  [[nodiscard]] bool gather_begin_no_own(const void* input, std::size_t bytes, void* stream) noexcept override {
    if (config_.bulk) return true;
    if (!started_ || failed_.load() || !input || bytes == 0 || bytes > config_.max_bytes || !stream) return false;
    const auto* in = static_cast<const std::byte*>(input);
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    split_capturing_ = capturing;
    split_lazy_ = lazy;
    const auto align = reinterpret_cast<std::uintptr_t>(in) | bytes;
    if ((align & 15U) == 0) return launch_stage_u<uint4>(in, nullptr, bytes / 16, bytes, true, s);
    if ((align & 3U) == 0) return launch_stage_u<unsigned int>(in, nullptr, bytes / 4, bytes, true, s);
    return launch_stage_u<unsigned char>(in, nullptr, bytes, bytes, true, s);
  }

  [[nodiscard]] bool alltoall_begin_no_own(const void* input, std::size_t slice_bytes, void* stream) noexcept override {
    if (config_.bulk) return true;
    if (!started_ || failed_.load() || !input || slice_bytes == 0 || !stream) return false;
    const auto align = reinterpret_cast<std::uintptr_t>(input) | slice_bytes;
    if ((align & 15U) != 0 || slice_bytes > config_.max_bytes / kWorld) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    split_capturing_ = capturing;
    split_lazy_ = lazy;
    const std::size_t units = slice_bytes / 16;
    const auto sblocks = (slice_bytes <= 32768u)
                             ? 1U
                             : static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
    return launch_pdl(k_v2_stage_a2a, dim3(sblocks), dim3(kStageThreads), s, reinterpret_cast<const uint4*>(input),
                      units, units, std::size_t{0}, static_cast<std::uint64_t>(slice_bytes), config_.rank,
                      send_ring_dev_, sizes_dev_, doorbell_dev_, static_cast<const std::uint64_t*>(sent_dev_), seq_,
                      static_cast<std::uint32_t>(config_.slots), static_cast<std::uint64_t>(config_.max_bytes),
                      static_cast<const std::uint64_t*>(abort_dev_), staged_, static_cast<uint4*>(nullptr));
  }

  [[nodiscard]] bool end_fused(void* stream) noexcept override {
    if (config_.bulk || !started_ || failed_.load() || !stream) return false;
    return sync_after(static_cast<cudaStream_t>(stream), split_capturing_, split_lazy_);
  }

  // ---- Split-Relay All-to-All (3.00x less wire traffic than AllGather!) ----
  [[nodiscard]] bool alltoall(const void* input, void* output, std::size_t slice_bytes,
                              void* stream) noexcept override {
    if (!started_ || failed_.load() || !input || !output || slice_bytes == 0 || !stream) return false;
    const auto align = reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(output) | slice_bytes;
    if ((align & 15U) != 0) return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    const std::size_t total_bytes = kWorld * slice_bytes;
    const bool in_place = (in == out);
    if (!in_place && in < out + total_bytes && out < in + total_bytes) return false;
    if (!config_.bulk && slice_bytes > config_.max_bytes / kWorld) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    bool ok = config_.bulk ? launch_bulk_a2a(in, out, slice_bytes, in_place, s)
                           : launch_single_a2a(in, out, slice_bytes, in_place, s);
    return ok && sync_after(s, capturing, lazy);
  }

  [[nodiscard]] bool alltoall_begin(const void* input, void* output, std::size_t slice_bytes,
                                    void* stream) noexcept override {
    if (config_.bulk) return true;
    if (!started_ || failed_.load() || !input || !output || slice_bytes == 0 || !stream) return false;
    const auto align = reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(output) | slice_bytes;
    if ((align & 15U) != 0 || slice_bytes > config_.max_bytes / kWorld) return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    const std::size_t total_bytes = kWorld * slice_bytes;
    const bool in_place = (in == out);
    if (!in_place && in < out + total_bytes && out < in + total_bytes) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool capturing = false, lazy = false;
    if (!sync_before(s, capturing, lazy)) return false;
    split_capturing_ = capturing;
    split_lazy_ = lazy;
    const std::size_t units = slice_bytes / 16;
    const auto sblocks = (slice_bytes <= 32768u)
                             ? 1U
                             : static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
    uint4* own = in_place ? nullptr : reinterpret_cast<uint4*>(out + static_cast<std::size_t>(config_.rank) * slice_bytes);
    return launch_pdl(k_v2_stage_a2a, dim3(sblocks), dim3(kStageThreads), s, reinterpret_cast<const uint4*>(in), units,
                      units, std::size_t{0}, static_cast<std::uint64_t>(slice_bytes), config_.rank, send_ring_dev_,
                      sizes_dev_, doorbell_dev_, static_cast<const std::uint64_t*>(sent_dev_), seq_,
                      static_cast<std::uint32_t>(config_.slots), static_cast<std::uint64_t>(config_.max_bytes),
                      static_cast<const std::uint64_t*>(abort_dev_), staged_, own);
  }

  [[nodiscard]] bool alltoall_end(void* output, std::size_t slice_bytes, void* stream) noexcept override {
    if (config_.bulk) return false;
    if (!started_ || failed_.load() || !output || slice_bytes == 0 || !stream) return false;
    const auto align = reinterpret_cast<std::uintptr_t>(output) | slice_bytes;
    if ((align & 15U) != 0 || slice_bytes > config_.max_bytes / kWorld) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t units = slice_bytes / 16;
    return launch_collect_u<uint4>(static_cast<std::byte*>(output), units, units, 0, s) &&
           sync_after(s, split_capturing_, split_lazy_);
  }

  void abort(const char* why) noexcept override {
    fail(why != nullptr ? why : "aborted");
    if (gated_) config_.idle_gate->wake_all();
  }
  [[nodiscard]] std::string failure() const override {
    if (!failed_.load()) return {};
    const std::lock_guard lock(why_mutex_);
    return why_;
  }
  [[nodiscard]] const V2RdmaConfig& config() const noexcept override { return config_; }
  [[nodiscard]] std::size_t pinned_bytes() const noexcept override { return send_bytes_ + recv_bytes_ + meta_bytes_; }

  [[nodiscard]] std::string describe() const override {
    return std::string("V2 RDMA ") + (config_.bulk ? "bulk" : "decode") + " rank " + std::to_string(config_.rank) +
           "/4: " + std::to_string(config_.slots) + "x" + std::to_string(config_.max_bytes >> 10) +
           " KiB (split-relay+A2A+RSAG, " + std::to_string(pinned_bytes() >> 20) + " MiB pinned, cpu " +
           std::to_string(cpu_) + ")";
  }

 private:
  template <class Unit>
  bool launch_stage_u(const std::byte* in, std::byte* out, std::size_t units, std::size_t bytes,
                      bool in_place, cudaStream_t s) noexcept {
    // Wave-6D: 1-CTA zero-atomic fast path for all decode-sized transfers (<= 144 KiB)!
    const auto sblocks = (!config_.bulk && bytes <= 147456u)
                             ? 1U
                             : static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
    Unit* own = (in_place || out == nullptr)
                    ? nullptr
                    : reinterpret_cast<Unit*>(out + static_cast<std::size_t>(config_.rank) * bytes);
    return launch_pdl(k_v2_stage_gather<Unit>, dim3(sblocks), dim3(kStageThreads), s,
                      reinterpret_cast<const Unit*>(in), units, static_cast<std::uint64_t>(bytes), send_ring_dev_,
                      sizes_dev_, doorbell_dev_, static_cast<const std::uint64_t*>(sent_dev_), seq_,
                      static_cast<std::uint32_t>(config_.slots), static_cast<std::uint64_t>(config_.max_bytes),
                      static_cast<const std::uint64_t*>(abort_dev_), staged_, own);
  }

  template <class Unit>
  bool launch_collect_u(std::byte* out, std::size_t units, std::size_t origin_stride, std::uint64_t lag,
                        cudaStream_t s) noexcept {
    const std::size_t total = units * (kWorld - 1);
    const auto cblocks = static_cast<unsigned>(
        std::clamp<std::size_t>((total + kCollectThreads * 4 - 1) / (kCollectThreads * 4), 1, kCollectMaxBlocks));
    return launch_pdl(k_v2_collect_copy<Unit>, dim3(cblocks), dim3(kCollectThreads), s,
                      reinterpret_cast<Unit*>(out), units, origin_stride, static_cast<const char*>(recv_ring_dev_),
                      static_cast<const std::uint64_t*>(flags_dev_), static_cast<const std::uint64_t*>(seq_), lag,
                      config_.rank, static_cast<std::uint32_t>(config_.slots),
                      static_cast<std::uint64_t>(config_.max_bytes), static_cast<const std::uint64_t*>(abort_dev_));
  }

  template <bool OutF32>
  bool launch_collect_reduce(const void* own_src, void* dst, std::size_t units_u4, std::uint64_t lag,
                             cudaStream_t s) noexcept {
    const auto cblocks = static_cast<unsigned>(
        std::clamp<std::size_t>((units_u4 + kCollectThreads - 1) / kCollectThreads, 1, kCollectMaxBlocks));
    return launch_pdl(k_v2_collect_reduce_bf16<OutF32>, dim3(cblocks), dim3(kCollectThreads), s,
                      static_cast<const uint4*>(own_src), dst, units_u4, static_cast<const char*>(recv_ring_dev_),
                      static_cast<const std::uint64_t*>(flags_dev_), static_cast<const std::uint64_t*>(seq_), lag,
                      config_.rank, static_cast<std::uint32_t>(config_.slots),
                      static_cast<std::uint64_t>(config_.max_bytes), static_cast<const std::uint64_t*>(abort_dev_));
  }

  bool launch_single_gather(const std::byte* in, std::byte* out, std::size_t bytes, bool in_place,
                            cudaStream_t s) noexcept {
    const auto align = reinterpret_cast<std::uintptr_t>(in) | reinterpret_cast<std::uintptr_t>(out) | bytes;
    if ((align & 15U) == 0)
      return launch_stage_u<uint4>(in, out, bytes / 16, bytes, in_place, s) &&
             launch_collect_u<uint4>(out, bytes / 16, bytes / 16, 0, s);
    if ((align & 3U) == 0)
      return launch_stage_u<unsigned int>(in, out, bytes / 4, bytes, in_place, s) &&
             launch_collect_u<unsigned int>(out, bytes / 4, bytes / 4, 0, s);
    return launch_stage_u<unsigned char>(in, out, bytes, bytes, in_place, s) &&
           launch_collect_u<unsigned char>(out, bytes, bytes, 0, s);
  }

  template <class Unit>
  bool launch_bulk_gather_u(const std::byte* in, std::byte* out, std::size_t bytes, bool in_place,
                            cudaStream_t s, std::size_t max_step = 0) noexcept {
    const std::size_t slot_stride = config_.max_bytes;
    const std::size_t step = (max_step > 0 && max_step < slot_stride) ? max_step : slot_stride;
    const std::size_t chunks = tp::bulk_chunks(bytes, step);
    const std::size_t origin_stride = bytes / sizeof(Unit);
    return tp::bulk_visit(chunks, window_, [&](const tp::RdmaBulkOp& op) {
      const auto part = tp::bulk_chunk(bytes, step, op.chunk);
      const std::size_t units = part.length / sizeof(Unit);
      if (op.stage) {
        k_v2_wait_sent_slot<<<1, 32, 0, s>>>(sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), abort_dev_);
        const auto sblocks = static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
        Unit* own = in_place ? nullptr
                             : reinterpret_cast<Unit*>(out + static_cast<std::size_t>(config_.rank) * bytes +
                                                       part.offset);
        k_v2_stage_gather<Unit><<<sblocks, kStageThreads, 0, s>>>(
            reinterpret_cast<const Unit*>(in + part.offset), units, part.length, send_ring_dev_, sizes_dev_,
            doorbell_dev_, sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), slot_stride, abort_dev_, staged_,
            own);
      } else {
        k_v2_wait_recv_flags<<<1, 32, 0, s>>>(flags_dev_, seq_, op.lag, config_.rank,
                                              static_cast<std::uint32_t>(config_.slots), abort_dev_);
        const std::size_t total = units * (kWorld - 1);
        const auto cblocks = static_cast<unsigned>(
            std::clamp<std::size_t>((total + kCollectThreads * 4 - 1) / (kCollectThreads * 4), 1, kCollectMaxBlocks));
        k_v2_collect_copy<Unit><<<cblocks, kCollectThreads, 0, s>>>(
            reinterpret_cast<Unit*>(out + part.offset), units, origin_stride, recv_ring_dev_, flags_dev_, seq_, op.lag,
            config_.rank, static_cast<std::uint32_t>(config_.slots), slot_stride, abort_dev_);
      }
      return cudaGetLastError() == cudaSuccess;
    });
  }

  bool launch_bulk_gather(const std::byte* in, std::byte* out, std::size_t bytes, bool in_place,
                          cudaStream_t s) noexcept {
    const auto align =
        reinterpret_cast<std::uintptr_t>(in) | reinterpret_cast<std::uintptr_t>(out) | bytes | config_.max_bytes;
    if ((align & 15U) == 0) return launch_bulk_gather_u<uint4>(in, out, bytes, in_place, s);
    if ((align & 3U) == 0) return launch_bulk_gather_u<unsigned int>(in, out, bytes, in_place, s);
    return launch_bulk_gather_u<unsigned char>(in, out, bytes, in_place, s);
  }

  bool launch_bulk_gather_reduce_bf16(const std::byte* in, std::byte* out, std::size_t bytes,
                                      cudaStream_t s) noexcept {
    const std::size_t chunk = config_.max_bytes;
    const std::size_t chunks = tp::bulk_chunks(bytes, chunk);
    return tp::bulk_visit(chunks, window_, [&](const tp::RdmaBulkOp& op) {
      const auto part = tp::bulk_chunk(bytes, chunk, op.chunk);
      const std::size_t units = part.length / 16;
      if (op.stage) {
        k_v2_wait_sent_slot<<<1, 32, 0, s>>>(sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), abort_dev_);
        const auto sblocks = static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
        k_v2_stage_gather<uint4><<<sblocks, kStageThreads, 0, s>>>(
            reinterpret_cast<const uint4*>(in + part.offset), units, part.length, send_ring_dev_, sizes_dev_,
            doorbell_dev_, sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), chunk, abort_dev_, staged_,
            nullptr);
      } else {
        k_v2_wait_recv_flags<<<1, 32, 0, s>>>(flags_dev_, seq_, op.lag, config_.rank,
                                              static_cast<std::uint32_t>(config_.slots), abort_dev_);
        const auto cblocks = static_cast<unsigned>(
            std::clamp<std::size_t>((units + kCollectThreads - 1) / kCollectThreads, 1, kCollectMaxBlocks));
        k_v2_collect_reduce_bf16<false><<<cblocks, kCollectThreads, 0, s>>>(
            reinterpret_cast<const uint4*>(in + part.offset), out + part.offset, units, recv_ring_dev_, flags_dev_,
            seq_, op.lag, config_.rank, static_cast<std::uint32_t>(config_.slots), chunk, abort_dev_);
      }
      return cudaGetLastError() == cudaSuccess;
    });
  }

  // Wave-6D Unified Zero-Bubble 2-Phase Ring RS+AG (0.875 B/link, 0 drain bubble between RS & AG, 100% in-place safe!).
  // Optionally aligns chunks to `row_bytes` and records `ev_rs` + `ev_ag[0..W-1]` for streaming AttnRes overlap!
  bool launch_bulk_rs_ag_pipelined(const std::byte* in, std::byte* out, int num_rows, int row_bytes,
                                   cudaStream_t s, cudaEvent_t ev_rs, cudaEvent_t* ev_ag,
                                   AgWaveRange* ag_ranges, int max_ag_events, int* out_num_ag) noexcept {
    const int slice_rows = num_rows / static_cast<int>(kWorld);
    const std::size_t slice = static_cast<std::size_t>(slice_rows) * static_cast<std::size_t>(row_bytes);
    const std::size_t slice_u = slice / 16;
    const std::size_t a2a_max = config_.max_bytes / kWorld;
    int chunk_rows = std::min(slice_rows, std::max(1, static_cast<int>(a2a_max / static_cast<std::size_t>(row_bytes))));
    if (chunk_rows >= 64) {
      chunk_rows = 64;
    } else if (slice_rows >= 4) {
      chunk_rows = std::min(chunk_rows, (slice_rows + 3) / 4);
    }
    const std::size_t chunks = static_cast<std::size_t>((slice_rows + chunk_rows - 1) / chunk_rows);
    const std::size_t w = std::min<std::size_t>(window_, chunks);
    const std::byte* own_in_base = in + static_cast<std::size_t>(config_.rank) * slice;
    std::byte* own_out_base = out + static_cast<std::size_t>(config_.rank) * slice;

    // Partition AG chunks [0..chunks-1] into W <= max_ag_events streaming waves
    const int n_waves = (ev_ag != nullptr && ag_ranges != nullptr && max_ag_events > 0)
                            ? std::min<int>(max_ag_events, static_cast<int>(chunks))
                            : 0;
    if (out_num_ag != nullptr) *out_num_ag = n_waves;
    std::array<std::size_t, 16> wave_end_chunk{};
    for (int wi = 0; wi < n_waves; ++wi) {
      const std::size_t c0 = (static_cast<std::size_t>(wi) * chunks) / static_cast<std::size_t>(n_waves);
      const std::size_t c1 = (static_cast<std::size_t>(wi + 1) * chunks) / static_cast<std::size_t>(n_waves);
      wave_end_chunk[static_cast<std::size_t>(wi)] = c1 - 1;
      const int r0 = static_cast<int>(c0) * chunk_rows;
      const int r1 = std::min(slice_rows, static_cast<int>(c1) * chunk_rows);
      ag_ranges[wi] = {r0, r1 - r0};
    }
    int next_wave = 0;

    return tp::bulk_visit(2 * chunks, w, [&](const tp::RdmaBulkOp& op) {
      const bool is_ag = (op.chunk >= chunks);
      const std::size_t c = is_ag ? (op.chunk - chunks) : op.chunk;
      const int r0 = static_cast<int>(c) * chunk_rows;
      const int r_cnt = std::min(chunk_rows, slice_rows - r0);
      const std::size_t off = static_cast<std::size_t>(r0) * static_cast<std::size_t>(row_bytes);
      const std::size_t len = static_cast<std::size_t>(r_cnt) * static_cast<std::size_t>(row_bytes);
      const std::size_t units = len / 16;
      const std::size_t off_u = off / 16;
      if (!is_ag) {
        if (op.stage) {
          k_v2_wait_sent_slot<<<1, 32, 0, s>>>(sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), abort_dev_);
          const auto sblocks = static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
          k_v2_stage_a2a<<<sblocks, kStageThreads, 0, s>>>(
              reinterpret_cast<const uint4*>(in), units, slice_u, off_u, len, config_.rank, send_ring_dev_,
              sizes_dev_, doorbell_dev_, sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), config_.max_bytes,
              abort_dev_, staged_, nullptr);
        } else {
          k_v2_wait_recv_flags<<<1, 32, 0, s>>>(flags_dev_, seq_, op.lag, config_.rank,
                                                static_cast<std::uint32_t>(config_.slots), abort_dev_);
          const auto cblocks = static_cast<unsigned>(
              std::clamp<std::size_t>((units + kCollectThreads - 1) / kCollectThreads, 1, kCollectMaxBlocks));
          k_v2_collect_reduce_bf16<false><<<cblocks, kCollectThreads, 0, s>>>(
              reinterpret_cast<const uint4*>(own_in_base + off), own_out_base + off, units,
              recv_ring_dev_, flags_dev_, seq_, op.lag, config_.rank, static_cast<std::uint32_t>(config_.slots),
              config_.max_bytes, abort_dev_);
          if (ev_rs != nullptr && c + 1 == chunks) {
            if (cudaEventRecord(ev_rs, s) != cudaSuccess) return false;
          }
        }
      } else {
        if (op.stage) {
          k_v2_wait_sent_slot<<<1, 32, 0, s>>>(sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), abort_dev_);
          const auto sblocks = static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
          k_v2_stage_gather<uint4><<<sblocks, kStageThreads, 0, s>>>(
              reinterpret_cast<const uint4*>(own_out_base + off), units, len, send_ring_dev_, sizes_dev_,
              doorbell_dev_, sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), config_.max_bytes, abort_dev_,
              staged_, nullptr);
        } else {
          k_v2_wait_recv_flags<<<1, 32, 0, s>>>(flags_dev_, seq_, op.lag, config_.rank,
                                                static_cast<std::uint32_t>(config_.slots), abort_dev_);
          const std::size_t total = units * (kWorld - 1);
          const auto cblocks = static_cast<unsigned>(
              std::clamp<std::size_t>((total + kCollectThreads * 4 - 1) / (kCollectThreads * 4), 1, kCollectMaxBlocks));
          k_v2_collect_copy<uint4><<<cblocks, kCollectThreads, 0, s>>>(
              reinterpret_cast<uint4*>(out + off), units, slice_u, recv_ring_dev_, flags_dev_, seq_, op.lag,
              config_.rank, static_cast<std::uint32_t>(config_.slots), config_.max_bytes, abort_dev_);
          if (next_wave < n_waves && c == wave_end_chunk[static_cast<std::size_t>(next_wave)]) {
            if (cudaEventRecord(ev_ag[next_wave], s) != cudaSuccess) return false;
            ++next_wave;
          }
        }
      }
      return cudaGetLastError() == cudaSuccess;
    });
  }

  // 2-Phase Ring ReduceScatter + In-Place AllGather (0.875 B/link, zero-bubble unified RS+AG pipeline!).
  bool launch_bulk_rs_ag_bf16(const std::byte* in, std::byte* out, std::size_t bytes, cudaStream_t s) noexcept {
    const std::size_t slice = bytes / kWorld;
    const std::size_t slice_u = slice / 16;
    const std::size_t a2a_chunk = config_.max_bytes / kWorld;
    const std::size_t chunks = tp::bulk_chunks(slice, a2a_chunk);
    const std::size_t w = std::min<std::size_t>(window_, chunks);
    const std::byte* own_in_base = in + static_cast<std::size_t>(config_.rank) * slice;
    std::byte* own_out_base = out + static_cast<std::size_t>(config_.rank) * slice;
    return tp::bulk_visit(2 * chunks, w, [&](const tp::RdmaBulkOp& op) {
      const bool is_ag = (op.chunk >= chunks);
      const std::size_t c = is_ag ? (op.chunk - chunks) : op.chunk;
      const auto part = tp::bulk_chunk(slice, a2a_chunk, c);
      const std::size_t units = part.length / 16;
      const std::size_t off_u = part.offset / 16;
      if (!is_ag) {
        if (op.stage) {
          k_v2_wait_sent_slot<<<1, 32, 0, s>>>(sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), abort_dev_);
          const auto sblocks = static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
          k_v2_stage_a2a<<<sblocks, kStageThreads, 0, s>>>(
              reinterpret_cast<const uint4*>(in), units, slice_u, off_u, part.length, config_.rank, send_ring_dev_,
              sizes_dev_, doorbell_dev_, sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), config_.max_bytes,
              abort_dev_, staged_, nullptr);
        } else {
          k_v2_wait_recv_flags<<<1, 32, 0, s>>>(flags_dev_, seq_, op.lag, config_.rank,
                                                static_cast<std::uint32_t>(config_.slots), abort_dev_);
          const auto cblocks = static_cast<unsigned>(
              std::clamp<std::size_t>((units + kCollectThreads - 1) / kCollectThreads, 1, kCollectMaxBlocks));
          k_v2_collect_reduce_bf16<false><<<cblocks, kCollectThreads, 0, s>>>(
              reinterpret_cast<const uint4*>(own_in_base + part.offset), own_out_base + part.offset, units,
              recv_ring_dev_, flags_dev_, seq_, op.lag, config_.rank, static_cast<std::uint32_t>(config_.slots),
              config_.max_bytes, abort_dev_);
        }
      } else {
        if (op.stage) {
          k_v2_wait_sent_slot<<<1, 32, 0, s>>>(sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), abort_dev_);
          const auto sblocks = static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
          k_v2_stage_gather<uint4><<<sblocks, kStageThreads, 0, s>>>(
              reinterpret_cast<const uint4*>(own_out_base + part.offset), units, part.length, send_ring_dev_, sizes_dev_,
              doorbell_dev_, sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), config_.max_bytes, abort_dev_,
              staged_, nullptr);
        } else {
          k_v2_wait_recv_flags<<<1, 32, 0, s>>>(flags_dev_, seq_, op.lag, config_.rank,
                                                static_cast<std::uint32_t>(config_.slots), abort_dev_);
          const std::size_t total = units * (kWorld - 1);
          const auto cblocks = static_cast<unsigned>(
              std::clamp<std::size_t>((total + kCollectThreads * 4 - 1) / (kCollectThreads * 4), 1, kCollectMaxBlocks));
          k_v2_collect_copy<uint4><<<cblocks, kCollectThreads, 0, s>>>(
              reinterpret_cast<uint4*>(out + part.offset), units, slice_u, recv_ring_dev_, flags_dev_, seq_, op.lag,
              config_.rank, static_cast<std::uint32_t>(config_.slots), config_.max_bytes, abort_dev_);
        }
      }
      return cudaGetLastError() == cudaSuccess;
    });
  }

  bool launch_single_a2a(const std::byte* in, std::byte* out, std::size_t slice_bytes, bool in_place,
                         cudaStream_t s) noexcept {
    const std::size_t units = slice_bytes / 16;
    const auto sblocks = (slice_bytes <= 32768u)
                             ? 1U
                             : static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
    uint4* own = in_place ? nullptr : reinterpret_cast<uint4*>(out + static_cast<std::size_t>(config_.rank) * slice_bytes);
    if (!launch_pdl(k_v2_stage_a2a, dim3(sblocks), dim3(kStageThreads), s, reinterpret_cast<const uint4*>(in), units,
                    units, std::size_t{0}, static_cast<std::uint64_t>(slice_bytes), config_.rank, send_ring_dev_,
                    sizes_dev_, doorbell_dev_, static_cast<const std::uint64_t*>(sent_dev_), seq_,
                    static_cast<std::uint32_t>(config_.slots), static_cast<std::uint64_t>(config_.max_bytes),
                    static_cast<const std::uint64_t*>(abort_dev_), staged_, own))
      return false;
    return launch_collect_u<uint4>(out, units, units, 0, s);
  }

  bool launch_bulk_a2a(const std::byte* in, std::byte* out, std::size_t slice_bytes, bool in_place,
                       cudaStream_t s) noexcept {
    const std::size_t a2a_chunk = config_.max_bytes / kWorld;
    const std::size_t chunks = tp::bulk_chunks(slice_bytes, a2a_chunk);
    const std::size_t slice_u = slice_bytes / 16;
    return tp::bulk_visit(chunks, window_, [&](const tp::RdmaBulkOp& op) {
      const auto part = tp::bulk_chunk(slice_bytes, a2a_chunk, op.chunk);
      const std::size_t units = part.length / 16;
      const std::size_t off_u = part.offset / 16;
      if (op.stage) {
        k_v2_wait_sent_slot<<<1, 32, 0, s>>>(sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), abort_dev_);
        const auto sblocks = static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, kStageMaxBlocks));
        uint4* own = in_place ? nullptr
                              : reinterpret_cast<uint4*>(out + static_cast<std::size_t>(config_.rank) * slice_bytes +
                                                         part.offset);
        k_v2_stage_a2a<<<sblocks, kStageThreads, 0, s>>>(
            reinterpret_cast<const uint4*>(in), units, slice_u, off_u, part.length, config_.rank, send_ring_dev_,
            sizes_dev_, doorbell_dev_, sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), config_.max_bytes,
            abort_dev_, staged_, own);
      } else {
        k_v2_wait_recv_flags<<<1, 32, 0, s>>>(flags_dev_, seq_, op.lag, config_.rank,
                                              static_cast<std::uint32_t>(config_.slots), abort_dev_);
        const std::size_t total = units * (kWorld - 1);
        const auto cblocks = static_cast<unsigned>(
            std::clamp<std::size_t>((total + kCollectThreads * 4 - 1) / (kCollectThreads * 4), 1, kCollectMaxBlocks));
        k_v2_collect_copy<uint4><<<cblocks, kCollectThreads, 0, s>>>(
            reinterpret_cast<uint4*>(out + part.offset), units, slice_u, recv_ring_dev_, flags_dev_, seq_, op.lag,
            config_.rank, static_cast<std::uint32_t>(config_.slots), config_.max_bytes, abort_dev_);
      }
      return cudaGetLastError() == cudaSuccess;
    });
  }

  void fail(const std::string& why) noexcept {
    if (!failed_.exchange(true)) {
      const std::lock_guard lock(why_mutex_);
      why_ = why;
    }
    __atomic_store_n(abort_word_, std::uint64_t{1}, __ATOMIC_RELEASE);
  }

  // ---- Unified World-4 Split-Relay Proxy Loop (Gather + AllToAll!) ----
  template <bool Gated>
  void proxy_loop() {
    if constexpr (Gated) static_cast<void>(tp::set_timer_slack(tp::idle_timer_slack));
    pin_thread(cpu_);

    const std::uint32_t rank = config_.rank;
    const std::uint32_t nd = static_cast<std::uint32_t>(plan_.devices_per_link);
    const std::uint64_t slots = config_.slots;
    const std::uint64_t max_bytes = config_.max_bytes;
    const std::uint64_t relay_off = max_bytes / 2;

    // Topology roles for world == 4:
    //   link 0 <-> peer0 = next[rank]
    //   link 1 <-> peer1 = prev[rank]
    //   diag   = next[next[rank]]
    const std::uint32_t peer0 = plan_.next[rank];
    const std::uint32_t peer1 = plan_.prev[rank];
    const std::uint32_t diag = plan_.next[peer0];

    // Expected final-receive lane bitmask per origin:
    //   neighbors (peer0, peer1): nd lanes (bits 0..nd-1)
    //   diagonal (diag): 2*nd lanes (link 0 -> bits 0..nd-1, link 1 -> bits nd..2*nd-1)
    const std::uint8_t nd_mask = static_cast<std::uint8_t>((1U << nd) - 1U);
    std::uint8_t exp_final[kWorld]{};
    exp_final[peer0] = nd_mask;
    exp_final[peer1] = nd_mask;
    exp_final[diag] = static_cast<std::uint8_t>((1U << (2U * nd)) - 1U);

    // Per-slot send tracking
    std::vector<std::uint64_t> slot_n(slots, 0);
    std::vector<std::uint8_t> slot_a2a(slots, 0);
    std::vector<std::uint64_t> done_seq(slots, 0);
    std::vector<std::uint32_t> done_cnt(slots, 0);
    std::vector<std::uint32_t> done_exp(slots, 0);

    // Per-(slot, origin) receive tracking
    std::vector<std::array<std::uint64_t, kWorld>> rx_fin_seq(slots);
    std::vector<std::array<std::uint8_t, kWorld>> rx_fin_mask(slots);
    std::vector<std::array<std::uint64_t, kWorld>> rx_fin_bytes(slots);
    std::vector<std::array<std::uint8_t, kWorld>> rx_fin_kind(slots);
    std::vector<std::array<std::uint8_t, kWorld>> rx_fin_sdev(slots);
    std::vector<std::array<std::uint64_t, kWorld>> rx_rel_seq(slots);
    std::vector<std::array<std::uint8_t, kWorld>> rx_rel_mask(slots);
    std::vector<std::array<std::uint64_t, kWorld>> ready_seq(slots);
    for (std::size_t s = 0; s < slots; ++s) {
      rx_fin_seq[s].fill(0);
      rx_fin_mask[s].fill(0);
      rx_fin_bytes[s].fill(0);
      rx_fin_kind[s].fill(0);
      rx_fin_sdev[s].fill(0);
      rx_rel_seq[s].fill(0);
      rx_rel_mask[s].fill(0);
      ready_seq[s].fill(0);
    }
    int recv_used[2][2]{{0, 0}, {0, 0}};

    // Two relay cursors:
    //   [0]: origin = peer1 (arrives link 1, forwards half 0 on link 0 to peer0 = diag(peer1))
    //   [1]: origin = peer0 (arrives link 0, forwards half 1 on link 1 to peer1 = diag(peer0))
    const std::uint32_t rel_origin[2] = {peer1, peer0};
    const std::size_t rel_out_link[2] = {0, 1};
    const std::uint32_t rel_half[2] = {0, 1};
    std::uint64_t relay_posted[2] = {0, 0};

    const char* sdev_env = std::getenv("MIRAGE_K31_SDEV_MAX_BYTES");
    if (sdev_env && sdev_env[0] != '\0') sdev_max_bytes_ = std::strtoull(sdev_env, nullptr, 10);
    std::uint64_t staged = 0;
    std::uint64_t max_rx_q = 0;
    std::array<std::uint64_t, kWorld> published{};
    published.fill(0);

    ibv_wc wc[64];
    const volatile std::uint64_t* doorbell = doorbell_;
    std::uint64_t waiting_seq = 0;
    auto waiting_since = std::chrono::steady_clock::now();
    std::uint32_t loops = 0;
    std::uint32_t bulk_idle_spins = 0;
    [[maybe_unused]] tp::ParkPolicy<> park{config_.idle_gate,
                                           config_.bulk ? tp::RdmaIdleRing::bulk : tp::RdmaIdleRing::decode,
                                           config_.idle_strict, config_.idle_linger, config_.idle_nap,
                                           config_.progress_timeout};

    while (running_.load(std::memory_order_relaxed)) {
      bool did_work = false;
      // 1. Post newly staged sequences from doorbell
      const std::uint64_t ring = *doorbell;
      while (staged < ring) {
        did_work = true;
        const std::uint64_t q = staged + 1;
        const auto slot = static_cast<std::size_t>(q % slots);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const std::uint64_t raw_sz = static_cast<volatile std::uint64_t*>(sizes_)[slot];
        const bool is_a2a = (raw_sz & kOpA2ABit) != 0;
        const std::uint64_t n = raw_sz & ~kOpA2ABit;
        if ((!is_a2a && n > max_bytes) || (is_a2a && n > max_bytes / kWorld)) {
          fail("staged invalid size " + std::to_string(n) + " (a2a=" + std::to_string(is_a2a) + ")");
          return;
        }
        const bool use_sdev = (!config_.bulk && !is_a2a && n <= sdev_max_bytes_ && nd > 1U);
        slot_n[slot] = n;
        slot_a2a[slot] = is_a2a ? 1 : 0;
        done_seq[slot] = q;
        done_cnt[slot] = 0;
        done_exp[slot] = is_a2a ? (4U * nd) : (use_sdev ? 2U : (2U * nd));

        if (!is_a2a) {
          // Gather: send whole [0, n) to both link 0 (peer0) and link 1 (peer1)
          const std::uint32_t imm = make_imm(0, rank, q, use_sdev);
          const std::uint32_t eff_nd = use_sdev ? 1U : nd;
          for (std::uint32_t d = 0; d < eff_nd; ++d) {
            const auto part = tp::rdma_device_part(n, d, eff_nd);
            for (std::size_t l = 0; l < 2; ++l) {
              auto& nic = nics_[l][d];
              const auto& rem = remote_[l][d];
              if (!post_write(nic, nic.send->lkey, send_ring_ + slot * max_bytes + part.offset,
                              rem.recv + (slot * kWorld + rank) * max_bytes + part.offset, rem.rkey,
                              static_cast<std::uint32_t>(part.length), imm, q)) {
                fail("ibv_post_send gather failed");
                return;
              }
            }
          }
        } else {
          // AllToAll:
          //   link 0 (peer0): direct slice[peer0] (kind=1) + relay half0 of slice[diag] (kind=2 -> +relay_off)
          //   link 1 (peer1): direct slice[peer1] (kind=1) + relay half1 of slice[diag] (kind=3 -> +relay_off)
          const auto piece0 = tp::rdma_relay_piece(n, 0);
          const auto piece1 = tp::rdma_relay_piece(n, 1);
          const std::uint32_t imm_fin = make_imm(1, rank, q);
          const std::uint32_t imm_h0 = make_imm(2, rank, q);
          const std::uint32_t imm_h1 = make_imm(3, rank, q);
          const char* sbase = send_ring_ + slot * max_bytes;
          const std::uint64_t rbase_off = (slot * kWorld + rank) * max_bytes;
          for (std::uint32_t d = 0; d < nd; ++d) {
            const auto pdir = tp::rdma_device_part(n, d, nd);
            const auto ph0 = tp::rdma_device_part(piece0.length, d, nd);
            const auto ph1 = tp::rdma_device_part(piece1.length, d, nd);
            // Link 0 -> peer0 (single batched MMIO doorbell!)
            {
              auto& nic = nics_[0][d];
              const auto& rem = remote_[0][d];
              if (!post_write_pair(nic, nic.send->lkey,
                                   sbase + peer0 * n + pdir.offset, rem.recv + rbase_off + pdir.offset, rem.rkey,
                                   static_cast<std::uint32_t>(pdir.length), imm_fin,
                                   sbase + diag * n + piece0.offset + ph0.offset,
                                   rem.recv + rbase_off + relay_off + piece0.offset + ph0.offset,
                                   static_cast<std::uint32_t>(ph0.length), imm_h0, q)) {
                fail("ibv_post_send a2a link0 failed");
                return;
              }
            }
            // Link 1 -> peer1 (single batched MMIO doorbell!)
            {
              auto& nic = nics_[1][d];
              const auto& rem = remote_[1][d];
              if (!post_write_pair(nic, nic.send->lkey,
                                   sbase + peer1 * n + pdir.offset, rem.recv + rbase_off + pdir.offset, rem.rkey,
                                   static_cast<std::uint32_t>(pdir.length), imm_fin,
                                   sbase + diag * n + piece1.offset + ph1.offset,
                                   rem.recv + rbase_off + relay_off + piece1.offset + ph1.offset,
                                   static_cast<std::uint32_t>(ph1.length), imm_h1, q)) {
                fail("ibv_post_send a2a link1 failed");
                return;
              }
            }
          }
        }
        staged = q;
        if constexpr (Gated) park.work();
      }

      // 2. Forward completed neighbor relays immediately on arrival (helper also invoked inside Step 3!)
      auto flush_relays = [&]() -> bool {
        const std::uint64_t rel_cap = staged + window_;
        for (int idx = 0; idx < 2; ++idx) {
          const std::uint32_t orig = rel_origin[idx];
          const std::size_t out_l = rel_out_link[idx];
          const std::uint32_t half = rel_half[idx];
          while (relay_posted[idx] < rel_cap) {
            const std::uint64_t q = relay_posted[idx] + 1;
            const auto slot = static_cast<std::size_t>(q % slots);
            const bool gather_ready =
                (rx_fin_seq[slot][orig] == q && rx_fin_mask[slot][orig] == nd_mask && rx_fin_kind[slot][orig] == 0);
            const bool a2a_ready =
                (q <= staged && slot_a2a[slot] != 0 && rx_rel_seq[slot][orig] == q && rx_rel_mask[slot][orig] == nd_mask);
            if (!gather_ready && !a2a_ready) break;
            const bool is_a2a = a2a_ready;
            const std::uint64_t n = is_a2a ? slot_n[slot] : rx_fin_bytes[slot][orig];
            const bool use_sdev = (!is_a2a && rx_fin_sdev[slot][orig] != 0);
            const auto piece = tp::rdma_relay_piece(n, half);
            const std::uint32_t imm = make_imm(is_a2a ? 1U : 0U, orig, q, use_sdev);
            const std::uint64_t rbase = (slot * kWorld + orig) * max_bytes;
            const std::uint64_t lbase = rbase + (is_a2a ? relay_off : 0ULL);
            const std::uint32_t eff_nd = use_sdev ? 1U : nd;
            for (std::uint32_t d = 0; d < eff_nd; ++d) {
              const auto part = tp::rdma_device_part(piece.length, d, eff_nd);
              auto& nic = nics_[out_l][d];
              const auto& rem = remote_[out_l][d];
              if (!post_write(nic, nic.recv->lkey, recv_ring_ + lbase + piece.offset + part.offset,
                              rem.recv + rbase + piece.offset + part.offset, rem.rkey,
                              static_cast<std::uint32_t>(part.length), imm, q | kRelayWr)) {
                fail("ibv_post_send relay failed");
                return false;
              }
            }
            relay_posted[idx] = q;
            did_work = true;
            if constexpr (Gated) park.work();
          }
        }
        return true;
      };
      if (!flush_relays()) return;

      // 3. Poll CQs (with immediate relay forwarding on neighbor completion!)
      for (std::size_t l = 0; l < 2; ++l)
        for (std::uint32_t d = 0; d < nd; ++d) {
          const int k = ibv_poll_cq(nics_[l][d].cq, 64, wc);
          if (k < 0) {
            fail("ibv_poll_cq failed");
            return;
          }
          if (k > 0) did_work = true;
          if constexpr (Gated)
            if (k > 0) park.work();
          bool maybe_relay = false;
          for (int i = 0; i < k; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
              fail(std::string("RDMA completion: ") + ibv_wc_status_str(wc[i].status) + " on " + nics_[l][d].name);
              return;
            }
            if (wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
              const std::uint32_t imm = ntohl(wc[i].imm_data);
              const std::uint32_t kind = imm >> 30;
              const std::uint32_t orig = (imm >> 28) & 3U;
              const bool sdev = (imm & kSingleDevBit) != 0;
              const std::uint32_t seq_lo = imm & kSeqMask;
              if (wc[i].qp_num != nics_[l][d].qp->qp_num || orig == rank) {
                fail("unexpected origin or QP");
                return;
              }
              const std::uint64_t ref = std::max(staged, max_rx_q);
              const std::int32_t diff =
                  static_cast<std::int32_t>((seq_lo - (static_cast<std::uint32_t>(ref) & kSeqMask)) << 5) >> 5;
              const std::int64_t signed_q = static_cast<std::int64_t>(ref) + static_cast<std::int64_t>(diff);
              if (signed_q <= 0) {
                fail("invalid reconstructed sequence");
                return;
              }
              const std::uint64_t q = static_cast<std::uint64_t>(signed_q);
              if (q > max_rx_q) max_rx_q = q;
              const auto slot = static_cast<std::size_t>(q % slots);

              if (kind == 0 || kind == 1) {
                std::uint8_t add_mask = static_cast<std::uint8_t>(1U << d);
                if (orig == peer0) {
                  if (l != 0) { fail("peer0 arrived on link 1"); return; }
                  if (sdev) add_mask = nd_mask;
                } else if (orig == peer1) {
                  if (l != 1) { fail("peer1 arrived on link 0"); return; }
                  if (sdev) add_mask = nd_mask;
                } else {  // orig == diag
                  add_mask = sdev ? static_cast<std::uint8_t>(nd_mask << (static_cast<std::uint32_t>(l) * nd))
                                  : static_cast<std::uint8_t>(1U << (static_cast<std::uint32_t>(l) * nd + d));
                }
                if (rx_fin_seq[slot][orig] != q) {
                  rx_fin_seq[slot][orig] = q;
                  rx_fin_mask[slot][orig] = 0;
                  rx_fin_bytes[slot][orig] = 0;
                  rx_fin_kind[slot][orig] = static_cast<std::uint8_t>(kind);
                  rx_fin_sdev[slot][orig] = sdev ? 1 : 0;
                }
                rx_fin_mask[slot][orig] |= add_mask;
                rx_fin_bytes[slot][orig] += wc[i].byte_len;
                if (rx_fin_mask[slot][orig] == exp_final[orig]) {
                  ready_seq[slot][orig] = q;
                  __atomic_store_n(flags_ + slot * kWorld + orig, q, __ATOMIC_RELEASE);
                  while (ready_seq[static_cast<std::size_t>((published[orig] + 1) % slots)][orig] ==
                         published[orig] + 1)
                    ++published[orig];
                  if (kind == 0 && orig != diag) maybe_relay = true;
                }
              } else if (kind == 2) {
                if (orig != peer1 || l != 1) { fail("a2a half0 relay arrived on unexpected link/origin"); return; }
                if (rx_rel_seq[slot][orig] != q) {
                  rx_rel_seq[slot][orig] = q;
                  rx_rel_mask[slot][orig] = 0;
                }
                rx_rel_mask[slot][orig] |= static_cast<std::uint8_t>(1U << d);
                if (rx_rel_mask[slot][orig] == nd_mask) maybe_relay = true;
              } else {  // kind == 3
                if (orig != peer0 || l != 0) { fail("a2a half1 relay arrived on unexpected link/origin"); return; }
                if (rx_rel_seq[slot][orig] != q) {
                  rx_rel_seq[slot][orig] = q;
                  rx_rel_mask[slot][orig] = 0;
                }
                rx_rel_mask[slot][orig] |= static_cast<std::uint8_t>(1U << d);
                if (rx_rel_mask[slot][orig] == nd_mask) maybe_relay = true;
              }
              ++recv_used[l][d];
            } else if ((wc[i].wr_id & kRelayWr) == 0) {
              const std::uint64_t q = wc[i].wr_id;
              const auto slot = static_cast<std::size_t>(q % slots);
              if (done_seq[slot] == q && ++done_cnt[slot] == done_exp[slot])
                __atomic_store_n(sent_ + slot, q, __ATOMIC_RELEASE);
            }
          }
          if (maybe_relay && !flush_relays()) return;
        }

      // 3b. Batched recv-queue refill OUTSIDE the critical CQ-publish path!
      for (std::size_t l = 0; l < 2; ++l)
        for (std::uint32_t d = 0; d < nd; ++d) {
          if (recv_used[l][d] >= 32) {
            if (!post_recvs(nics_[l][d].qp, recv_used[l][d])) {
              fail("ibv_post_recv batch failed");
              return;
            }
            recv_used[l][d] = 0;
          }
        }

      // 4. Progress timeout check
      if ((++loops & 1023U) == 0) {
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        std::uint32_t who = kWorld;
        for (std::uint32_t o = 0; o < kWorld; ++o)
          if (o != rank && published[o] + 1 < oldest) {
            oldest = published[o] + 1;
            who = o;
          }
        if (ring >= oldest) {
          const auto now = std::chrono::steady_clock::now();
          if (waiting_seq != oldest) {
            waiting_seq = oldest;
            waiting_since = now;
          } else if (now - waiting_since > config_.progress_timeout) {
            fail("rank " + std::to_string(who) + " delivered nothing for sequence " + std::to_string(oldest) +
                 " within " + std::to_string(config_.progress_timeout.count()) + " s");
            return;
          }
        } else {
          waiting_seq = 0;
        }
      }

      if constexpr (Gated) {
        if (park.end_iteration()) {
          const tp::ParkStep step = park.park(doorbell, staged);
          if (step.parked) loops |= 1023U;
          if (step.turned_off)
            std::fprintf(stderr, "V2 RDMA rank %u: idle parking turned off: %s\n", rank, park.off_reason());
        }
      }
      // Wave-6C Bulk Auto-Nap: when bulk_ring is completely quiescent (during decode!),
      // sleep 200 us after 65K empty polls so it burns 0% CPU and 0 UMA LPDDR5X/PCIe snoops!
      if (config_.bulk) {
        if (did_work) {
          bulk_idle_spins = 0;
        } else if (++bulk_idle_spins >= 65536U) {
          bool quiet = (staged == *doorbell && max_rx_q <= staged &&
                        relay_posted[0] >= staged && relay_posted[1] >= staged);
          for (std::uint32_t o = 0; quiet && o < kWorld; ++o)
            if (o != rank && published[o] < staged) quiet = false;
          for (std::size_t s = 0; quiet && s < slots; ++s)
            if (done_seq[s] > 0 && done_cnt[s] < done_exp[s]) quiet = false;
          if (quiet) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            bulk_idle_spins = 65536U;
          }
        }
      }
    }
  }

  std::uint64_t sdev_max_bytes_{4096ULL};
  V2RdmaConfig config_;
  const bool gated_;
  std::size_t window_;
  tp::RdmaPlan plan_;
  std::vector<std::vector<tp::RdmaAddress>> addresses_;
  std::vector<std::vector<Nic>> nics_;
  std::vector<Nic> partial_;
  std::vector<std::vector<Remote>> remote_;
  std::size_t send_bytes_{}, recv_bytes_{}, meta_bytes_{};
  char* send_ring_{};
  char* recv_ring_{};
  char* meta_{};
  std::uint64_t* flags_{};
  std::uint64_t* doorbell_{};
  std::uint64_t* sizes_{};
  std::uint64_t* sent_{};
  std::uint64_t* abort_word_{};
  char* send_ring_dev_{};
  char* recv_ring_dev_{};
  std::uint64_t* flags_dev_{};
  std::uint64_t* doorbell_dev_{};
  std::uint64_t* sizes_dev_{};
  std::uint64_t* sent_dev_{};
  std::uint64_t* abort_dev_{};
  std::uint64_t* seq_{};
  unsigned* staged_{};
  cudaEvent_t consumed_{};
  cudaStream_t last_stream_{};
  bool split_capturing_{false}, split_lazy_{false};
  int cpu_{-1};
  bool opened_{}, connected_{}, started_{};
  std::thread proxy_;
  std::atomic_bool running_{false};
  std::atomic_bool failed_{false};
  mutable std::mutex why_mutex_;
  std::string why_;
};

}  // namespace

std::unique_ptr<V2RdmaRing> create_v2_rdma_ring(const V2RdmaConfig& config) {
  return std::make_unique<V2RingImpl>(config);
}

}  // namespace mirage::k31::v2
