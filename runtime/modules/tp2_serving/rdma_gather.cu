// The RDMA decode gather of SpmdCollective (rdma_gather.hpp): rings in
// registered host memory, the staging and collecting kernels, the pinned CPU
// proxy with the ring relay, and the RC queue-pair setup.
//
// Adapted from TensorFold's one-hop gather (github.com/bertholomus/TensorFold,
// branch deepseek-v41-tp2, src/tensorfold/cuda/rdma_gather.cu, v5; Copyright
// 2026 TensorFold contributors; Apache License 2.0, MIT for its parts written
// before TensorFold 0.6.0) by way of sudoingX/dgx-spark-deepseek-v41
// (patches/exl3_moe/vllm_exl3_moe/csrc/exl3_rdma.cu, Apache-2.0); see
// third_party/NOTICE.tensorfold-rdma-gather. Kept as written there: the
// malloc + mlock + cudaHostRegister rings (on GB10 the GPU reaches them over
// the coherent L2 path, unlike cudaHostAlloc memory), the one-fence-a-block
// staging publish, the own-slice copy behind the doorbell, the four-loads-in-
// flight collect, the write-with-immediate receive accounting that extends a
// 32-bit immediate per (origin, device), the slot reuse rule (a slot is
// re-staged once its last writes completed: sent[slot] + slots >= q), the
// abort word read every 1024 spins. Ours: the ring relay (the receiving proxy
// re-posts one neighbour's slot, unchanged, to the rank across the ring; the
// immediate carries the origin in its top 4 bits), the per-call unit width
// (16, 4 or 1 bytes), the progress timeout, the cross-stream serialization.
//
// Slot reuse with the relay (slots >= 2, consume-then-stage stream-ordered on
// every rank): rank A's write of sequence q + slots into relay R's slot [s][A]
// (s = q % slots) can only follow A's collect(q + slots - 1), which needs the
// target C's bytes for q + slots - 1, hence C's stage(q + slots - 1), hence
// C's collect(q + slots - 2) >= collect(q), i.e. C has received R's relay of
// q: R's NIC has finished reading the slot. The same chain keeps C's relayed
// slot and R's own send slots from being overwritten early.
#include "rdma_gather.hpp"
#include "rdma_bulk_proxy.hpp"
#include "rdma_idle_gate.hpp"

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

namespace mirage::tp2_serving {
namespace {

constexpr unsigned stage_threads = 512, collect_threads = 256;
constexpr unsigned stage_max_blocks = 16, collect_max_blocks = 48;
constexpr int recv_depth = 256;   // receive WRs kept posted on every QP (a write with immediate consumes one)
constexpr unsigned imm_sequence_bits = 28;
constexpr std::uint32_t imm_sequence_mask = (1U << imm_sequence_bits) - 1;
constexpr std::uint64_t relay_wr = std::uint64_t{1} << 63;   // wr_id bit of a relayed write

[[noreturn]] void fail_with(const std::string& why) { throw std::runtime_error("RDMA gather: " + why); }

// Programmatic dependent launch (PDL) of the decode ring's two kernels
// (MIRAGE_V41_RDMA_PDL=1; MIRAGE_V41_PDL=0 turns it off with the rest of the
// V4.1 PDL): stage_kernel and collect_kernel are launched with programmatic
// stream serialization and start with the PDL entry below, so each may be
// scheduled while its predecessor in the stream still runs but reads and
// writes nothing before that predecessor has completed (griddepcontrol.wait);
// the launch_dependents half lets the next kernel (the consumer, itself a PDL
// kernel) become resident while the collect spins. Same-stream calls then
// skip the consumed_ event bracket (an event node between two kernels
// serializes their edge): stream order already runs consume before the next
// stage. A call on another stream first waits for everything the previous
// call's stream has enqueued. Bytes and order of every gather are unchanged;
// under ordinary launches the entry is a no-op.
bool rdma_pdl_enabled() noexcept {
  static const bool enabled = [] {
    const char* pdl = std::getenv("MIRAGE_V41_PDL");
    if (pdl != nullptr && std::strcmp(pdl, "0") == 0) return false;
    const char* value = std::getenv("MIRAGE_V41_RDMA_PDL");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}
#define MIRAGE_RDMA_PDL_ENTRY() \
  asm volatile("griddepcontrol.launch_dependents;\n\tgriddepcontrol.wait;\n" ::: "memory")
void require(bool ok, const std::string& why) {
  if (!ok) fail_with(why);
}
void cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) fail_with(std::string(what) + ": " + cudaGetErrorString(status));
}

__device__ __forceinline__ std::uint64_t load_sys(const std::uint64_t* p) {
  std::uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void store_relaxed_sys(std::uint64_t* p, std::uint64_t v) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

// Each block: wait until the slot's last writes are done, copy its share of
// the input in; the last block to finish (a counter) publishes the size and
// the doorbell (one system fence a block after a barrier, as NCCL publishes
// its proxy FIFO). Then, behind the doorbell, this rank's own slice of the
// output (unless in place), while the writes are on the wire.
template <class Unit>
__global__ void __launch_bounds__(stage_threads) stage_kernel(
    const Unit* __restrict__ src, std::size_t units, std::uint64_t bytes, char* send_ring, std::uint64_t* sizes,
    std::uint64_t* doorbell, const std::uint64_t* sent, std::uint64_t* seq, std::uint32_t slots,
    std::uint64_t max_bytes, const std::uint64_t* abort_word, unsigned* staged, Unit* __restrict__ own,
    const int* rows = nullptr, std::uint64_t row_bytes = 0, const int* rows1 = nullptr, std::uint64_t row1_units = 0) {
  __shared__ std::uint64_t s_seq;
  __shared__ int s_last;
  MIRAGE_RDMA_PDL_ENTRY();
  // u0: the units of the first range (from 0); the second range (gather_rows2) starts at row1_units, packed after it
  std::size_t u0 = units;
  if (rows != nullptr && rows1 != nullptr) {  // gather_rows2: rows [0, *rows) and [row1, row1 + *rows1), packed
    const std::uint64_t ru = row_bytes / sizeof(Unit), full = units;
    const std::uint64_t r0 = min(static_cast<std::uint64_t>(max(1, *rows)), row1_units / ru);
    const std::uint64_t r1 = min(static_cast<std::uint64_t>(max(1, *rows1)), (full - row1_units) / ru);
    u0 = static_cast<std::size_t>(r0 * ru);
    units = static_cast<std::size_t>((r0 + r1) * ru);
    bytes = (r0 + r1) * row_bytes;
  } else if (rows != nullptr) {  // gather_rows: the first *rows rows only (row_bytes a multiple of the unit)
    const std::uint64_t r = static_cast<std::uint64_t>(max(1, *rows));
    if (r * row_bytes < bytes) {
      bytes = r * row_bytes;
      units = static_cast<std::size_t>(bytes / sizeof(Unit));
    }
    u0 = units;
  }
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
  for (std::size_t i = first; i < units; i += stride) dst[i] = src[i < u0 ? i : row1_units + (i - u0)];
  __syncthreads();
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
    if (s_last) __syncthreads();   // the publishing block lets its doorbell out first (s_last is uniform)
    for (std::size_t i = first; i < units; i += stride) {
      const std::size_t at = i < u0 ? i : row1_units + (i - u0);
      own[at] = src[at];
    }
  }
}

// Wait until every other origin's bytes of this sequence are in their receive
// slots (the proxy's flags), then copy them out in rank order (up to four ring
// loads in flight a thread; the own slice was copied by the staging kernel).
template <class Unit>
__global__ void __launch_bounds__(collect_threads) collect_kernel(
    Unit* __restrict__ dst, std::size_t units, const char* recv_ring, const std::uint64_t* flags,
    const std::uint64_t* seq, std::uint32_t rank, std::uint32_t world, std::uint32_t slots, std::uint64_t max_bytes,
    const std::uint64_t* abort_word, const int* rows = nullptr, std::uint64_t row_units = 0,
    const int* rows1 = nullptr, std::uint64_t row1_units = 0) {
  MIRAGE_RDMA_PDL_ENTRY();
  std::size_t n_units = units;  // gather_rows: copy the first *rows rows; origin p's part still starts at p * units
  std::size_t u0;               // gather_rows2: the first range's units; the second lands from row1_units on
  if (rows != nullptr && rows1 != nullptr) {  // the stage kernel's packing, the same clamps
    const std::uint64_t ru = row_units, full = units;
    const std::uint64_t r0 = min(static_cast<std::uint64_t>(max(1, *rows)), row1_units / ru);
    const std::uint64_t r1 = min(static_cast<std::uint64_t>(max(1, *rows1)), (full - row1_units) / ru);
    u0 = static_cast<std::size_t>(r0 * ru);
    n_units = static_cast<std::size_t>((r0 + r1) * ru);
  } else {
    if (rows != nullptr) {
      const std::size_t want = static_cast<std::size_t>(max(1, *rows)) * static_cast<std::size_t>(row_units);
      if (want < units) n_units = want;
    }
    u0 = n_units;
  }
  const std::uint64_t q = *seq;
  const auto slot = static_cast<std::uint32_t>(q % slots);
  if (threadIdx.x < world && threadIdx.x != rank)
    for (std::uint32_t i = 1; load_sys(flags + static_cast<std::size_t>(slot) * world + threadIdx.x) < q; ++i)
      if ((i & 1023U) == 0 && load_sys(abort_word)) break;
  __syncthreads();
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::uint32_t p = 0; p < world; ++p) {
    if (p == rank) continue;
    Unit* out = dst + static_cast<std::size_t>(p) * units;
    const Unit* in =
        reinterpret_cast<const Unit*>(recv_ring + (static_cast<std::size_t>(slot) * world + p) * max_bytes);
    for (std::size_t b = first; b < n_units; b += 4 * stride) {
      Unit v[4] = {};
#pragma unroll
      for (unsigned u = 0; u < 4; ++u)
        if (b + u * stride < n_units) v[u] = __ldcv(in + b + u * stride);
#pragma unroll
      for (unsigned u = 0; u < 4; ++u)
        if (b + u * stride < n_units) {
          const std::size_t i = b + u * stride;
          out[i < u0 ? i : row1_units + (i - u0)] = v[u];
        }
    }
  }
}

// The bulk ring's collect (rdma_gather_plan.hpp bulk_schedule): chunk k of a
// gather is sequence (*seq - lag), staged `lag` stages before this kernel
// runs; origin p's chunk goes to dst + p * origin_stride (the chunk's offset
// within every origin's part is applied by the caller). Otherwise the decode
// collect: wait for every other origin's flag, copy in rank order.
template <class Unit>
__global__ void __launch_bounds__(collect_threads) bulk_collect_kernel(
    Unit* __restrict__ dst, std::size_t units, std::size_t origin_stride, const char* recv_ring,
    const std::uint64_t* flags, const std::uint64_t* seq, std::uint64_t lag, std::uint32_t rank, std::uint32_t world,
    std::uint32_t slots, std::uint64_t chunk_bytes, const std::uint64_t* abort_word) {
  const std::uint64_t q = *seq - lag;
  const auto slot = static_cast<std::uint32_t>(q % slots);
  if (threadIdx.x < world && threadIdx.x != rank)
    for (std::uint32_t i = 1; load_sys(flags + static_cast<std::size_t>(slot) * world + threadIdx.x) < q; ++i)
      if ((i & 1023U) == 0 && load_sys(abort_word)) break;
  __syncthreads();
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::uint32_t p = 0; p < world; ++p) {
    if (p == rank) continue;
    Unit* out = dst + static_cast<std::size_t>(p) * origin_stride;
    const Unit* in =
        reinterpret_cast<const Unit*>(recv_ring + (static_cast<std::size_t>(slot) * world + p) * chunk_bytes);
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
};

// The other end of one (link, device) queue pair.
struct Remote final {
  std::uint64_t recv{};
  std::uint32_t qpn{}, psn{}, rkey{};
  ibv_gid gid{};
};

char* pinned(std::size_t bytes) {
  // malloc'd pages registered with CUDA (mapped: on GB10 the device pointer is
  // the host pointer and the GPU reaches them through its coherent L2 path,
  // unlike cudaHostAlloc memory) and locked (best effort; the NIC's
  // registration pins the rings anyway).
  void* p = nullptr;
  require(posix_memalign(&p, std::size_t{1} << 16, bytes) == 0 && p != nullptr,
          "no memory for " + std::to_string(bytes) + " pinned bytes");
  std::memset(p, 0, bytes);
  static_cast<void>(mlock(p, bytes));
  cuda(cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable), "cudaHostRegister");
  return static_cast<char*>(p);
}

template <class T>
T* device_alias(T* host) {
  void* d = nullptr;
  cuda(cudaHostGetDevicePointer(&d, const_cast<void*>(static_cast<const void*>(host)), 0),
       "cudaHostGetDevicePointer");
  return static_cast<T*>(d);
}

bool post_recvs(ibv_qp* qp, int count) {
  for (int i = 0; i < count; ++i) {
    ibv_recv_wr wr{};
    ibv_recv_wr* bad = nullptr;
    if (ibv_post_recv(qp, &wr, &bad) != 0) return false;
  }
  return true;
}

// Every IPv4 RoCE v2 GID of every active Ethernet RDMA port of this host.
std::vector<RdmaAddress> enumerate_addresses() {
  int count = 0;
  ibv_device** list = ibv_get_device_list(&count);
  require(list != nullptr && count > 0, "no RDMA devices");
  std::vector<RdmaAddress> out;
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
        RdmaAddress address;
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
  std::sort(out.begin(), out.end(), [](const RdmaAddress& a, const RdmaAddress& b) {
    return a.device != b.device ? a.device < b.device : a.gid_index < b.gid_index;
  });
  return out;
}

std::string ipv4_text(std::uint32_t ip) {
  return std::to_string(ip >> 24) + "." + std::to_string((ip >> 16) & 255) + "." + std::to_string((ip >> 8) & 255) +
         "." + std::to_string(ip & 255);
}

void release_nic(Nic& nic) noexcept {
  if (nic.qp) ibv_destroy_qp(nic.qp);
  if (nic.send) ibv_dereg_mr(nic.send);
  if (nic.recv) ibv_dereg_mr(nic.recv);
  if (nic.cq) ibv_destroy_cq(nic.cq);
  if (nic.pd) ibv_dealloc_pd(nic.pd);
  if (nic.ctx) ibv_close_device(nic.ctx);
}

// One (link, device) endpoint: the device's context, a PD, a CQ, both rings
// registered, an RC queue pair in INIT with its receives posted. A partial
// Nic lives in `partial` while it is built, so the owner's destructor releases
// it if anything throws.
Nic open_nic(const RdmaAddress& address, std::random_device& random, char* send_ring, std::size_t send_bytes,
             char* recv_ring, std::size_t recv_bytes, std::vector<Nic>& partial) {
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
  require(slot.send != nullptr, "ibv_reg_mr of the send ring failed on " + address.device);
  slot.recv = ibv_reg_mr(slot.pd, recv_ring, recv_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  require(slot.recv != nullptr, "ibv_reg_mr of the receive ring failed on " + address.device);
  require(ibv_query_gid(slot.ctx, slot.port, slot.gid_index, &slot.gid) == 0 &&
              std::memcmp(slot.gid.raw, address.gid.data(), 16) == 0,
          "the GID table of " + address.device + " changed since enumeration");
  ibv_port_attr port{};
  require(ibv_query_port(slot.ctx, slot.port, &port) == 0 && port.state == IBV_PORT_ACTIVE,
          "port of " + address.device + " is not active");
  slot.mtu = port.active_mtu;   // a path MTU above the link's drops every packet
  ibv_qp_init_attr attr{};
  attr.send_cq = slot.cq;
  attr.recv_cq = slot.cq;
  attr.qp_type = IBV_QPT_RC;
  attr.cap.max_send_wr = 512;
  attr.cap.max_recv_wr = recv_depth;
  attr.cap.max_send_sge = 1;
  attr.cap.max_recv_sge = 1;
  attr.sq_sig_all = 0;
  slot.qp = ibv_create_qp(slot.pd, &attr);
  require(slot.qp != nullptr, "ibv_create_qp failed on " + address.device);
  ibv_qp_attr init{};
  init.qp_state = IBV_QPS_INIT;
  init.pkey_index = 0;
  init.port_num = slot.port;
  init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
  require(ibv_modify_qp(slot.qp, &init, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
          "QP to INIT failed on " + address.device);
  require(post_recvs(slot.qp, recv_depth), "ibv_post_recv failed on " + address.device);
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
          "QP to RTR failed (link " + std::to_string(link) + ", device " + std::to_string(device) + ")");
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
          "QP to RTS failed (link " + std::to_string(link) + ", device " + std::to_string(device) + ")");
}

// One RDMA write with immediate (host-order `imm`); false when the post is refused.
bool post_write(Nic& nic, std::uint32_t lkey, const char* local, std::uint64_t remote_address, std::uint32_t rkey,
                std::uint32_t length, std::uint32_t imm, std::uint64_t wr_id) noexcept {
  ibv_sge sge{reinterpret_cast<std::uint64_t>(local), length, lkey};
  ibv_send_wr wr{};
  wr.wr_id = wr_id;
  wr.sg_list = &sge;
  wr.num_sge = length != 0 ? 1 : 0;
  wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.imm_data = htonl(imm);
  wr.wr.rdma.remote_addr = remote_address;
  wr.wr.rdma.rkey = rkey;
  ibv_send_wr* bad = nullptr;
  return ibv_post_send(nic.qp, &wr, &bad) == 0;
}

// The proxy's core (-1: the last CPU, -2: the one before it).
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

// coolidle phase A (docs/plans/glm-coolidle.md sections 3.4-3.6; the decisions are rdma_idle_gate.hpp's): a ring
// runs its gated proxy loop, proxy_loop<true>, only when its configuration carries a gate and a nonzero park bound,
// which only the GLM engine sets. Otherwise it runs proxy_loop<false>, today's loop: with its `if constexpr (Gated)`
// lines and `// gated` lines and blocks stripped, its source equals the loop before coolidle
// (tests/rdma_gather_gated_diff.py, U8).
bool idle_ring_gated(const RdmaGatherConfig& config) noexcept {
  return idle_gated(config.idle_gate, park_bound(config.idle_nap, config.progress_timeout));
}
// A loop's park state. Inert (it stores scalars and never parks) unless idle_ring_gated(config).
ParkPolicy<> idle_park_policy(const RdmaGatherConfig& config, RdmaIdleRing ring) noexcept {
  return {config.idle_gate, ring, config.idle_strict, config.idle_linger, config.idle_nap, config.progress_timeout};
}
// describe()'s suffix on a gated ring, with the effective (capped) bound.
std::string idle_suffix(const RdmaGatherConfig& config) {
  return std::string("; idle-gated proxy (") + (config.idle_strict ? "strict" : "not strict") + ", parks <= " +
         std::to_string(park_bound(config.idle_nap, config.progress_timeout).count()) + " us after " +
         std::to_string(config.idle_linger.count()) + " us quiet)";
}

class Ring final : public RdmaGather {
 public:
  explicit Ring(const RdmaGatherConfig& config) : config_(config) {
    require(config.world >= 2 && config.world <= 8 && config.rank < config.world, "rank/world differ");
    require(config.max_bytes >= 64 && config.max_bytes % 64 == 0, "max_bytes must be a positive multiple of 64");
    require(config.slots >= 2 && config.slots <= 64, "2..64 slots");
    const auto slots = config.slots, world = static_cast<std::size_t>(config.world);
    send_bytes_ = slots * config.max_bytes;
    recv_bytes_ = slots * world * config.max_bytes;
    const std::size_t meta_words = slots * world + 1 + 2 * slots + 1;
    meta_bytes_ = ((meta_words * 8) + 4095) / 4096 * 4096;
    send_ring_ = pinned(send_bytes_);
    recv_ring_ = pinned(recv_bytes_);
    meta_ = pinned(meta_bytes_);
    auto* meta = reinterpret_cast<std::uint64_t*>(meta_);
    flags_ = meta;
    doorbell_ = flags_ + slots * world;
    sizes_ = doorbell_ + 1;
    sent_ = sizes_ + slots;
    abort_word_ = sent_ + slots;
    cuda(cudaMalloc(reinterpret_cast<void**>(&seq_), 8), "cudaMalloc");
    cuda(cudaMemset(seq_, 0, 8), "cudaMemset");
    cuda(cudaMalloc(reinterpret_cast<void**>(&staged_), 8), "cudaMalloc");
    cuda(cudaMemset(staged_, 0, 8), "cudaMemset");
    cuda(cudaEventCreateWithFlags(&consumed_, cudaEventDisableTiming), "cudaEventCreate");
    send_ring_dev_ = device_alias(send_ring_);
    recv_ring_dev_ = device_alias(recv_ring_);
    flags_dev_ = device_alias(flags_);
    doorbell_dev_ = device_alias(doorbell_);
    sizes_dev_ = device_alias(sizes_);
    sent_dev_ = device_alias(sent_);
    abort_dev_ = device_alias(abort_word_);
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    cpu_ = config.cpu >= 0 ? config.cpu : static_cast<int>(cpus > 0 ? cpus - 1 : -1);
  }

  ~Ring() override {
    // Any kernel still spinning on the rings gives up before they go away.
    if (abort_word_ != nullptr) __atomic_store_n(abort_word_, std::uint64_t{1}, __ATOMIC_RELEASE);
    running_.store(false);
    // coolidle: a parked proxy wakes and sees running_ (a wake that races its park is lost; the bound ends that park)
    if (gated_) config_.idle_gate->wake_all();
    if (proxy_.joinable()) proxy_.join();
    const auto release = [](Nic& nic) {
      if (nic.qp) ibv_destroy_qp(nic.qp);
      if (nic.send) ibv_dereg_mr(nic.send);
      if (nic.recv) ibv_dereg_mr(nic.recv);
      if (nic.cq) ibv_destroy_cq(nic.cq);
      if (nic.pd) ibv_dealloc_pd(nic.pd);
      if (nic.ctx) ibv_close_device(nic.ctx);
    };
    for (auto& link : nics_)
      for (auto& nic : link) release(nic);
    for (auto& nic : partial_) release(nic);
    if (consumed_) static_cast<void>(cudaEventDestroy(consumed_));
    if (seq_) static_cast<void>(cudaFree(seq_));
    if (staged_) static_cast<void>(cudaFree(staged_));
    for (char* ring : {send_ring_, recv_ring_, meta_}) {
      if (ring == nullptr) continue;
      static_cast<void>(cudaHostUnregister(ring));
      std::free(ring);
    }
  }
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;

  [[nodiscard]] std::vector<RdmaAddress> addresses() const override { return enumerate_addresses(); }

  [[nodiscard]] std::vector<std::byte> open(const RdmaPlan& plan,
                                            const std::vector<std::vector<RdmaAddress>>& addresses) override {
    require(!opened_, "already open");
    require(plan.world == config_.world && addresses.size() == config_.world && plan.links.size() == config_.world,
            "plan differs from this collective");
    const auto& mine = plan.links[config_.rank];
    require(!mine.empty() && mine.size() <= 2 && plan.devices_per_link >= 1, "a rank has one or two links");
    plan_ = plan;
    addresses_ = addresses;
    std::random_device random;
    nics_.assign(mine.size(), {});
    for (std::size_t link = 0; link < mine.size(); ++link)
      for (std::size_t device = 0; device < plan.devices_per_link; ++device) {
        require(mine[link].devices.size() == plan.devices_per_link, "link devices differ");
        const auto local = mine[link].devices[device].local;
        require(local < addresses[config_.rank].size(), "plan names an unknown local address");
        nics_[link].push_back(
            open_nic(addresses[config_.rank][local], random, send_ring_, send_bytes_, recv_ring_, recv_bytes_, partial_));
      }
    rdma_plan_detail::Writer w;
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
    require(opened_ && !connected_, "open the ring first, connect once");
    require(infos.size() == config_.world, "one info a rank");
    struct Info final {
      std::uint64_t recv{};
      std::vector<std::array<std::uint32_t, 3>> qps;   // (qpn, psn, rkey) per (link, device), link-major
    };
    std::vector<Info> info(config_.world);
    for (std::uint32_t r = 0; r < config_.world; ++r) {
      rdma_plan_detail::Reader reader(infos[r]);
      info[r].recv = reader.u64();
      for (std::size_t n = plan_.links[r].size() * plan_.devices_per_link; n > 0; --n) {
        std::array<std::uint32_t, 3> qp{};
        for (auto& v : qp) v = reader.u32();
        info[r].qps.push_back(qp);
      }
      require(reader.done(), "rank " + std::to_string(r) + "'s connection info has trailing bytes");
    }
    const auto& mine = plan_.links[config_.rank];
    remote_.assign(mine.size(), {});
    for (std::size_t link = 0; link < mine.size(); ++link) {
      const auto peer = mine[link].peer;
      const auto back = plan_.peer_link(config_.rank, peer);
      require(back < plan_.links[peer].size(), "the peer has no link to this rank");
      for (std::size_t device = 0; device < plan_.devices_per_link; ++device) {
        const auto& qp = info[peer].qps.at(back * plan_.devices_per_link + device);
        Remote remote;
        remote.recv = info[peer].recv;
        remote.qpn = qp[0];
        remote.psn = qp[1];
        remote.rkey = qp[2];
        const auto index = mine[link].devices[device].peer;
        require(index < addresses_[peer].size(), "plan names an unknown peer address");
        std::memcpy(remote.gid.raw, addresses_[peer][index].gid.data(), 16);
        remote_[link].push_back(remote);
        bring_up(nics_[link][device], remote, link, device);
      }
    }
    connected_ = true;
  }

  void start() override {
    require(connected_ && !running_.load() && !started_, "connect the ring first, start once");
    running_.store(true);
    proxy_ = std::thread([this] {
      if (gated_) proxy_loop<true>();
      else proxy_loop<false>();
    });
    started_ = true;
  }

  [[nodiscard]] bool gather(const void* input, void* output, std::size_t bytes, void* stream) noexcept override {
    return gather_impl(input, output, bytes, 0, nullptr, stream);
  }
  [[nodiscard]] bool gather_rows(const void* input, void* output, std::size_t bytes, std::size_t row_bytes,
                                 const int* rows, void* stream) noexcept override {
    if (rows != nullptr && (row_bytes == 0 || row_bytes % 16 != 0 || bytes % row_bytes != 0)) return false;
    return gather_impl(input, output, bytes, row_bytes, rows, stream);
  }
  [[nodiscard]] bool gather_rows2(const void* input, void* output, std::size_t bytes, std::size_t row_bytes,
                                  const int* rows0, const int* rows1, std::size_t row1_at,
                                  void* stream) noexcept override {
    if (rows0 == nullptr || rows1 == nullptr || row_bytes == 0 || row_bytes % 16 != 0 || bytes % row_bytes != 0 ||
        row1_at == 0 || row1_at >= bytes / row_bytes)
      return false;
    return gather_impl(input, output, bytes, row_bytes, rows0, stream, rows1, row1_at);
  }
  [[nodiscard]] bool gather_impl(const void* input, void* output, std::size_t bytes, std::size_t row_bytes,
                                 const int* rows, void* stream, const int* rows1 = nullptr,
                                 std::size_t row1_at = 0) noexcept {
    if (!started_ || failed_.load() || input == nullptr || output == nullptr || bytes == 0 ||
        bytes > config_.max_bytes || stream == nullptr)
      return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    const bool in_place = in == out + static_cast<std::size_t>(config_.rank) * bytes;
    if (!in_place && in < out + static_cast<std::size_t>(config_.world) * bytes && out < in + bytes) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &capture) != cudaSuccess) return false;
    const bool capturing = capture != cudaStreamCaptureStatusNone;
    // Calls on different streams run in call order (a stream waits for the
    // last collect). Inside a capture the event is waited on and recorded as
    // an external event node, so a replayed graph keeps the same order with
    // eager calls around it (a plain wait on an event recorded outside the
    // capture would invalidate it).
    // PDL (rdma_pdl_enabled): eager calls on the previous call's stream skip the event; a switch waits for
    // all of the previous stream's work; a capture keeps the event bracket (after making the event cover
    // the last eager stream's work) and leaves the next eager call to wait for it, as before.
    const bool lazy = pdl_ && !capturing;
    if (lazy) {
      if (s != last_stream_) {
        if (last_stream_ != nullptr &&
            cudaEventRecordWithFlags(consumed_, last_stream_, cudaEventRecordDefault) != cudaSuccess)
          return false;
        if (cudaStreamWaitEvent(s, consumed_, 0U) != cudaSuccess) return false;
      }
    } else {
      if (pdl_ && last_stream_ != nullptr && last_stream_ != s &&
          cudaEventRecordWithFlags(consumed_, last_stream_, cudaEventRecordDefault) != cudaSuccess)
        return false;
      if (cudaStreamWaitEvent(s, consumed_, capturing ? cudaEventWaitExternal : 0U) != cudaSuccess) return false;
    }
    const auto alignment = reinterpret_cast<std::uintptr_t>(in) | reinterpret_cast<std::uintptr_t>(out) | bytes;
    bool ok = false;
    if ((alignment & 15U) == 0) ok = launch<uint4>(in, out, bytes / 16, bytes, in_place, s, rows, row_bytes, rows1, row1_at);
    else if (rows != nullptr) return false;  // gather_rows needs 16-byte units
    else if ((alignment & 3U) == 0) ok = launch<unsigned int>(in, out, bytes / 4, bytes, in_place, s, nullptr, 0);
    else ok = launch<unsigned char>(in, out, bytes, bytes, in_place, s, nullptr, 0);
    if (!ok) return false;
    if (lazy) {
      last_stream_ = s;
      return true;
    }
    last_stream_ = nullptr;
    return cudaEventRecordWithFlags(consumed_, s, capturing ? cudaEventRecordExternal : cudaEventRecordDefault) ==
           cudaSuccess;
  }

  void abort(const char* why) noexcept override {
    fail(why != nullptr ? why : "aborted");
    if (gated_) config_.idle_gate->wake_all();  // coolidle: a parked proxy re-checks now
  }

  [[nodiscard]] std::string failure() const override {
    if (!failed_.load()) return {};
    const std::lock_guard lock(why_mutex_);
    return why_;
  }
  [[nodiscard]] const RdmaGatherConfig& config() const noexcept override { return config_; }
  [[nodiscard]] std::size_t max_bytes() const noexcept override { return config_.max_bytes; }
  [[nodiscard]] std::size_t pinned_bytes() const noexcept override { return send_bytes_ + recv_bytes_ + meta_bytes_; }

  [[nodiscard]] std::string describe() const override {
    std::string out = "RDMA gather rank " + std::to_string(config_.rank) + " of " + std::to_string(config_.world) +
                      ": " + std::to_string(config_.slots) + " slots x " + std::to_string(config_.max_bytes >> 10) +
                      " KiB, " + std::to_string(pinned_bytes() >> 20) + " MiB pinned, proxy cpu " +
                      std::to_string(cpu_);
    if (gated_ && !opened_) return out + idle_suffix(config_);  // coolidle (an ungated ring's line is unchanged)
    if (!opened_) return out;
    for (std::size_t link = 0; link < nics_.size(); ++link) {
      const auto& mine = plan_.links[config_.rank][link];
      out += "; link to rank " + std::to_string(mine.peer) + ":";
      for (std::size_t device = 0; device < nics_[link].size(); ++device) {
        const auto& nic = nics_[link][device];
        out += " " + nic.name + "(gid " + std::to_string(nic.gid_index) + ", " +
               ipv4_text(addresses_[config_.rank][mine.devices[device].local].ipv4) + ")";
      }
    }
    const auto relayed = plan_.relayed_origin(config_.rank);
    if (relayed < config_.world)
      out += "; relays rank " + std::to_string(relayed) + " to rank " + std::to_string(plan_.relay_target[relayed]);
    if (gated_) out += idle_suffix(config_);  // coolidle
    return out;
  }

 private:
  template <class Unit>
  bool launch(const std::byte* in, std::byte* out, std::size_t units, std::size_t bytes, bool in_place,
              cudaStream_t s, const int* rows, std::size_t row_bytes, const int* rows1 = nullptr,
              std::size_t row1_at = 0) noexcept {
    const std::uint64_t rb = row_bytes, ru = row_bytes / sizeof(Unit), r1u = row1_at * ru;
    const auto sblocks = static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, stage_max_blocks));
    Unit* own = in_place ? nullptr : reinterpret_cast<Unit*>(out + static_cast<std::size_t>(config_.rank) * bytes);
    const std::size_t total = units * (config_.world - 1);
    const auto cblocks = static_cast<unsigned>(
        std::clamp<std::size_t>((total + collect_threads * 4 - 1) / (collect_threads * 4), 1, collect_max_blocks));
    if (pdl_) {
      cudaLaunchAttribute attribute{};
      attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attribute.val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t stage{};
      stage.gridDim = dim3(sblocks);
      stage.blockDim = dim3(stage_threads);
      stage.stream = s;
      stage.attrs = &attribute;
      stage.numAttrs = 1;
      if (cudaLaunchKernelEx(&stage, stage_kernel<Unit>, reinterpret_cast<const Unit*>(in), units,
                             static_cast<std::uint64_t>(bytes), send_ring_dev_, sizes_dev_, doorbell_dev_,
                             static_cast<const std::uint64_t*>(sent_dev_), seq_,
                             static_cast<std::uint32_t>(config_.slots), static_cast<std::uint64_t>(config_.max_bytes),
                             static_cast<const std::uint64_t*>(abort_dev_), staged_, own, rows, rb, rows1,
                             r1u) != cudaSuccess)
        return false;
      cudaLaunchConfig_t collect = stage;
      collect.gridDim = dim3(cblocks);
      collect.blockDim = dim3(collect_threads);
      if (cudaLaunchKernelEx(&collect, collect_kernel<Unit>, reinterpret_cast<Unit*>(out), units,
                             static_cast<const char*>(recv_ring_dev_), static_cast<const std::uint64_t*>(flags_dev_),
                             static_cast<const std::uint64_t*>(seq_), static_cast<std::uint32_t>(config_.rank),
                             static_cast<std::uint32_t>(config_.world), static_cast<std::uint32_t>(config_.slots),
                             static_cast<std::uint64_t>(config_.max_bytes),
                             static_cast<const std::uint64_t*>(abort_dev_), rows, ru, rows1, r1u) != cudaSuccess)
        return false;
      return cudaGetLastError() == cudaSuccess;
    }
    stage_kernel<Unit><<<sblocks, stage_threads, 0, s>>>(
        reinterpret_cast<const Unit*>(in), units, bytes, send_ring_dev_, sizes_dev_, doorbell_dev_, sent_dev_, seq_,
        static_cast<std::uint32_t>(config_.slots), config_.max_bytes, abort_dev_, staged_, own, rows, rb, rows1, r1u);
    collect_kernel<Unit><<<cblocks, collect_threads, 0, s>>>(
        reinterpret_cast<Unit*>(out), units, recv_ring_dev_, flags_dev_, seq_, config_.rank, config_.world,
        static_cast<std::uint32_t>(config_.slots), config_.max_bytes, abort_dev_, rows, ru, rows1, r1u);
    return cudaGetLastError() == cudaSuccess;
  }

  void fail(const std::string& why) noexcept {
    if (!failed_.exchange(true)) {
      const std::lock_guard lock(why_mutex_);
      why_ = why;
    }
    __atomic_store_n(abort_word_, std::uint64_t{1}, __ATOMIC_RELEASE);   // the GPU's waits give up
  }

  static std::uint32_t immediate(std::uint32_t origin, std::uint64_t sequence) noexcept {
    return htonl((origin << imm_sequence_bits) | (static_cast<std::uint32_t>(sequence) & imm_sequence_mask));
  }

  // One RDMA write with immediate; false when the post is refused.
  bool post_write(Nic& nic, std::uint32_t lkey, const char* local, std::uint64_t remote_address, std::uint32_t rkey,
                  std::uint32_t length, std::uint32_t imm, std::uint64_t wr_id) noexcept {
    ibv_sge sge{reinterpret_cast<std::uint64_t>(local), length, lkey};
    ibv_send_wr wr{};
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = length != 0 ? 1 : 0;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.imm_data = imm;
    wr.wr.rdma.remote_addr = remote_address;
    wr.wr.rdma.rkey = rkey;
    ibv_send_wr* bad = nullptr;
    return ibv_post_send(nic.qp, &wr, &bad) == 0;
  }

  template <bool Gated>  // gated
  void proxy_loop() {
    if constexpr (Gated) static_cast<void>(set_timer_slack(idle_timer_slack));
    if (cpu_ >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cpu_, &set);
      static_cast<void>(pthread_setaffinity_np(pthread_self(), sizeof(set), &set));
    }
    const std::uint32_t world = config_.world, rank = config_.rank;
    const auto links = static_cast<std::uint32_t>(nics_.size());
    const auto nd = static_cast<std::uint32_t>(plan_.devices_per_link);
    const auto slots = static_cast<std::uint64_t>(config_.slots);
    const std::uint64_t max_bytes = config_.max_bytes;
    const std::uint32_t relay_origin = plan_.relayed_origin(rank);
    const std::size_t relay_out = plan_.relay_out_link(rank);
    std::vector<std::size_t> inbound(world);
    for (std::uint32_t o = 0; o < world; ++o) inbound[o] = plan_.inbound_link(rank, o);
    std::uint64_t posted = 0, relay_posted = 0;
    std::vector<std::uint64_t> done_seq(slots, 0);
    std::vector<std::uint32_t> done(slots, 0);
    std::vector<std::vector<std::uint64_t>> got(world, std::vector<std::uint64_t>(nd, 0));   // per origin: last part a device
    std::vector<std::vector<std::uint32_t>> got_len(world, std::vector<std::uint32_t>(nd, 0));
    std::vector<std::uint64_t> published(world, 0);
    const auto part = [&](std::uint64_t n, std::uint32_t d, std::uint64_t& offset, std::uint32_t& length) {
      // whole 16-byte units a device, the last device takes the rest
      const std::uint64_t unit = ((n / 16) / nd) * 16;
      offset = unit * d;
      length = static_cast<std::uint32_t>(d == nd - 1 ? n - offset : unit);
    };
    ibv_wc wc[64];
    const volatile std::uint64_t* doorbell = doorbell_;
    std::uint64_t waiting_seq = 0;
    auto waiting_since = std::chrono::steady_clock::now();
    std::uint32_t loops = 0;
    [[maybe_unused]] auto park = idle_park_policy(config_, RdmaIdleRing::decode);  // gated
    while (running_.load(std::memory_order_relaxed)) {
      const std::uint64_t ring = *doorbell;
      while (posted < ring) {
        const std::uint64_t q = posted + 1;
        const auto slot = static_cast<std::size_t>(q % slots);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const std::uint64_t n = static_cast<volatile std::uint64_t*>(sizes_)[slot];
        for (std::uint32_t d = 0; d < nd; ++d) {
          std::uint64_t offset{};
          std::uint32_t length{};
          part(n, d, offset, length);
          for (std::uint32_t l = 0; l < links; ++l) {
            const auto& remote = remote_[l][d];
            if (!post_write(nics_[l][d], nics_[l][d].send->lkey, send_ring_ + slot * max_bytes + offset,
                            remote.recv + (slot * world + rank) * max_bytes + offset, remote.rkey, length,
                            immediate(rank, q), q)) {
              fail("ibv_post_send failed");
              return;
            }
          }
        }
        posted = q;
        if constexpr (Gated) park.work();
      }
      if (relay_origin < world) {
        // The relayed origin's parts go on once every device delivered them and
        // this rank has staged the same sequence (sizes[slot] is its size: the
        // ranks call every gather with the same byte count).
        std::uint64_t in = got[relay_origin][0];
        for (std::uint32_t d = 1; d < nd; ++d) in = std::min(in, got[relay_origin][d]);
        while (relay_posted < in && relay_posted < ring) {
          const std::uint64_t q = relay_posted + 1;
          const auto slot = static_cast<std::size_t>(q % slots);
          __atomic_thread_fence(__ATOMIC_ACQUIRE);
          const std::uint64_t n = static_cast<volatile std::uint64_t*>(sizes_)[slot];
          for (std::uint32_t d = 0; d < nd; ++d) {
            std::uint64_t offset{};
            std::uint32_t length{};
            part(n, d, offset, length);
            if (got[relay_origin][d] == q && got_len[relay_origin][d] != length) {
              fail("rank " + std::to_string(relay_origin) + " staged " + std::to_string(got_len[relay_origin][d]) +
                   " bytes for sequence " + std::to_string(q) + ", this rank " + std::to_string(n));
              return;
            }
            auto& nic = nics_[relay_out][d];
            const auto& remote = remote_[relay_out][d];
            const auto at = (slot * world + relay_origin) * max_bytes + offset;
            if (!post_write(nic, nic.recv->lkey, recv_ring_ + at, remote.recv + at, remote.rkey, length,
                            immediate(relay_origin, q), q | relay_wr)) {
              fail("ibv_post_send of a relayed slot failed");
              return;
            }
          }
          relay_posted = q;
          if constexpr (Gated) park.work();
        }
      }
      for (std::uint32_t l = 0; l < links; ++l)
        for (std::uint32_t d = 0; d < nd; ++d) {
          const int k = ibv_poll_cq(nics_[l][d].cq, 64, wc);
          if (k < 0) {
            fail("ibv_poll_cq failed");
            return;
          }
          if constexpr (Gated) if (k > 0) park.work();
          for (int i = 0; i < k; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
              fail(std::string("RDMA completion: ") + ibv_wc_status_str(wc[i].status) + " on " + nics_[l][d].name);
              return;
            }
            if (wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
              const std::uint32_t imm = ntohl(wc[i].imm_data);
              const std::uint32_t origin = imm >> imm_sequence_bits;
              if (wc[i].qp_num != nics_[l][d].qp->qp_num || origin >= world || origin == rank ||
                  inbound[origin] != l) {
                fail("a write arrived from an unexpected origin or queue pair");
                return;
              }
              // a device delivers an origin's parts in order: the immediate's 28 bits extend its last sequence
              std::uint64_t q = (got[origin][d] & ~static_cast<std::uint64_t>(imm_sequence_mask)) |
                                (imm & imm_sequence_mask);
              if (q <= got[origin][d]) q += std::uint64_t{1} << imm_sequence_bits;
              got[origin][d] = q;
              got_len[origin][d] = wc[i].byte_len;
              // a sequence is in once every device has delivered its part (an origin may be a gather ahead)
              std::uint64_t in = got[origin][0];
              for (std::uint32_t x = 1; x < nd; ++x) in = std::min(in, got[origin][x]);
              while (published[origin] < in) {
                const std::uint64_t r = ++published[origin];
                __atomic_store_n(flags_ + static_cast<std::size_t>(r % slots) * world + origin, r, __ATOMIC_RELEASE);
              }
              if (!post_recvs(nics_[l][d].qp, 1)) {
                fail("ibv_post_recv failed");
                return;
              }
            } else if ((wc[i].wr_id & relay_wr) == 0) {
              const std::uint64_t q = wc[i].wr_id;
              const auto slot = static_cast<std::size_t>(q % slots);
              if (done_seq[slot] != q) {
                done_seq[slot] = q;
                done[slot] = 0;
              }
              if (++done[slot] == links * nd) __atomic_store_n(sent_ + slot, q, __ATOMIC_RELEASE);
            }
          }
        }
      // Fail closed: a sequence this rank staged whose peers' bytes do not
      // arrive within the progress timeout (a rank that hung, not died).
      if ((++loops & 1023U) == 0) {
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        std::uint32_t who = world;
        for (std::uint32_t o = 0; o < world; ++o)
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
      if constexpr (Gated) {  // gated
        // coolidle (design 3.6): park once the rank is idle and the ring has been quiet for the linger (a
        // follower's decode ring naps). The wake iteration posts, relays, drains and runs the progress check above.
        if (park.end_iteration()) {
          const ParkStep step = park.park(doorbell, posted);
          if (step.parked) loops |= 1023U;
          if (step.turned_off)
            std::fprintf(stderr, "RDMA gather rank %u: idle parking turned off: %s; the proxy spins from now on\n",
                         rank, park.off_reason());
        }
      }  // gated
    }
  }

  RdmaGatherConfig config_;
  const bool gated_ = idle_ring_gated(config_);  // coolidle: the proxy runs proxy_loop<true> (start())
  RdmaPlan plan_;
  std::vector<std::vector<RdmaAddress>> addresses_;
  std::vector<std::vector<Nic>> nics_;      // [link][device]
  std::vector<Nic> partial_;                // a Nic under construction (released on a throw)
  std::vector<std::vector<Remote>> remote_; // [link][device]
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
  std::uint64_t* seq_{};     // device: gathers so far
  unsigned* staged_{};       // device: blocks of the current staging launch done copying
  cudaEvent_t consumed_{};
  const bool pdl_ = rdma_pdl_enabled();
  cudaStream_t last_stream_{};  // PDL: the stream of the last eager call (nullptr: none, or a capture since)
  int cpu_{-1};
  bool opened_{}, connected_{}, started_{};
  std::thread proxy_;
  std::atomic_bool running_{false};
  std::atomic_bool failed_{false};
  mutable std::mutex why_mutex_;
  std::string why_;
};

// ---- P1a: the bulk ring (MIRAGE_V41_PREFILL_RDMA_GATHER) ---------------------
// Prefill-size gathers (MBs per rank) over the same cables as the decode ring,
// on queue pairs, rings and a proxy thread of their own: a gather of B bytes
// is ceil(B / chunk) sequences issued as bulk_schedule orders them (at most
// slots / 2 staged ahead of the oldest uncollected one: the slot-reuse
// argument of rdma_gather_plan.hpp), so the stage copy of chunk k + 1, the
// wire time of chunk k, the relays and the collect of chunk k - 1 overlap.
// The proxy decisions are RdmaBulkProxy's (rdma_bulk_proxy.hpp; the host
// test drives the same object over a simulated ring); with the split relay
// every directed link carries 1.5 chunks per sequence. The stage kernel is the
// decode ring's; the collect reads its sequence as *seq - lag. Fail closed as
// the decode ring (abort word, progress timeout, completion errors).
class BulkRing final : public RdmaGather {
 public:
  explicit BulkRing(const RdmaGatherConfig& config) : config_(config), window_(config.slots / 2) {
    require(config.bulk, "the bulk ring needs a bulk configuration");
    require(config.world >= 2 && config.world <= 8 && config.rank < config.world, "rank/world differ");
    require(config.max_bytes >= 64 && config.max_bytes % 64 == 0 && config.max_bytes <= (std::size_t{1} << 30),
            "the bulk chunk must be a multiple of 64 bytes up to 1 GiB");
    require(config.slots >= 4 && config.slots <= 64, "4..64 bulk slots");
    const auto slots = config.slots, world = static_cast<std::size_t>(config.world);
    send_bytes_ = slots * config.max_bytes;
    recv_bytes_ = slots * world * config.max_bytes;
    const std::size_t meta_words = slots * world + 1 + 2 * slots + 1;
    meta_bytes_ = ((meta_words * 8) + 4095) / 4096 * 4096;
    send_ring_ = pinned(send_bytes_);
    recv_ring_ = pinned(recv_bytes_);
    meta_ = pinned(meta_bytes_);
    auto* meta = reinterpret_cast<std::uint64_t*>(meta_);
    flags_ = meta;
    doorbell_ = flags_ + slots * world;
    sizes_ = doorbell_ + 1;
    sent_ = sizes_ + slots;
    abort_word_ = sent_ + slots;
    cuda(cudaMalloc(reinterpret_cast<void**>(&seq_), 8), "cudaMalloc");
    cuda(cudaMemset(seq_, 0, 8), "cudaMemset");
    cuda(cudaMalloc(reinterpret_cast<void**>(&staged_), 8), "cudaMalloc");
    cuda(cudaMemset(staged_, 0, 8), "cudaMemset");
    cuda(cudaEventCreateWithFlags(&consumed_, cudaEventDisableTiming), "cudaEventCreate");
    send_ring_dev_ = device_alias(send_ring_);
    recv_ring_dev_ = device_alias(recv_ring_);
    flags_dev_ = device_alias(flags_);
    doorbell_dev_ = device_alias(doorbell_);
    sizes_dev_ = device_alias(sizes_);
    sent_dev_ = device_alias(sent_);
    abort_dev_ = device_alias(abort_word_);
    cpu_ = proxy_cpu(config.cpu);
  }

  ~BulkRing() override {
    if (abort_word_ != nullptr) __atomic_store_n(abort_word_, std::uint64_t{1}, __ATOMIC_RELEASE);
    running_.store(false);
    // coolidle: a parked proxy wakes and sees running_ (a wake that races its park is lost; the bound ends that park)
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
  BulkRing(const BulkRing&) = delete;
  BulkRing& operator=(const BulkRing&) = delete;

  [[nodiscard]] std::vector<RdmaAddress> addresses() const override { return enumerate_addresses(); }

  [[nodiscard]] std::vector<std::byte> open(const RdmaPlan& plan,
                                            const std::vector<std::vector<RdmaAddress>>& addresses) override {
    require(!opened_, "already open");
    require(plan.world == config_.world && addresses.size() == config_.world && plan.links.size() == config_.world &&
                plan.devices_per_link == config_.devices_per_link,
            "plan differs from this bulk ring");
    const auto& mine = plan.links[config_.rank];
    require(!mine.empty() && mine.size() <= 2 && plan.devices_per_link >= 1, "a rank has one or two links");
    plan_ = plan;
    addresses_ = addresses;
    core_ = std::make_unique<RdmaBulkProxy>(plan, bulk_routes(plan, config_.split_relay), config_.rank,
                                            config_.slots, config_.max_bytes);
    std::random_device random;
    nics_.assign(mine.size(), {});
    for (std::size_t link = 0; link < mine.size(); ++link)
      for (std::size_t device = 0; device < plan.devices_per_link; ++device) {
        require(mine[link].devices.size() == plan.devices_per_link, "link devices differ");
        const auto local = mine[link].devices[device].local;
        require(local < addresses[config_.rank].size(), "plan names an unknown local address");
        nics_[link].push_back(open_nic(addresses[config_.rank][local], random, send_ring_, send_bytes_, recv_ring_,
                                       recv_bytes_, partial_));
      }
    rdma_plan_detail::Writer w;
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
    require(opened_ && !connected_, "open the bulk ring first, connect once");
    require(infos.size() == config_.world, "one info a rank");
    std::vector<std::uint64_t> recv(config_.world);
    std::vector<std::vector<std::array<std::uint32_t, 3>>> qps(config_.world);
    for (std::uint32_t r = 0; r < config_.world; ++r) {
      rdma_plan_detail::Reader reader(infos[r]);
      recv[r] = reader.u64();
      for (std::size_t n = plan_.links[r].size() * plan_.devices_per_link; n > 0; --n) {
        std::array<std::uint32_t, 3> qp{};
        for (auto& v : qp) v = reader.u32();
        qps[r].push_back(qp);
      }
      require(reader.done(), "rank " + std::to_string(r) + "'s bulk connection info has trailing bytes");
    }
    const auto& mine = plan_.links[config_.rank];
    remote_.assign(mine.size(), {});
    for (std::size_t link = 0; link < mine.size(); ++link) {
      const auto peer = mine[link].peer;
      const auto back = plan_.peer_link(config_.rank, peer);
      require(back < plan_.links[peer].size(), "the peer has no link to this rank");
      for (std::size_t device = 0; device < plan_.devices_per_link; ++device) {
        const auto& qp = qps[peer].at(back * plan_.devices_per_link + device);
        Remote remote;
        remote.recv = recv[peer];
        remote.qpn = qp[0];
        remote.psn = qp[1];
        remote.rkey = qp[2];
        const auto index = mine[link].devices[device].peer;
        require(index < addresses_[peer].size(), "plan names an unknown peer address");
        std::memcpy(remote.gid.raw, addresses_[peer][index].gid.data(), 16);
        remote_[link].push_back(remote);
        bring_up(nics_[link][device], remote, link, device);
      }
    }
    connected_ = true;
  }

  void start() override {
    require(connected_ && !running_.load() && !started_, "connect the bulk ring first, start once");
    running_.store(true);
    proxy_ = std::thread([this] {
      if (gated_) proxy_loop<true>();
      else proxy_loop<false>();
    });
    started_ = true;
  }

  [[nodiscard]] bool gather(const void* input, void* output, std::size_t bytes, void* stream) noexcept override {
    if (!started_ || failed_.load() || input == nullptr || output == nullptr || bytes == 0 || stream == nullptr)
      return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    const bool in_place = in == out + static_cast<std::size_t>(config_.rank) * bytes;
    if (!in_place && in < out + static_cast<std::size_t>(config_.world) * bytes && out < in + bytes) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &capture) != cudaSuccess) return false;
    const bool capturing = capture != cudaStreamCaptureStatusNone;
    if (cudaStreamWaitEvent(s, consumed_, capturing ? cudaEventWaitExternal : 0U) != cudaSuccess) return false;
    const auto alignment = reinterpret_cast<std::uintptr_t>(in) | reinterpret_cast<std::uintptr_t>(out) | bytes |
                           config_.max_bytes;
    bool ok = false;
    if ((alignment & 15U) == 0) ok = launch<uint4>(in, out, bytes, in_place, s);
    else if ((alignment & 3U) == 0) ok = launch<unsigned int>(in, out, bytes, in_place, s);
    else ok = launch<unsigned char>(in, out, bytes, in_place, s);
    if (!ok) return false;
    return cudaEventRecordWithFlags(consumed_, s, capturing ? cudaEventRecordExternal : cudaEventRecordDefault) ==
           cudaSuccess;
  }

  void abort(const char* why) noexcept override {
    fail(why != nullptr ? why : "aborted");
    if (gated_) config_.idle_gate->wake_all();  // coolidle: a parked proxy re-checks now
  }
  [[nodiscard]] std::string failure() const override {
    if (!failed_.load()) return {};
    const std::lock_guard lock(why_mutex_);
    return why_;
  }
  [[nodiscard]] const RdmaGatherConfig& config() const noexcept override { return config_; }
  [[nodiscard]] std::size_t max_bytes() const noexcept override { return std::numeric_limits<std::size_t>::max(); }
  [[nodiscard]] std::size_t pinned_bytes() const noexcept override { return send_bytes_ + recv_bytes_ + meta_bytes_; }

  [[nodiscard]] std::string describe() const override {
    std::string out = "RDMA bulk gather rank " + std::to_string(config_.rank) + " of " +
                      std::to_string(config_.world) + ": " + std::to_string(config_.slots) + " slots x " +
                      std::to_string(config_.max_bytes >> 10) + " KiB (window " + std::to_string(window_) +
                      "), relay " + (config_.split_relay && config_.world == 4 ? "split" : "single") + ", " +
                      std::to_string(pinned_bytes() >> 20) + " MiB pinned, proxy cpu " + std::to_string(cpu_);
    if (gated_ && !opened_) return out + idle_suffix(config_);  // coolidle (an ungated ring's line is unchanged)
    if (!opened_) return out;
    for (std::size_t link = 0; link < nics_.size(); ++link) {
      const auto& mine = plan_.links[config_.rank][link];
      out += "; link to rank " + std::to_string(mine.peer) + ":";
      for (std::size_t device = 0; device < nics_[link].size(); ++device)
        out += " " + nics_[link][device].name + "(gid " + std::to_string(nics_[link][device].gid_index) + ")";
    }
    if (gated_) out += idle_suffix(config_);  // coolidle
    return out;
  }

 private:
  template <class Unit>
  bool launch(const std::byte* in, std::byte* out, std::size_t bytes, bool in_place, cudaStream_t s) noexcept {
    const std::size_t chunk = config_.max_bytes;
    const std::size_t chunks = bulk_chunks(bytes, chunk);
    const std::size_t origin_stride = bytes / sizeof(Unit);
    return bulk_visit(chunks, window_, [&](const RdmaBulkOp& op) {
      const auto part = bulk_chunk(bytes, chunk, op.chunk);
      const std::size_t units = part.length / sizeof(Unit);
      if (op.stage) {
        const auto sblocks =
            static_cast<unsigned>(std::clamp<std::size_t>((units + 1023) / 1024, 1, stage_max_blocks));
        Unit* own = in_place ? nullptr
                             : reinterpret_cast<Unit*>(out + static_cast<std::size_t>(config_.rank) * bytes + part.offset);
        stage_kernel<Unit><<<sblocks, stage_threads, 0, s>>>(
            reinterpret_cast<const Unit*>(in + part.offset), units, part.length, send_ring_dev_, sizes_dev_,
            doorbell_dev_, sent_dev_, seq_, static_cast<std::uint32_t>(config_.slots), chunk, abort_dev_, staged_,
            own);
      } else {
        const std::size_t total = units * (config_.world - 1);
        const auto cblocks = static_cast<unsigned>(
            std::clamp<std::size_t>((total + collect_threads * 4 - 1) / (collect_threads * 4), 1, collect_max_blocks));
        bulk_collect_kernel<Unit><<<cblocks, collect_threads, 0, s>>>(
            reinterpret_cast<Unit*>(out + part.offset), units, origin_stride, recv_ring_dev_, flags_dev_, seq_,
            op.lag, config_.rank, config_.world, static_cast<std::uint32_t>(config_.slots), chunk, abort_dev_);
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

  // The posts the core decided, in order; false (and failed) when one is refused.
  bool flush(std::vector<RdmaPost>& posts) noexcept {
    for (const auto& p : posts) {
      auto& nic = nics_[p.link][p.device];
      const auto& remote = remote_[p.link][p.device];
      const char* local = (p.relay ? recv_ring_ : send_ring_) + p.local;
      if (!post_write(nic, p.relay ? nic.recv->lkey : nic.send->lkey, local, remote.recv + p.remote, remote.rkey,
                      p.length, p.immediate, p.sequence | (p.relay ? relay_wr : 0))) {
        fail(p.relay ? "ibv_post_send of a relayed bulk part failed" : "ibv_post_send of a bulk part failed");
        posts.clear();
        return false;
      }
    }
    posts.clear();
    return true;
  }

  template <bool Gated>  // gated
  void proxy_loop() {
    if constexpr (Gated) static_cast<void>(set_timer_slack(idle_timer_slack));
    pin_thread(cpu_);
    auto& core = *core_;
    const std::uint32_t world = config_.world;
    const auto links = nics_.size();
    const auto nd = plan_.devices_per_link;
    const auto slots = static_cast<std::uint64_t>(config_.slots);
    std::vector<RdmaPost> posts;
    posts.reserve(64);
    std::vector<std::pair<std::uint32_t, std::uint64_t>> complete;
    complete.reserve(16);
    std::string error;
    ibv_wc wc[64];
    const volatile std::uint64_t* doorbell = doorbell_;
    std::uint64_t waiting_seq = 0;
    auto waiting_since = std::chrono::steady_clock::now();
    std::uint32_t loops = 0;
    [[maybe_unused]] auto park = idle_park_policy(config_, RdmaIdleRing::bulk);  // gated
    while (running_.load(std::memory_order_relaxed)) {
      const std::uint64_t ring = *doorbell;
      while (core.staged() < ring) {
        const std::uint64_t q = core.staged() + 1;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const std::uint64_t n = static_cast<volatile std::uint64_t*>(sizes_)[q % slots];
        if (!core.stage(q, n, posts, error)) {
          fail(error);
          return;
        }
        if constexpr (Gated) park.work();
      }
      if (!core.relays(posts, error)) {
        fail(error);
        return;
      }
      if constexpr (Gated) if (!posts.empty()) park.work();
      if (!flush(posts)) return;
      for (std::size_t l = 0; l < links; ++l)
        for (std::size_t d = 0; d < nd; ++d) {
          const int k = ibv_poll_cq(nics_[l][d].cq, 64, wc);
          if (k < 0) {
            fail("ibv_poll_cq failed");
            return;
          }
          if constexpr (Gated) if (k > 0) park.work();
          for (int i = 0; i < k; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
              fail(std::string("RDMA bulk completion: ") + ibv_wc_status_str(wc[i].status) + " on " +
                   nics_[l][d].name);
              return;
            }
            if (wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
              complete.clear();
              if (wc[i].qp_num != nics_[l][d].qp->qp_num ||
                  !core.receive(l, static_cast<std::uint32_t>(d), ntohl(wc[i].imm_data), wc[i].byte_len, complete,
                                error)) {
                fail(error.empty() ? std::string("a bulk write arrived on an unexpected queue pair") : error);
                return;
              }
              for (const auto& [origin, q] : complete)
                __atomic_store_n(flags_ + static_cast<std::size_t>(q % slots) * world + origin, q, __ATOMIC_RELEASE);
              if (!post_recvs(nics_[l][d].qp, 1)) {
                fail("ibv_post_recv failed");
                return;
              }
            } else if ((wc[i].wr_id & relay_wr) == 0) {
              if (const auto q = core.sent(wc[i].wr_id); q != 0)
                __atomic_store_n(sent_ + q % slots, q, __ATOMIC_RELEASE);
            }
          }
        }
      // Fail closed: a sequence this rank staged whose bytes some origin does
      // not deliver within the progress timeout.
      if ((++loops & 1023U) == 0) {
        const auto [oldest, who] = core.owed();
        if (who < world) {
          const auto now = std::chrono::steady_clock::now();
          if (waiting_seq != oldest) {
            waiting_seq = oldest;
            waiting_since = now;
          } else if (now - waiting_since > config_.progress_timeout) {
            fail("rank " + std::to_string(who) + " delivered no bulk bytes for sequence " + std::to_string(oldest) +
                 " within " + std::to_string(config_.progress_timeout.count()) + " s");
            return;
          }
        } else {
          waiting_seq = 0;
        }
      }
      if constexpr (Gated) {  // gated
        // coolidle (design 3.5-3.6): park once the rank is idle and the ring has been quiet for the linger. The
        // wake iteration stages, relays, flushes, drains and runs the progress check above.
        if (park.end_iteration()) {
          const ParkStep step = park.park(doorbell, core.staged());
          if (step.parked) loops |= 1023U;
          if (step.turned_off)
            std::fprintf(stderr, "RDMA bulk gather rank %u: idle parking turned off: %s; the proxy spins from now on\n",
                         config_.rank, park.off_reason());
        }
      }  // gated
    }
  }

  RdmaGatherConfig config_;
  const bool gated_ = idle_ring_gated(config_);  // coolidle: the proxy runs proxy_loop<true> (start())
  std::size_t window_;
  RdmaPlan plan_;
  std::unique_ptr<RdmaBulkProxy> core_;
  std::vector<std::vector<RdmaAddress>> addresses_;
  std::vector<std::vector<Nic>> nics_;      // [link][device]
  std::vector<Nic> partial_;
  std::vector<std::vector<Remote>> remote_; // [link][device]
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
  int cpu_{-1};
  bool opened_{}, connected_{}, started_{};
  std::thread proxy_;
  std::atomic_bool running_{false};
  std::atomic_bool failed_{false};
  mutable std::mutex why_mutex_;
  std::string why_;
};

}  // namespace

std::unique_ptr<RdmaGather> create_rdma_gather(const RdmaGatherConfig& config) {
  if (config.bulk) return std::make_unique<BulkRing>(config);
  return std::make_unique<Ring>(config);
}

}  // namespace mirage::tp2_serving
