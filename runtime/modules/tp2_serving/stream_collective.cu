// CUDA side of the stream-ordered co-located collective (module S4,
// stream_protocol.hpp): host-segment mapping, the stream waits / writes, the
// publish kernel and the checked consume kernel. The element code is
// stream_protocol.hpp's (r4_fold.hpp's element functions for the fold).
//
// Waits (MIRAGE_V41_STREAM_WAIT):
//   memop  (default) cuStreamBatchMemOp of GEQ waits: GPU front-end semaphore
//          acquires; no SM is held, so the co-located rank processes'
//          contexts keep running while this stream waits. Released (not
//          timed out) on failure; see stream_protocol.hpp.
//   kernel a one-warp spinning kernel that also reads the co-located abort
//          words and traps on them or on its device-clock timeout
//          (MIRAGE_V41_STREAM_SPIN_TIMEOUT_S, default 300). It HOLDS an SM
//          and its context's time slice while it spins: with two processes
//          time-slicing one GPU the peer it waits for may only run at the
//          next slice. An A/B arm and a fallback where stream memory
//          operations are refused, not the default.
// The round's record is written only after the whole part copy is complete
// and fenced (decode sizes: one block, its thread 0 after a barrier; larger
// parts: a one-thread commit kernel after the copy kernel), and its round
// field last, so a record that names a round vouches for that round's data,
// even for a reader whose wait was released early. No atomics on the mapped
// host memory.
#include "stream_protocol.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mirage::tp2_serving {
namespace {

constexpr unsigned publish_threads = 1024, publish_max_blocks = 64;
// Up to this many bytes a part is copied by one block, which then commits.
constexpr std::uint64_t publish_one_block_bytes = 256 * 1024;
constexpr unsigned consume_threads = 256, consume_max_blocks = 512;

__device__ __forceinline__ std::uint64_t device_clock_ns() {
  std::uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ void commit_record(const StreamPublish& p) {
  __threadfence_system();
  volatile StreamRecord* record = p.record;
  record->kind = p.value.kind;
  record->root = p.value.root;
  record->element = p.value.element;
  record->sequence = p.value.sequence;
  record->count = p.value.count;
  record->offset = p.value.offset;
  record->n = p.value.n;
  record->publish_ns = device_clock_ns();
  __threadfence_system();
  record->round = p.value.round;  // last: a reader matching the round sees the rest
  __threadfence_system();
}

// Part copy (16-byte units when both ends allow it); `commit`: a one-block
// launch whose thread 0 writes the record after the barrier.
__global__ void __launch_bounds__(publish_threads) stream_publish_kernel(StreamPublish p, bool commit) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  if (p.bytes != 0) {
    const bool vector = (reinterpret_cast<std::uintptr_t>(p.slot) | reinterpret_cast<std::uintptr_t>(p.input) |
                         p.bytes) % 16 == 0;
    if (vector) {
      const auto* in = reinterpret_cast<const uint4*>(p.input);
      auto* out = reinterpret_cast<uint4*>(p.slot);
      for (std::size_t i = tid; i < p.bytes / 16; i += stride) out[i] = in[i];
    } else {
      for (std::size_t i = tid; i < p.bytes; i += stride) p.slot[i] = p.input[i];
    }
  }
  if (!commit) return;
  __syncthreads();
  if (threadIdx.x == 0) commit_record(p);
}
__global__ void stream_commit_kernel(StreamPublish p) { commit_record(p); }

// Every block admits the round (thread 0: abort words, every part's record)
// or traps; then the grid-stride element loop.
__global__ void __launch_bounds__(consume_threads) stream_consume_kernel(StreamConsume c) {
  __shared__ bool admitted;
  if (threadIdx.x == 0) {
    const auto start = device_clock_ns();
    admitted = stream_round_admitted(c);
    if (admitted && blockIdx.x == 0 && c.stats != nullptr && c.own != nullptr) {
      // Statistics only (plain read-add-write: two streams' consumes may race).
      volatile unsigned long long* stats = c.stats;
      stats[0] = stats[0] + 1;
      stats[1] = stats[1] + (start - stream_load(&c.own->publish_ns));
    }
  }
  __syncthreads();
  if (!admitted) __trap();  // never output: the context error fails this rank's next call
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < c.expect.n; i += stride)
    stream_consume_element(c, i);
}

__global__ void stream_spin_wait_kernel(StreamWaits w, std::uint64_t timeout_ns) {
  if (threadIdx.x != 0) return;
  const auto deadline = device_clock_ns() + timeout_ns;
  for (std::uint32_t i = 0; i < w.count; ++i)
    for (std::uint32_t spins = 0; !stream_reached(stream_load(w.word[i]), w.value[i]); ++spins) {
      if ((spins & 63U) == 63U) {
        for (std::uint32_t a = 0; a < w.aborts; ++a)
          if (stream_load(w.abort[a]) != 0) __trap();
        if (device_clock_ns() > deadline) __trap();
      }
      __nanosleep(256);
    }
}

unsigned blocks_for(std::uint64_t units, unsigned threads, unsigned max_blocks) {
  const auto needed = (units + threads - 1) / threads;
  return static_cast<unsigned>(needed == 0 ? 1 : needed < max_blocks ? needed : max_blocks);
}

bool map(void* host, std::size_t bytes, void** device) noexcept {
  CUdeviceptr address{};
  if (cuMemHostRegister(host, bytes, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP) != CUDA_SUCCESS)
    return false;
  if (cuMemHostGetDevicePointer(&address, host, 0) != CUDA_SUCCESS) {
    static_cast<void>(cuMemHostUnregister(host));
    return false;
  }
  *device = reinterpret_cast<void*>(address);
  return true;
}
void unmap(void* host) noexcept { static_cast<void>(cuMemHostUnregister(host)); }

bool wait_memop(void* stream, const StreamWaits& waits) noexcept {
  if (waits.count == 0) return true;
  if (waits.count > StreamWaits::max) return false;
  CUstreamBatchMemOpParams params[StreamWaits::max]{};
  for (std::uint32_t i = 0; i < waits.count; ++i) {
    params[i].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    params[i].waitValue.address = reinterpret_cast<CUdeviceptr>(waits.word[i]);
    params[i].waitValue.value = waits.value[i];
    params[i].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
  }
  return cuStreamBatchMemOp(static_cast<CUstream>(stream), waits.count, params, 0) == CUDA_SUCCESS;
}

std::uint64_t spin_timeout_ns() {
  const char* text = std::getenv("MIRAGE_V41_STREAM_SPIN_TIMEOUT_S");
  if (text == nullptr || *text == '\0') return 300ULL * 1000000000ULL;
  char* end = nullptr;
  const auto seconds = std::strtoull(text, &end, 10);
  if (end == text || *end != '\0' || seconds == 0 || seconds > 86400)
    throw std::runtime_error("MIRAGE_V41_STREAM_SPIN_TIMEOUT_S must be an integer in [1, 86400]");
  return seconds * 1000000000ULL;
}

bool wait_kernel(void* stream, const StreamWaits& waits) noexcept {
  if (waits.count == 0) return true;
  static const std::uint64_t timeout = []() -> std::uint64_t {
    try {
      return spin_timeout_ns();
    } catch (...) {
      return 0ULL;
    }
  }();
  if (timeout == 0) return false;
  stream_spin_wait_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(waits, timeout);
  return cudaGetLastError() == cudaSuccess;
}

bool write(void* stream, std::uint32_t* word, std::uint32_t value) noexcept {
  return cuStreamWriteValue32(static_cast<CUstream>(stream), reinterpret_cast<CUdeviceptr>(word), value,
                              CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS;
}

bool publish(void* stream, const StreamPublish& p) noexcept {
  if (p.record == nullptr || (p.bytes != 0 && (p.slot == nullptr || p.input == nullptr))) return false;
  const auto s = static_cast<cudaStream_t>(stream);
  if (p.bytes <= publish_one_block_bytes) {
    stream_publish_kernel<<<1, publish_threads, 0, s>>>(p, true);
    return cudaGetLastError() == cudaSuccess;
  }
  const auto units = p.bytes % 16 == 0 ? p.bytes / 16 : p.bytes;
  stream_publish_kernel<<<blocks_for(units, publish_threads, publish_max_blocks), publish_threads, 0, s>>>(p, false);
  if (cudaGetLastError() != cudaSuccess) return false;
  stream_commit_kernel<<<1, 1, 0, s>>>(p);
  return cudaGetLastError() == cudaSuccess;
}

bool consume(void* stream, const StreamConsume& c) noexcept {
  if (c.output == nullptr || c.world < 2 || c.world > stream_max_world) return false;
  stream_consume_kernel<<<blocks_for(c.expect.n, consume_threads, consume_max_blocks), consume_threads, 0,
                          static_cast<cudaStream_t>(stream)>>>(c);
  return cudaGetLastError() == cudaSuccess;
}

bool capturing(void* stream) noexcept {
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  return cuStreamIsCapturing(static_cast<CUstream>(stream), &status) != CUDA_SUCCESS ||
         status != CU_STREAM_CAPTURE_STATUS_NONE;
}

}  // namespace

const StreamDevice& cuda_stream_device() {
  static const StreamDevice memop{map, unmap, wait_memop, write, publish, consume, capturing, "memop"};
  static const StreamDevice kernel{map, unmap, wait_kernel, write, publish, consume, capturing, "kernel"};
  const char* text = std::getenv("MIRAGE_V41_STREAM_WAIT");
  if (text == nullptr || *text == '\0' || std::string_view(text) == "memop") return memop;
  if (std::string_view(text) == "kernel") {
    static_cast<void>(spin_timeout_ns());  // a malformed timeout fails here, at start
    return kernel;
  }
  throw std::runtime_error("MIRAGE_V41_STREAM_WAIT must be memop (default) or kernel, got \"" + std::string(text) +
                           "\"");
}

}  // namespace mirage::tp2_serving
