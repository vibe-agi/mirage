// Module S4 on a GPU (GB10 window; not part of ctest): every step forks its
// processes before any CUDA call, each process has its own context on device
// 0, as the co-located rank processes of the serve do. Needs >= 1 GiB of
// /dev/shm (docker: --shm-size=1g or --ipc=host).
//
//   --probe            device attributes and what the stream mode depends on:
//                      cuMemHostRegister(DEVICEMAP) of a /dev/shm MAP_SHARED
//                      mapping, its device pointer, a stream memory-op wait on
//                      it released by a host write, CUDA IPC support (for the
//                      record), MPS.
//   --pingpong [N]     two processes, two contexts, one GPU: stream A writes
//                      ping = k and waits pong >= k, stream B waits ping >= k
//                      and writes pong = k, N rounds enqueued up front: the
//                      round trip across contexts with no host involvement;
//                      then with a W us busy kernel on each side before its
//                      write (vs the serial ideal 2 W: the context switch
//                      cost); then the same with the spinning wait kernel
//                      (MIRAGE_V41_STREAM_WAIT=kernel's primitive).
//   --collective [m1|m2]  four rank processes, the real collective
//                      (SocketCollective with CudaSocketMemory and the CUDA R4
//                      device), plan 0,1,2,3 (m1) or 0,1|2,3 emulated on one
//                      host (m2: the proxies over loopback TCP): R4 FP32/BF16,
//                      gathers and broadcasts against the host reference
//                      (r4_fold.hpp; NaN-ness and every non-NaN bit), then the
//                      A/B bench: socket vs shm vs stream, per-call latency at
//                      16 KB and a decode-like loop (a busy kernel of W us,
//                      then a 16 KB all-reduce) in ms per 140 collectives.
//   --kill             four stream ranks; rank 3 exits during enqueued rounds:
//                      every other rank fails within seconds (trap or refused
//                      call) and its output buffer (host-mapped, readable after
//                      a context error) keeps its sentinel.
// No argument: all of them (m1 and m2), exit status 1 on any failure.
#include "socket_collective.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace tp = mirage::tp2_serving;
namespace wire = mirage::expert_transport;

// The busy kernel lives in stream_collective_gpu_kernels.cu.
extern "C" void mirage_s4_busy(void* stream, unsigned microseconds);
extern "C" bool mirage_s4_spin_wait(void* stream, std::uint32_t* word, std::uint32_t value);

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  std::cout << (ok ? "ok   " : "FAIL ") << what << std::endl;
  if (!ok) ++failures;
}
void cu(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    const char* text = nullptr;
    cuGetErrorString(status, &text);
    throw std::runtime_error(std::string(what) + ": " + (text ? text : "?"));
  }
}
void rt(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void init_cuda() {
  rt(cudaSetDevice(0), "cudaSetDevice");
  rt(cudaFree(nullptr), "context");
}

// Runs `body(index)` in `count` forked processes; returns each one's error
// text ("" = passed); a process that hangs past `timeout` is killed.
std::vector<std::string> fork_all(std::uint32_t count, const std::function<void(std::uint32_t)>& body,
                                  std::chrono::seconds timeout = std::chrono::seconds(180)) {
  std::cout.flush();
  std::vector<int> reads(count);
  std::vector<pid_t> pids(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    int fds[2];
    if (::pipe(fds) != 0) throw std::runtime_error("pipe");
    const pid_t pid = ::fork();
    if (pid == 0) {
      ::close(fds[0]);
      std::string error;
      try {
        body(i);
      } catch (const std::exception& caught) {
        error = caught.what();
        if (error.empty()) error = "(empty error)";
      }
      if (!error.empty() && ::write(fds[1], error.data(), error.size()) < 0) error.clear();
      ::close(fds[1]);
      std::cout.flush();
      ::_exit(0);
    }
    ::close(fds[1]);
    reads[i] = fds[0];
    pids[i] = pid;
  }
  std::vector<std::string> errors(count);
  const auto start = std::chrono::steady_clock::now();
  for (std::uint32_t i = 0; i < count; ++i) {
    for (;;) {
      int status = 0;
      const auto got = ::waitpid(pids[i], &status, WNOHANG);
      if (got == pids[i]) {
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
          errors[i] += "(exit status " + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status)) + ") ";
        break;
      }
      if (std::chrono::steady_clock::now() - start > timeout) {
        ::kill(pids[i], SIGKILL);
        ::waitpid(pids[i], &status, 0);
        errors[i] += "(timed out) ";
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  for (std::uint32_t i = 0; i < count; ++i) {
    char buffer[4096];
    for (ssize_t got; (got = ::read(reads[i], buffer, sizeof(buffer))) > 0;) errors[i].append(buffer, static_cast<std::size_t>(got));
    ::close(reads[i]);
  }
  return errors;
}

// A /dev/shm MAP_SHARED mapping (unlinked at once; children inherit it).
void* shared_mapping(std::size_t bytes) {
  const std::string name = "/mirage-s4-gpu-" + std::to_string(::getpid());
  const int fd = ::shm_open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
  if (fd < 0) throw std::runtime_error("shm_open failed");
  static_cast<void>(::shm_unlink(name.c_str()));
  if (::posix_fallocate(fd, 0, static_cast<off_t>(bytes)) != 0) throw std::runtime_error("/dev/shm too small");
  void* base = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  if (base == MAP_FAILED) throw std::runtime_error("mmap failed");
  return base;
}

// ---- Probe ---------------------------------------------------------------------------
void probe() {
  const auto errors = fork_all(1, [](std::uint32_t) {
    init_cuda();
    CUdevice device{};
    cu(cuDeviceGet(&device, 0), "cuDeviceGet");
    char name[256]{};
    cu(cuDeviceGetName(name, sizeof(name), device), "cuDeviceGetName");
    int driver = 0;
    cu(cuDriverGetVersion(&driver), "cuDriverGetVersion");
    std::printf("device: %s, driver %d\n", name, driver);
    const std::pair<CUdevice_attribute, const char*> attributes[] = {
        {CU_DEVICE_ATTRIBUTE_INTEGRATED, "INTEGRATED"},
        {CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, "CAN_MAP_HOST_MEMORY"},
        {CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, "CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM"},
        {CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, "CAN_USE_STREAM_MEM_OPS_V1"},
        {CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, "CAN_USE_64_BIT_STREAM_MEM_OPS"},
        {CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR, "CAN_USE_STREAM_WAIT_VALUE_NOR"},
        {CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, "CAN_FLUSH_REMOTE_WRITES"},
        {CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED, "HOST_NATIVE_ATOMIC_SUPPORTED"},
        {CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, "PAGEABLE_MEMORY_ACCESS"},
        {CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES, "PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES"},
        {CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED, "COMPUTE_PREEMPTION_SUPPORTED"},
        {CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, "HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED"},
        {CU_DEVICE_ATTRIBUTE_MPS_ENABLED, "MPS_ENABLED"},
    };
    for (const auto& [attribute, label] : attributes) {
      int value = -1;
      const auto status = cuDeviceGetAttribute(&value, attribute, device);
      std::printf("  %-46s %d%s\n", label, value, status == CUDA_SUCCESS ? "" : " (query failed)");
    }
    int ipc_events = -1;
    static_cast<void>(cudaDeviceGetAttribute(&ipc_events, cudaDevAttrIpcEventSupport, 0));
    std::printf("  %-46s %d\n", "cudaDevAttrIpcEventSupport", ipc_events);
    void* device_buffer = nullptr;
    rt(cudaMalloc(&device_buffer, 1 << 20), "cudaMalloc");
    cudaIpcMemHandle_t handle{};
    std::printf("  cudaIpcGetMemHandle on cudaMalloc memory: %s (informational: S4 does not use CUDA IPC)\n",
                cudaGetErrorString(cudaIpcGetMemHandle(&handle, device_buffer)));
    static_cast<void>(cudaGetLastError());
    // The stream mode's dependency: a /dev/shm mapping registered for the device.
    constexpr std::size_t bytes = std::size_t{64} << 20;
    auto* base = static_cast<std::uint32_t*>(shared_mapping(bytes));
    const auto registered = cuMemHostRegister(base, bytes, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
    std::printf("  cuMemHostRegister(PORTABLE|DEVICEMAP) of a 64 MiB /dev/shm MAP_SHARED mapping: %d (page size %ld)\n",
                static_cast<int>(registered), ::sysconf(_SC_PAGESIZE));
    if (registered != CUDA_SUCCESS) throw std::runtime_error("the stream mode cannot run: registration refused");
    CUdeviceptr mapped{};
    cu(cuMemHostGetDevicePointer(&mapped, base, 0), "cuMemHostGetDevicePointer");
    std::printf("  device pointer %s the host address\n",
                reinterpret_cast<void*>(mapped) == static_cast<void*>(base) ? "equals" : "differs from");
    CUstream stream{};
    cu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    base[0] = 0;
    base[16] = 0;
    cu(cuStreamWaitValue32(stream, mapped, 1, CU_STREAM_WAIT_VALUE_GEQ), "cuStreamWaitValue32 on the mapping");
    cu(cuStreamWriteValue32(stream, mapped + 64, 7, CU_STREAM_WRITE_VALUE_DEFAULT), "cuStreamWriteValue32");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool held = std::atomic_ref<std::uint32_t>(base[16]).load() == 0 && cuStreamQuery(stream) == CUDA_ERROR_NOT_READY;
    const auto released_at = std::chrono::steady_clock::now();
    std::atomic_ref<std::uint32_t>(base[0]).store(1, std::memory_order_release);
    while (std::atomic_ref<std::uint32_t>(base[16]).load(std::memory_order_acquire) != 7) {
      if (std::chrono::steady_clock::now() - released_at > std::chrono::seconds(5))
        throw std::runtime_error("a host write did not release the stream's wait within 5 s");
    }
    const auto micros = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - released_at).count();
    cu(cuStreamSynchronize(stream), "sync");
    std::printf("  memop wait on the mapping held (%s), released by a host write, its write seen by the host after %.1f us\n",
                held ? "yes" : "NO", micros);
    if (!held) throw std::runtime_error("the stream did not wait");
    // The S4 seam itself (memop variant).
    const auto& seam = tp::cuda_stream_device();
    std::printf("  stream device: %s\n", seam.name);
    cu(cuMemHostUnregister(base), "unregister");
  });
  check(errors[0].empty(), "probe: shm mapping registers for the device and a memory-op wait on it is released by "
                           "a host write " + errors[0]);
}

// ---- Ping-pong across two contexts --------------------------------------------------
void pingpong(std::uint32_t rounds) {
  for (const unsigned busy_us : {0U, 50U}) {
    for (const bool spin : {false, true}) {
      auto* words = static_cast<std::uint32_t*>(shared_mapping(1 << 16));
      auto* result = static_cast<double*>(static_cast<void*>(words + 1024));
      const auto errors = fork_all(2, [&](std::uint32_t side) {
        init_cuda();
        CUdeviceptr mapped{};
        cu(cuMemHostRegister(words, 1 << 16, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP), "register");
        cu(cuMemHostGetDevicePointer(&mapped, words, 0), "device pointer");
        auto* ping = reinterpret_cast<std::uint32_t*>(mapped);
        auto* pong = ping + 16;
        auto* ready = words + 32;
        CUstream stream{};
        cu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "stream");
        const auto wait = [&](std::uint32_t* word, std::uint32_t value) {
          if (spin) {
            if (!mirage_s4_spin_wait(stream, word, value)) throw std::runtime_error("spin wait launch");
          } else {
            cu(cuStreamWaitValue32(stream, reinterpret_cast<CUdeviceptr>(word), value, CU_STREAM_WAIT_VALUE_GEQ), "wait");
          }
        };
        // Load both kernels before anything waits: under lazy module loading
        // (the CUDA 13 default) a kernel's first launch synchronizes the
        // context, and behind the closed gate below that never returns
        // (window 8: every kernel arm hung until the 180 s timeout; with
        // CUDA_MODULE_LOADING=EAGER they completed).
        mirage_s4_busy(stream, 0);
        if (!mirage_s4_spin_wait(stream, ping + 40, 0)) throw std::runtime_error("spin wait warm-up");
        cu(cuStreamSynchronize(stream), "warm-up");
        // Batches of at most 250 rounds, each enqueued by both sides behind a
        // gate word (a bounded queue never fills before the gate opens), then
        // started together; only the gate-to-sync time is counted.
        auto* gate = ping + 48;
        double micros = 0;
        for (std::uint32_t first = 1, batch = 1; first <= rounds; first += 250, ++batch) {
          const auto last = std::min(rounds, first + 249);
          cu(cuStreamWaitValue32(stream, reinterpret_cast<CUdeviceptr>(gate), batch, CU_STREAM_WAIT_VALUE_GEQ), "gate");
          for (std::uint32_t k = first; k <= last; ++k) {
            if (side == 0) {
              if (busy_us) mirage_s4_busy(stream, busy_us);
              cu(cuStreamWriteValue32(stream, reinterpret_cast<CUdeviceptr>(ping), k, 0), "ping");
              wait(pong, k);
            } else {
              wait(ping, k);
              if (busy_us) mirage_s4_busy(stream, busy_us);
              cu(cuStreamWriteValue32(stream, reinterpret_cast<CUdeviceptr>(pong), k, 0), "pong");
            }
          }
          std::atomic_ref<std::uint32_t>(ready[side]).store(batch, std::memory_order_release);
          while (std::atomic_ref<std::uint32_t>(ready[1 - side]).load(std::memory_order_acquire) < batch)
            std::this_thread::yield();
          const auto start = std::chrono::steady_clock::now();
          if (side == 0) std::atomic_ref<std::uint32_t>(words[48]).store(batch, std::memory_order_release);
          cu(cuStreamSynchronize(stream), "sync");
          micros += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        }
        if (side == 0) *result = micros;
        cu(cuMemHostUnregister(words), "unregister");
      });
      const double per = *result / rounds;
      std::printf("pingpong %-6s busy=%3u us: %8.1f us per round trip (serial ideal 2 x busy = %u us; overhead %.1f us)\n",
                  spin ? "kernel" : "memop", busy_us, per, 2 * busy_us, per - 2.0 * busy_us);
      check(errors[0].empty() && errors[1].empty(),
            std::string("pingpong ") + (spin ? "spin-kernel" : "memop") + " busy=" + std::to_string(busy_us) +
                " completes across two contexts " + errors[0] + errors[1]);
      ::munmap(words, 1 << 16);
    }
  }
}

// ---- The collective on the GPU ---------------------------------------------------------
constexpr std::uint32_t world = 4;
std::uint16_t next_port() {
  static std::uint16_t port = static_cast<std::uint16_t>(32000 + (::getpid() % 1000) * 16);
  return port += 16;
}
tp::EndpointConfig endpoint(const std::string& local, const std::string& peer, std::uint16_t port) {
  tp::EndpointConfig result{{local, peer, port}};
  result.key.fill(std::byte{0x61});
  result.deployment.fill(std::byte{0x62});
  result.connection.fill(std::byte{0x63});
  return result;
}
std::vector<tp::EndpointConfig> links_of(std::uint32_t rank, std::uint16_t base) {
  std::vector<tp::EndpointConfig> endpoints;
  if (rank == 0) {
    for (std::uint32_t f = 1; f < world; ++f)
      endpoints.push_back(endpoint("127.0.0.1", "127.0.0." + std::to_string(f + 1), static_cast<std::uint16_t>(base + 4 * (f - 1))));
  } else {
    endpoints.push_back(endpoint("127.0.0." + std::to_string(rank + 1), "127.0.0.1", static_cast<std::uint16_t>(base + 4 * (rank - 1))));
  }
  return tp::star_links(std::move(endpoints), world, rank);
}
using Collective = tp::SocketCollective<wire::PeerConnection>;
enum class Mode { socket, shm, stream };
const char* mode_name(Mode mode) { return mode == Mode::socket ? "socket" : mode == Mode::shm ? "shm" : "stream"; }

// One group of four forked rank processes.
std::vector<std::string> run_group(Mode mode, bool m2, const std::function<void(std::uint32_t, Collective&, CUstream)>& body,
                                   bool finish = true) {
  const auto base = next_port();
  static std::uint32_t serial = 0;
  wire::Digest group{};
  group[0] = static_cast<std::byte>(++serial);
  group[1] = static_cast<std::byte>(::getpid() & 0xff);
  group[2] = static_cast<std::byte>((::getpid() >> 8) & 0xff);
  return fork_all(world, [&](std::uint32_t rank) {
    init_cuda();
    std::optional<tp::ShmCollectiveOptions> options;
    if (mode != Mode::socket) {
      options = tp::ShmCollectiveOptions{group, std::nullopt, false};
      if (mode == Mode::stream) options->stream = &tp::cuda_stream_device();
      if (rank == 0) options->plan = tp::shm_plan_from_hosts(m2 ? std::array<std::uint32_t, world>{0, 0, 1, 1}
                                                               : std::array<std::uint32_t, world>{0, 0, 0, 0});
    }
    CUstream stream{};
    cu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "stream");
    Collective collective(links_of(rank, base), rank, world, &tp::cuda_reduction_device(), tp::ConnectRetry::until_deadline,
                          std::move(options));
    collective.connect();
    body(rank, collective, stream);
    if (finish) collective.finish(0);
  });
}

std::vector<float> fp32_partial(std::size_t count, std::uint32_t rank, std::uint32_t seed) {
  std::mt19937 random(seed * 131 + rank);
  std::normal_distribution<float> normal(0.0F, 3.0F);
  std::uniform_int_distribution<int> pick(0, 63);
  const float specials[] = {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -0.0F, 0.0F,
                            std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min(),
                            -std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::max(), 1.0e-38F, 65504.0F};
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    const int choice = pick(random);
    values[i] = choice < 10 ? specials[choice] : normal(random) * std::ldexp(1.0F, pick(random) % 40 - 20);
  }
  return values;
}
template <class T>
T* device_copy(const std::vector<T>& host) {
  void* device = nullptr;
  rt(cudaMalloc(&device, host.size() * sizeof(T) + 16), "cudaMalloc");
  rt(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  // A pageable cudaMemcpy may return before its DMA lands, and the collective's
  // copies run on a non-blocking stream that does not order behind it.
  rt(cudaDeviceSynchronize(), "upload sync");
  return static_cast<T*>(device);
}
template <class T>
std::vector<T> host_copy(const T* device, std::size_t count) {
  std::vector<T> host(count);
  rt(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
  return host;
}
void expect(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

void correctness(Mode mode, bool m2) {
  const auto errors = run_group(mode, m2, [](std::uint32_t rank, Collective& c, CUstream stream) {
    for (const std::size_t count : {std::size_t{1}, std::size_t{4096}, std::size_t{20480}, (std::size_t{1} << 19) + 333}) {
      const auto seed = static_cast<std::uint32_t>(count);
      std::vector<float> staging(world * count), want(count);
      for (std::uint32_t r = 0; r < world; ++r) {
        const auto part = fp32_partial(count, r, seed);
        std::copy(part.begin(), part.end(), staging.begin() + r * count);
      }
      tp::r4_fold_fp32(staging.data(), want.data(), count, world);
      std::vector<std::uint16_t> staging16(world * count), want16(count);
      for (std::size_t i = 0; i < staging.size(); ++i) staging16[i] = tp::float_to_bf16_rn(staging[i]);
      tp::r4_fold_bf16(staging16.data(), want16.data(), count, world);
      auto* in = device_copy(fp32_partial(count, rank, seed));
      auto* out = device_copy(std::vector<float>(count, 3.0F));
      auto* in16 = device_copy(std::vector<std::uint16_t>(staging16.begin() + rank * count, staging16.begin() + (rank + 1) * count));
      auto* gathered = device_copy(std::vector<float>(world * count, 0.0F));
      expect(c.all_reduce_fp32(in, out, count, stream), "fp32 reduce");
      expect(c.all_reduce_bf16(in16, in16, count, stream), "bf16 reduce");
      expect(c.all_gather_fp32(in, gathered, count, stream), "gather");
      cu(cuStreamSynchronize(stream), "sync");
      const auto got = host_copy(out, count);
      for (std::size_t i = 0; i < count; ++i)
        expect(std::isnan(want[i]) ? std::isnan(got[i]) : std::bit_cast<std::uint32_t>(want[i]) == std::bit_cast<std::uint32_t>(got[i]),
               "FP32 R4 differs at " + std::to_string(i) + " of " + std::to_string(count));
      const auto got16 = host_copy(in16, count);
      for (std::size_t i = 0; i < count; ++i)
        expect(got16[i] == want16[i] || ((got16[i] & 0x7fff) > 0x7f80 && (want16[i] & 0x7fff) > 0x7f80),
               "BF16 R4 differs at " + std::to_string(i));
      const auto all = host_copy(gathered, world * count);
      expect(std::memcmp(all.data(), staging.data(), staging.size() * 4) == 0, "gather bytes differ");
      for (void* p : {static_cast<void*>(in), static_cast<void*>(out), static_cast<void*>(in16), static_cast<void*>(gathered)})
        rt(cudaFree(p), "free");
    }
    std::vector<std::byte> bytes(12345);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::byte>(i * 7 + 1);
    for (std::uint32_t root = 0; root < world; ++root) {
      auto* buffer = device_copy(rank == root ? bytes : std::vector<std::byte>(bytes.size()));
      expect(c.broadcast_bytes(buffer, buffer, bytes.size(), root, stream), "broadcast");
      cu(cuStreamSynchronize(stream), "sync");
      const auto got = host_copy(buffer, bytes.size());
      std::size_t first = 0, differing = 0;
      for (std::size_t i = bytes.size(); i-- > 0;)
        if (got[i] != bytes[i]) first = i, ++differing;
      expect(differing == 0, "broadcast from root " + std::to_string(root) + " differs on rank " + std::to_string(rank) +
                                 ": " + std::to_string(differing) + " bytes, first at " + std::to_string(first) + "; ");
      rt(cudaFree(buffer), "free");
    }
  });
  bool ok = true;
  for (const auto& error : errors) ok = ok && error.empty();
  check(ok, std::string("collective ") + mode_name(mode) + (m2 ? " 0,1|2,3" : " 0,1,2,3") +
                ": R4 FP32/BF16, gathers, broadcasts equal to the host reference " + errors[0] + errors[1] + errors[2] + errors[3]);
}

void bench(Mode mode, bool m2) {
  auto* results = static_cast<double*>(shared_mapping(4096));
  const auto errors = run_group(mode, m2, [results](std::uint32_t rank, Collective& c, CUstream stream) {
    constexpr std::size_t count = 4096;  // 16 KB FP32 per rank (decode size)
    auto* in = device_copy(std::vector<float>(count, 1.0F));
    auto* out = device_copy(std::vector<float>(count, 0.0F));
    const auto measure = [&](unsigned busy_us, int calls, bool sync_each) {
      for (int i = 0; i < 50; ++i) expect(c.all_reduce_fp32(in, out, count, stream), "warm-up");
      cu(cuStreamSynchronize(stream), "sync");
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < calls; ++i) {
        if (busy_us) mirage_s4_busy(stream, busy_us);
        expect(c.all_reduce_fp32(in, out, count, stream), "bench call");
        if (sync_each) cu(cuStreamSynchronize(stream), "sync");
      }
      cu(cuStreamSynchronize(stream), "sync");
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / calls;
    };
    const double latency = measure(0, 2000, true);
    const double loop0 = measure(0, 1400, false);
    const double loop100 = measure(100, 1400, false);
    if (rank == 0) {
      results[0] = latency;
      results[1] = loop0;
      results[2] = loop100;
    }
  });
  std::printf("bench %-6s %-8s: per-call latency (sync each) %8.1f us; decode-like loop: busy 0 us %8.1f us/call "
              "(%6.2f ms per 140), busy 100 us %8.1f us/call (%6.2f ms per 140; GPU floor 4 x 100 us = 400 us)\n",
              mode_name(mode), m2 ? "0,1|2,3" : "0,1,2,3", results[0], results[1], results[1] * 0.14, results[2],
              results[2] * 0.14);
  bool ok = true;
  for (const auto& error : errors) ok = ok && error.empty();
  check(ok, std::string("bench ") + mode_name(mode) + " " + errors[0] + errors[1]);
  ::munmap(results, 4096);
}

void kill_test() {
  const auto errors = run_group(Mode::stream, false, [](std::uint32_t rank, Collective& c, CUstream stream) {
    constexpr std::size_t count = 1024;
    auto* in = device_copy(std::vector<float>(count, 1.0F));
    void* host_out = nullptr;
    cu(cuMemHostAlloc(&host_out, count * 4, CU_MEMHOSTALLOC_DEVICEMAP), "host output");
    CUdeviceptr out{};
    cu(cuMemHostGetDevicePointer(&out, host_out, 0), "output pointer");
    for (int i = 0; i < 20; ++i) expect(c.all_reduce_fp32(in, in, count, stream), "good rounds");
    cu(cuStreamSynchronize(stream), "sync");
    if (rank == 3) {
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      ::_exit(3);
    }
    auto* sentinel = static_cast<float*>(host_out);
    std::fill(sentinel, sentinel + count, -7.0F);
    const auto start = std::chrono::steady_clock::now();
    const bool enqueued = c.all_reduce_fp32(in, reinterpret_cast<float*>(out), count, stream);
    const auto synced = cuStreamSynchronize(stream);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    expect(!enqueued || synced != CUDA_SUCCESS, "a call succeeded although rank 3 died");
    for (std::size_t i = 0; i < count; ++i) expect(sentinel[i] == -7.0F, "a failed round wrote output");
    expect(seconds < 10, "the failure took " + std::to_string(seconds) + " s");
    std::printf("kill: rank %u failed after %.2f s (%s) %s\n", rank, seconds,
                enqueued ? "stream error" : "call refused", c.stream_failure().c_str());
    c.abort();
  }, false);
  bool ok = errors[3].find("exit status 3") != std::string::npos;
  for (std::uint32_t r = 0; r < 3; ++r) ok = ok && errors[r].empty();
  check(ok, "kill: rank 3's death fails ranks 0..2 within seconds, no output written " + errors[0] + errors[1] + errors[2]);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string what = argc >= 2 ? argv[1] : "";
  try {
    if (what.empty() || what == "--probe") probe();
    if (what.empty() || what == "--pingpong") pingpong(argc >= 3 && !what.empty() ? static_cast<std::uint32_t>(std::atoi(argv[2])) : 2000);
    if (what.empty() || what == "--collective") {
      const std::string plan = argc >= 3 && !what.empty() ? argv[2] : "";
      for (const bool m2 : {false, true}) {
        if ((plan == "m1" && m2) || (plan == "m2" && !m2)) continue;
        for (const auto mode : {Mode::socket, Mode::shm, Mode::stream}) correctness(mode, m2);
        for (const auto mode : {Mode::socket, Mode::shm, Mode::stream}) bench(mode, m2);
      }
    }
    if (what.empty() || what == "--kill") kill_test();
  } catch (const std::exception& error) {
    check(false, error.what());
  }
  std::cout << (failures == 0 ? "stream collective GPU test: passed" : "stream collective GPU test: FAILED") << std::endl;
  return failures == 0 ? 0 : 1;
}
