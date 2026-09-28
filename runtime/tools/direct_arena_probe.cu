#include "mirage/arena.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

struct DevicePageEntry {
  std::uintptr_t address;
  std::uint64_t generation;
  std::uint32_t ready;
};

__global__ void checksum_page(const DevicePageEntry* pages,
                              const std::size_t length,
                              const std::uint64_t expected_generation,
                              unsigned long long* result) {
  if (pages[0].ready == 0 || pages[0].generation != expected_generation) {
    return;
  }
  const auto* data = reinterpret_cast<const unsigned char*>(pages[0].address);
  unsigned long long local = 0;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < length; index += blockDim.x * gridDim.x) {
    local += data[index];
  }
  atomicAdd(result, local);
}

void cuda_check(const cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

std::uint64_t parse_unsigned(const char* raw, const char* name) {
  char* end = nullptr;
  errno = 0;
  const auto value = std::strtoull(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0') {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return value;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const auto middle = values.size() / 2;
  if (values.size() % 2 == 0) {
    return (values[middle - 1] + values[middle]) / 2.0;
  }
  return values[middle];
}

ssize_t direct_read(const int fd, void* destination, const std::size_t length,
                    const off_t offset) {
  while (true) {
    const auto result = ::pread(fd, destination, length, offset);
    if (result < 0 && errno == EINTR) {
      continue;
    }
    return result;
  }
}

std::uint64_t current_rss_bytes() {
  const auto fd = ::open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    throw std::runtime_error("cannot open /proc/self/statm");
  }
  char buffer[128]{};
  const auto length = ::read(fd, buffer, sizeof(buffer) - 1);
  ::close(fd);
  if (length <= 0) {
    throw std::runtime_error("cannot read /proc/self/statm");
  }
  unsigned long total_pages = 0;
  unsigned long resident_pages = 0;
  if (std::sscanf(buffer, "%lu %lu", &total_pages, &resident_pages) != 2) {
    throw std::runtime_error("cannot parse /proc/self/statm");
  }
  static_cast<void>(total_pages);
  return static_cast<std::uint64_t>(resident_pages) *
         static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr
        << "usage: mirage_direct_arena_probe FILE OFFSET BLOCK_BYTES BLOCKS "
           "ITERATIONS\n";
    return EXIT_FAILURE;
  }

  int fd = -1;
  void* arena = nullptr;
  bool registered = false;
  DevicePageEntry* page_table = nullptr;
  unsigned long long* device_sum = nullptr;
  try {
    const std::string path = argv[1];
    const auto offset = parse_unsigned(argv[2], "offset");
    const auto bytes = parse_unsigned(argv[3], "bytes");
    const auto block_count = parse_unsigned(argv[4], "blocks");
    const auto iterations = parse_unsigned(argv[5], "iterations");
    constexpr std::size_t alignment = 4096;
    if (bytes == 0 || block_count == 0 || iterations == 0 ||
        offset % alignment != 0 ||
        bytes % alignment != 0) {
      throw std::invalid_argument(
          "offset and bytes must be positive 4 KiB-aligned values");
    }

    fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
      throw std::runtime_error("O_DIRECT open failed: " +
                               std::string(std::strerror(errno)));
    }
    struct stat status {};
    if (::fstat(fd, &status) != 0 ||
        offset + bytes * block_count >
            static_cast<std::uint64_t>(status.st_size)) {
      throw std::runtime_error("requested block is outside the file");
    }
    if (::posix_memalign(&arena, alignment, bytes) != 0) {
      throw std::runtime_error("posix_memalign failed");
    }

    cuda_check(cudaSetDevice(0), "cudaSetDevice");
    cuda_check(cudaFree(nullptr), "CUDA context initialization");
    cudaDeviceProp device_properties{};
    cuda_check(cudaGetDeviceProperties(&device_properties, 0),
               "cudaGetDeviceProperties");
    cuda_check(cudaHostRegister(arena, bytes, cudaHostRegisterMapped),
               "cudaHostRegister");
    registered = true;
    void* device_arena = nullptr;
    cuda_check(cudaHostGetDevicePointer(&device_arena, arena, 0),
               "cudaHostGetDevicePointer");
    cuda_check(cudaMallocManaged(&page_table, sizeof(DevicePageEntry)),
               "cudaMallocManaged Page Table");
    cuda_check(cudaMallocManaged(&device_sum, sizeof(unsigned long long)),
               "cudaMallocManaged checksum");

    mirage::ExpertArena metadata(iterations, 1, bytes);
    std::vector<double> read_ms(iterations, 0.0);
    std::vector<double> kernel_ms(iterations, 0.0);
    unsigned long long expected_sum = 0;
    std::memset(arena, 0, bytes);
    *device_sum = 0;
    page_table[0] = DevicePageEntry{
        reinterpret_cast<std::uintptr_t>(device_arena), 0, 1};
    checksum_page<<<256, 256>>>(page_table, bytes, 0, device_sum);
    cuda_check(cudaGetLastError(), "checksum prewarm launch");
    cuda_check(cudaDeviceSynchronize(), "checksum prewarm synchronize");
    page_table[0].ready = 0;
    const auto rss_start = current_rss_bytes();
    auto rss_after_1000 = rss_start;
    auto rss_after_5000 = rss_start;

    for (std::uint64_t iteration = 0; iteration < iterations; ++iteration) {
      const auto fault = metadata.begin_fault(iteration, true).value();
      const auto read_offset = offset + (iteration % block_count) * bytes;
      const auto read_start = std::chrono::steady_clock::now();
      const auto returned = direct_read(fd, arena, bytes, read_offset);
      const auto read_stop = std::chrono::steady_clock::now();
      if (returned != static_cast<ssize_t>(bytes)) {
        throw std::runtime_error("O_DIRECT returned a short Expert Block");
      }
      read_ms[iteration] =
          std::chrono::duration<double, std::milli>(read_stop - read_start)
              .count();

      expected_sum = 0;
      const auto* host_bytes = static_cast<const unsigned char*>(arena);
      for (std::size_t index = 0; index < bytes; ++index) {
        expected_sum += host_bytes[index];
      }
      *device_sum = 0;
      page_table[0] = DevicePageEntry{
          reinterpret_cast<std::uintptr_t>(device_arena), fault.generation, 1};
      metadata.publish_ready(fault);

      const auto kernel_start = std::chrono::steady_clock::now();
      checksum_page<<<256, 256>>>(page_table, bytes, fault.generation,
                                  device_sum);
      cuda_check(cudaGetLastError(), "checksum_page launch");
      cuda_check(cudaDeviceSynchronize(), "checksum_page synchronize");
      const auto kernel_stop = std::chrono::steady_clock::now();
      kernel_ms[iteration] =
          std::chrono::duration<double, std::milli>(kernel_stop - kernel_start)
              .count();
      if (*device_sum != expected_sum) {
        throw std::runtime_error("GPU checksum differs from direct-read bytes");
      }

      const auto lease = metadata.acquire_ready(iteration);
      metadata.release(lease);
      if (iteration + 1 < iterations) {
        const auto state = metadata.snapshot();
        if (state.ready != 1 || state.pinned != 0 || state.slots != 1) {
          throw std::runtime_error("Arena invariant failed during probe");
        }
      }
      if (iteration + 1 == 1'000) {
        rss_after_1000 = current_rss_bytes();
      }
      if (iteration + 1 == 5'000) {
        rss_after_5000 = current_rss_bytes();
      }
    }

    const auto state = metadata.snapshot();
    const auto rss_end = current_rss_bytes();
    struct rusage usage {};
    if (::getrusage(RUSAGE_SELF, &usage) != 0) {
      throw std::runtime_error("getrusage failed");
    }
    std::cout << "{\n"
              << "  \"schema_version\": 1,\n"
              << "  \"path\": \"" << path << "\",\n"
              << "  \"offset\": " << offset << ",\n"
              << "  \"bytes\": " << bytes << ",\n"
              << "  \"blocks\": " << block_count << ",\n"
              << "  \"iterations\": " << iterations << ",\n"
              << "  \"cuda_device\": \"" << device_properties.name << "\",\n"
              << "  \"compute_capability\": \""
              << device_properties.major << '.' << device_properties.minor
              << "\",\n"
              << "  \"allocation\": \"posix_memalign+cudaHostRegisterMapped\",\n"
              << "  \"arena_address_alignment\": "
              << reinterpret_cast<std::uintptr_t>(arena) % alignment << ",\n"
              << "  \"copy_h2d_calls\": 0,\n"
              << "  \"page_table_ready\": " << state.ready << ",\n"
              << "  \"arena_bytes\": " << bytes << ",\n"
              << "  \"faults\": " << state.faults << ",\n"
              << "  \"evictions\": " << state.evictions << ",\n"
              << "  \"rss_runtime_start_bytes\": " << rss_start << ",\n"
              << "  \"rss_runtime_end_bytes\": " << rss_end << ",\n"
              << "  \"rss_after_1000_bytes\": " << rss_after_1000 << ",\n"
              << "  \"rss_after_5000_bytes\": " << rss_after_5000 << ",\n"
              << "  \"rss_post_warmup_delta_bytes\": "
              << static_cast<std::int64_t>(rss_end) -
                     static_cast<std::int64_t>(rss_after_1000)
              << ",\n"
              << "  \"rss_runtime_delta_bytes\": "
              << static_cast<std::int64_t>(rss_end) -
                     static_cast<std::int64_t>(rss_start)
              << ",\n"
              << "  \"max_rss_bytes\": "
              << static_cast<std::uint64_t>(usage.ru_maxrss) * 1024 << ",\n"
              << "  \"read_ms_median\": " << median(read_ms) << ",\n"
              << "  \"read_ms_min\": "
              << *std::min_element(read_ms.begin(), read_ms.end()) << ",\n"
              << "  \"read_ms_max\": "
              << *std::max_element(read_ms.begin(), read_ms.end()) << ",\n"
              << "  \"gpu_checksum_ms_median\": " << median(kernel_ms) << ",\n"
              << "  \"checksum\": " << expected_sum << "\n"
              << "}\n";

    cuda_check(cudaFree(device_sum), "cudaFree checksum");
    device_sum = nullptr;
    cuda_check(cudaFree(page_table), "cudaFree Page Table");
    page_table = nullptr;
    cuda_check(cudaHostUnregister(arena), "cudaHostUnregister");
    registered = false;
    std::free(arena);
    arena = nullptr;
    ::close(fd);
    fd = -1;
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_direct_arena_probe: " << error.what() << '\n';
    if (device_sum != nullptr) {
      cudaFree(device_sum);
    }
    if (page_table != nullptr) {
      cudaFree(page_table);
    }
    if (registered) {
      cudaHostUnregister(arena);
    }
    std::free(arena);
    if (fd >= 0) {
      ::close(fd);
    }
    return EXIT_FAILURE;
  }
}
