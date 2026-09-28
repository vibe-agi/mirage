#include <cuda_runtime.h>

#include <linux/io_uring.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

namespace {

constexpr std::size_t alignment = 4096;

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

std::string json_escape(const std::string& input) {
  std::string output;
  output.reserve(input.size());
  for (const char value : input) {
    switch (value) {
      case '\\':
        output += "\\\\";
        break;
      case '"':
        output += "\\\"";
        break;
      case '\n':
        output += "\\n";
        break;
      case '\r':
        output += "\\r";
        break;
      case '\t':
        output += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(value) < 0x20) {
          output += "?";
        } else {
          output += value;
        }
    }
  }
  return output;
}

class RawRing {
 public:
  explicit RawRing(const unsigned entries) {
    std::memset(&parameters_, 0, sizeof(parameters_));
    descriptor_ = static_cast<int>(
        ::syscall(__NR_io_uring_setup, entries, &parameters_));
    if (descriptor_ < 0) {
      throw std::runtime_error("io_uring_setup: " +
                               std::string(std::strerror(errno)));
    }

    submission_bytes_ = parameters_.sq_off.array +
                        parameters_.sq_entries * sizeof(std::uint32_t);
    completion_bytes_ = parameters_.cq_off.cqes +
                        parameters_.cq_entries * sizeof(io_uring_cqe);
    if ((parameters_.features & IORING_FEAT_SINGLE_MMAP) != 0U) {
      const auto bytes = std::max(submission_bytes_, completion_bytes_);
      submission_ring_ = map_ring(bytes, IORING_OFF_SQ_RING);
      completion_ring_ = submission_ring_;
      submission_bytes_ = bytes;
      completion_bytes_ = bytes;
      shared_ring_mapping_ = true;
    } else {
      submission_ring_ = map_ring(submission_bytes_, IORING_OFF_SQ_RING);
      completion_ring_ = map_ring(completion_bytes_, IORING_OFF_CQ_RING);
    }
    sqes_bytes_ = parameters_.sq_entries * sizeof(io_uring_sqe);
    sqes_ = static_cast<io_uring_sqe*>(
        map_ring(sqes_bytes_, IORING_OFF_SQES));

    submission_mask_ = pointer<std::uint32_t>(submission_ring_,
                                              parameters_.sq_off.ring_mask);
    submission_tail_ = pointer<std::uint32_t>(submission_ring_,
                                              parameters_.sq_off.tail);
    submission_array_ = pointer<std::uint32_t>(submission_ring_,
                                               parameters_.sq_off.array);
    completion_mask_ = pointer<std::uint32_t>(completion_ring_,
                                              parameters_.cq_off.ring_mask);
    completion_head_ = pointer<std::uint32_t>(completion_ring_,
                                              parameters_.cq_off.head);
    completion_tail_ = pointer<std::uint32_t>(completion_ring_,
                                              parameters_.cq_off.tail);
    completions_ = pointer<io_uring_cqe>(completion_ring_,
                                        parameters_.cq_off.cqes);
  }

  ~RawRing() {
    if (sqes_ != MAP_FAILED && sqes_ != nullptr) {
      ::munmap(sqes_, sqes_bytes_);
    }
    if (completion_ring_ != MAP_FAILED && completion_ring_ != nullptr &&
        !shared_ring_mapping_) {
      ::munmap(completion_ring_, completion_bytes_);
    }
    if (submission_ring_ != MAP_FAILED && submission_ring_ != nullptr) {
      ::munmap(submission_ring_, submission_bytes_);
    }
    if (descriptor_ >= 0) {
      ::close(descriptor_);
    }
  }

  RawRing(const RawRing&) = delete;
  RawRing& operator=(const RawRing&) = delete;

  void register_file(const int descriptor) const {
    const int files[] = {descriptor};
    register_resource(IORING_REGISTER_FILES, files, 1,
                      "IORING_REGISTER_FILES");
  }

  void register_buffer(void* address, const std::size_t bytes) const {
    const iovec buffer{address, bytes};
    register_resource(IORING_REGISTER_BUFFERS, &buffer, 1,
                      "IORING_REGISTER_BUFFERS");
  }

  std::int32_t read_fixed(void* address, const std::uint32_t bytes,
                          const std::uint64_t offset) {
    const auto tail = *submission_tail_;
    const auto sqe_index = tail & *submission_mask_;
    auto& sqe = sqes_[sqe_index];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = IORING_OP_READ_FIXED;
    sqe.flags = IOSQE_FIXED_FILE;
    sqe.fd = 0;
    sqe.off = offset;
    sqe.addr = reinterpret_cast<std::uint64_t>(address);
    sqe.len = bytes;
    sqe.buf_index = 0;
    sqe.user_data = 0x4d4952414745ULL;
    submission_array_[sqe_index] = sqe_index;
    __atomic_store_n(submission_tail_, tail + 1, __ATOMIC_RELEASE);

    const auto entered = ::syscall(__NR_io_uring_enter, descriptor_, 1, 1,
                                   IORING_ENTER_GETEVENTS, nullptr, 0);
    if (entered < 0) {
      throw std::runtime_error("io_uring_enter: " +
                               std::string(std::strerror(errno)));
    }
    const auto completion_tail =
        __atomic_load_n(completion_tail_, __ATOMIC_ACQUIRE);
    const auto completion_head = *completion_head_;
    if (completion_head == completion_tail) {
      throw std::runtime_error("io_uring returned no completion");
    }
    const auto& completion = completions_[completion_head & *completion_mask_];
    if (completion.user_data != 0x4d4952414745ULL) {
      throw std::runtime_error("io_uring completion identity mismatch");
    }
    const auto result = completion.res;
    __atomic_store_n(completion_head_, completion_head + 1, __ATOMIC_RELEASE);
    return result;
  }

  [[nodiscard]] std::uint32_t features() const noexcept {
    return parameters_.features;
  }

  [[nodiscard]] std::uint32_t submission_entries() const noexcept {
    return parameters_.sq_entries;
  }

  [[nodiscard]] std::uint32_t completion_entries() const noexcept {
    return parameters_.cq_entries;
  }

 private:
  template <typename T>
  static T* pointer(void* base, const std::uint32_t offset) {
    return reinterpret_cast<T*>(static_cast<std::byte*>(base) + offset);
  }

  void* map_ring(const std::size_t bytes, const std::uint64_t offset) const {
    auto* mapping = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_POPULATE, descriptor_, offset);
    if (mapping == MAP_FAILED) {
      throw std::runtime_error("io_uring mmap: " +
                               std::string(std::strerror(errno)));
    }
    return mapping;
  }

  void register_resource(const unsigned operation, const void* value,
                         const unsigned count, const char* name) const {
    if (::syscall(__NR_io_uring_register, descriptor_, operation, value,
                  count) < 0) {
      throw std::runtime_error(std::string(name) + ": " +
                               std::string(std::strerror(errno)));
    }
  }

  int descriptor_{-1};
  io_uring_params parameters_{};
  void* submission_ring_{MAP_FAILED};
  void* completion_ring_{MAP_FAILED};
  io_uring_sqe* sqes_{reinterpret_cast<io_uring_sqe*>(MAP_FAILED)};
  std::size_t submission_bytes_{0};
  std::size_t completion_bytes_{0};
  std::size_t sqes_bytes_{0};
  bool shared_ring_mapping_{false};
  std::uint32_t* submission_mask_{nullptr};
  std::uint32_t* submission_tail_{nullptr};
  std::uint32_t* submission_array_{nullptr};
  std::uint32_t* completion_mask_{nullptr};
  std::uint32_t* completion_head_{nullptr};
  std::uint32_t* completion_tail_{nullptr};
  io_uring_cqe* completions_{nullptr};
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: mirage_io_uring_capability_probe "
                 "PACK OFFSET BYTES\n";
    return EXIT_FAILURE;
  }

  int package_descriptor = -1;
  void* arena = nullptr;
  bool cuda_registered = false;
  try {
    const std::string path = argv[1];
    const auto offset = parse_unsigned(argv[2], "offset");
    const auto bytes = parse_unsigned(argv[3], "bytes");
    if (offset % alignment != 0 || bytes == 0 || bytes % alignment != 0 ||
        bytes > UINT32_MAX) {
      throw std::invalid_argument(
          "offset/bytes must be positive, 4 KiB aligned, and fit uint32");
    }

    package_descriptor =
        ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (package_descriptor < 0) {
      throw std::runtime_error("O_DIRECT open: " +
                               std::string(std::strerror(errno)));
    }
    struct stat status {};
    if (::fstat(package_descriptor, &status) != 0 ||
        offset + bytes > static_cast<std::uint64_t>(status.st_size)) {
      throw std::runtime_error("requested range is outside the package");
    }
    if (::posix_memalign(&arena, alignment, bytes) != 0) {
      throw std::runtime_error("posix_memalign failed");
    }

    cuda_check(cudaSetDevice(0), "cudaSetDevice");
    cuda_check(cudaFree(nullptr), "CUDA context initialization");
    cuda_check(cudaHostRegister(arena, bytes, cudaHostRegisterMapped),
               "cudaHostRegister Arena");
    cuda_registered = true;
    void* device_arena = nullptr;
    cuda_check(cudaHostGetDevicePointer(&device_arena, arena, 0),
               "cudaHostGetDevicePointer Arena");

    RawRing ring(8);
    ring.register_file(package_descriptor);
    ring.register_buffer(arena, bytes);
    const auto returned =
        ring.read_fixed(arena, static_cast<std::uint32_t>(bytes), offset);
    if (returned != static_cast<std::int32_t>(bytes)) {
      throw std::runtime_error("READ_FIXED returned " +
                               std::to_string(returned));
    }

    std::cout << "{\n"
              << "  \"schema_version\": 1,\n"
              << "  \"io_uring_setup\": true,\n"
              << "  \"fixed_files\": true,\n"
              << "  \"fixed_buffers\": true,\n"
              << "  \"read_fixed\": true,\n"
              << "  \"direct_io\": true,\n"
              << "  \"cuda_host_registered\": true,\n"
              << "  \"cuda_device_pointer\": true,\n"
              << "  \"features\": " << ring.features() << ",\n"
              << "  \"submission_entries\": "
              << ring.submission_entries() << ",\n"
              << "  \"completion_entries\": "
              << ring.completion_entries() << ",\n"
              << "  \"bytes\": " << bytes << ",\n"
              << "  \"returned_bytes\": " << returned << "\n"
              << "}\n";

    cuda_check(cudaHostUnregister(arena), "cudaHostUnregister Arena");
    cuda_registered = false;
    std::free(arena);
    arena = nullptr;
    ::close(package_descriptor);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "{\"schema_version\":1,\"success\":false,\"error\":\""
              << json_escape(error.what()) << "\"}\n";
    if (cuda_registered) {
      cudaHostUnregister(arena);
    }
    std::free(arena);
    if (package_descriptor >= 0) {
      ::close(package_descriptor);
    }
    return EXIT_FAILURE;
  }
}
