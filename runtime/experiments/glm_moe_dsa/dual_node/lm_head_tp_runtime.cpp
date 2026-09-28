#include "lm_head_tp_runtime.hpp"

#include "mirage/backends/glm_moe_dsa_resident/lm_head_plugin.hpp"
#include "peer_connection.hpp"
#include "rdma_peer.hpp"
#include "sha256.hpp"

#include <cublas_v2.h>
#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// The LM-head unit fake intentionally declares only the API used by the base
// Plugin. These compatible declarations keep this private bridge testable at
// the external CUDA boundary without adding production hooks.
extern "C" {
CUresult cuDeviceGet(CUdevice*, int);
CUresult cuDevicePrimaryCtxRetain(CUcontext*, CUdevice);
CUresult cuDevicePrimaryCtxRelease(CUdevice);
CUresult cuMemHostAlloc(void**, std::size_t, unsigned);
CUresult cuMemFreeHost(void*);
CUresult cuMemcpyDtoHAsync(void*, CUdeviceptr, std::size_t, CUstream);
CUresult cuMemcpyHtoDAsync(CUdeviceptr, const void*, std::size_t, CUstream);
}

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace {
namespace backend = backends::glm_moe_dsa_resident;
namespace t = expert_transport;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kHidden = 6'144;
constexpr std::size_t kVocabulary = 154'880;
constexpr std::size_t kShardRows = kVocabulary / 2;
constexpr std::size_t kInputBytes = kHidden * 2;
constexpr std::size_t kShardOutputBytes = kShardRows * 2;
constexpr std::size_t kFullOutputBytes = kVocabulary * 2;
constexpr std::size_t kShardWeightBytes = kShardRows * kHidden * 2;
constexpr std::size_t kFullWeightBytes = 2 * kShardWeightBytes;
constexpr std::size_t kWorkspaceBytes = 33'554'432;
constexpr std::size_t kUploadChunkBytes = 64 * 1024 * 1024;
constexpr std::uint64_t kMaximumPosition = std::uint64_t{1} << 40;
constexpr std::uint32_t kOwner = 1, kNode = 0, kDomain = 0;
constexpr t::FrameLimits kWireLimits{kShardOutputBytes, 0, 1};

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void cuda(CUresult result, const char* message) {
  require(result == CUDA_SUCCESS, message);
}
bool nonzero(const t::Digest& value) noexcept {
  std::byte combined{};
  for (const auto byte : value) combined |= byte;
  return combined != std::byte{};
}
t::Deadline deadline() noexcept {
  return Clock::now() + std::chrono::seconds(5);
}
t::Deadline idle_deadline() noexcept {
  return Clock::now() + std::chrono::minutes(10);
}
t::FrameHeader control(const t::Digest& deployment, const t::Digest& connection,
                       t::MessageKind kind, std::uint64_t sequence) noexcept {
  return {kind, deployment, connection, sequence, 0, 0, kOwner, kNode,
          kDomain, 0, 0, t::RemoteStatus::success};
}
t::FrameHeader execute(const t::Digest& deployment, const t::Digest& connection,
                       std::uint64_t sequence, std::uint64_t session,
                       std::uint64_t position) noexcept {
  return {t::MessageKind::execute, deployment, connection, sequence, session,
          position, kOwner, kNode, kDomain, 1, 0,
          t::RemoteStatus::success};
}
bool exact(const t::ReceivedFrame& actual, const t::FrameHeader& expected,
           std::size_t payload_bytes) noexcept {
  return actual.status == t::IoStatus::success && actual.header == expected &&
         actual.payload_bytes == payload_bytes;
}
bool separated(const void* left, std::size_t left_bytes, const void* right,
               std::size_t right_bytes) noexcept {
  const auto a = reinterpret_cast<std::uintptr_t>(left);
  const auto b = reinterpret_cast<std::uintptr_t>(right);
  return a <= b ? b - a >= left_bytes : a - b >= right_bytes;
}
bool aligned_span(const void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
  const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
  return pointer != nullptr && begin % alignment == 0 &&
         begin <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}
bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}

struct OwnedContext final {
  CUcontext expected{};
  bool pushed{};
  explicit OwnedContext(void* value) noexcept
      : expected(static_cast<CUcontext>(value)) {
    CUcontext current{};
    pushed = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    if (pushed && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
  }
  ~OwnedContext() noexcept {
    CUcontext popped{};
    if (pushed &&
        (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != expected))
      std::terminate();
  }
};

struct NativeHandle final {
  void* expected_context{};
  CUstream retire_stream{};
  cublasHandle_t value{};

  bool prepare() noexcept {
    return cublasCreate(&value) == CUBLAS_STATUS_SUCCESS && value != nullptr &&
           cublasSetMathMode(value, CUBLAS_DEFAULT_MATH) ==
               CUBLAS_STATUS_SUCCESS &&
           cublasSetPointerMode(value, CUBLAS_POINTER_MODE_HOST) ==
               CUBLAS_STATUS_SUCCESS;
  }
  void close() noexcept {
    if (value == nullptr) return;
    const OwnedContext context(expected_context);
    if (retire_stream != nullptr &&
        cuStreamSynchronize(retire_stream) != CUDA_SUCCESS)
      std::terminate();
    if (cublasDestroy(value) != CUBLAS_STATUS_SUCCESS) std::terminate();
    value = nullptr;
  }
  ~NativeHandle() noexcept { close(); }
};

bool gemm(cublasHandle_t handle, CUstream stream, void* workspace,
          const void* weight, const void* input, void* output) noexcept {
  const float alpha = 1, beta = 0;
  const bool ok =
      cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS &&
      cublasSetWorkspace(handle, workspace, kWorkspaceBytes) ==
          CUBLAS_STATUS_SUCCESS &&
      cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                   static_cast<int>(kShardRows), 1, static_cast<int>(kHidden),
                   &alpha, weight, CUDA_R_16BF, static_cast<int>(kHidden), input,
                   CUDA_R_16BF, static_cast<int>(kHidden), &beta, output,
                   CUDA_R_16BF, static_cast<int>(kShardRows),
                   CUBLAS_COMPUTE_32F,
                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
  if (cublasSetStream(handle, nullptr) != CUBLAS_STATUS_SUCCESS)
    std::terminate();
  return ok;
}

struct Warmup final {
  void* expected_context{};
  CUstream stream{};
  CUdeviceptr memory{};
  ~Warmup() noexcept {
    if (stream == nullptr && memory == 0) return;
    const OwnedContext context(expected_context);
    if (stream != nullptr && cuStreamSynchronize(stream) != CUDA_SUCCESS)
      std::terminate();
    if (memory != 0 && cuMemFree(memory) != CUDA_SUCCESS) std::terminate();
    if (stream != nullptr && cuStreamDestroy(stream) != CUDA_SUCCESS)
      std::terminate();
  }
};

bool prewarm(cublasHandle_t handle, void* expected_context) noexcept {
  Warmup warm{expected_context};
  constexpr auto operand_bytes =
      kInputBytes + kShardWeightBytes + kShardOutputBytes;
  if (cuStreamCreate(&warm.stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
      cuMemAlloc(&warm.memory, kWorkspaceBytes + operand_bytes) != CUDA_SUCCESS ||
      cuMemsetD8Async(warm.memory + kWorkspaceBytes, 0, operand_bytes,
                      warm.stream) != CUDA_SUCCESS)
    return false;
  const auto input = warm.memory + kWorkspaceBytes;
  const auto weight = input + kInputBytes;
  const auto output = weight + kShardWeightBytes;
  return gemm(handle, warm.stream, reinterpret_cast<void*>(warm.memory),
              reinterpret_cast<void*>(weight), reinterpret_cast<void*>(input),
              reinterpret_cast<void*>(output));
}

struct Instance final {
  LmHeadTpActivationInput activation;
  std::string operation_id;
  t::Digest key{};
  NativeHandle handle;
  std::unique_ptr<t::RdmaPeer> peer;
  void* request_host{};
  void* response_host{};
  std::mutex mutex;
  std::atomic_bool cancelled{false};
  std::uint64_t next_sequence{2};
  bool poisoned{true};

  Instance(const LmHeadTpActivationInput& input, std::string operation)
      : activation(input), operation_id(std::move(operation)),
        key(private_key(input.key_path)) {
    handle.expected_context = input.expected_context;
  }
  void quarantine() noexcept {
    poisoned = true;
    if (peer) peer->close();
  }
  void authenticated_close() noexcept {
    if (!peer) return;
    if (!poisoned &&
        next_sequence != std::numeric_limits<std::uint64_t>::max()) {
      const auto frame = control(activation.deployment, activation.connection,
                                 t::MessageKind::close, next_sequence++);
      if (peer->send(key, frame, {}, deadline(), cancelled) !=
              t::IoStatus::success ||
          !exact(peer->receive(
                     key,
                     {static_cast<std::byte*>(response_host),
                      kShardOutputBytes},
                     deadline(), cancelled),
                 frame, 0))
        poisoned = true;
    }
    peer->close();
  }
  ~Instance() noexcept {
    authenticated_close();
    const OwnedContext context(activation.expected_context);
    if (request_host != nullptr && cuMemFreeHost(request_host) != CUDA_SUCCESS)
      std::terminate();
    if (response_host != nullptr &&
        cuMemFreeHost(response_host) != CUDA_SUCCESS)
      std::terminate();
    request_host = response_host = nullptr;
    handle.close();
  }
};

bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  return backend::lm_head_plugin().validate(node, reason);
}
bool activation_valid(const LmHeadTpActivationInput& input) noexcept {
  return input.expected_context != nullptr &&
         input.context_owner.use_count() != 0 && !input.local_ip.empty() &&
         !input.peer_ip.empty() && input.port >= 1024 &&
         !input.key_path.empty() && nonzero(input.deployment) &&
         nonzero(input.connection) && input.deployment != input.connection;
}

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const LmHeadTpActivationInput*>(opaque);
  if (input == nullptr || !activation_valid(*input) || nodes == nullptr ||
      count != 1 || nodes[0] == nullptr || !validate(nodes[0], reason) ||
      nodes[0]->operation_id == nullptr) {
    if (reason != nullptr && *reason == nullptr)
      *reason = "LM-head TP2 activation requires one complete selected node";
    return nullptr;
  }
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  if (cuInit(0) != CUDA_SUCCESS ||
      cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != input->expected_context ||
      cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major,
                           CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                           device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor,
                           CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                           device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                           device) != CUDA_SUCCESS ||
      major != 12 || minor != 1 || sms != 48) {
    reject(reason, "LM-head TP2 requires current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input, nodes[0]->operation_id);
    if (cuMemHostAlloc(&instance->request_host, kInputBytes, 0) != CUDA_SUCCESS ||
        cuMemHostAlloc(&instance->response_host, kShardOutputBytes, 0) !=
            CUDA_SUCCESS ||
        !instance->handle.prepare() ||
        !prewarm(instance->handle.value, input->expected_context)) {
      reject(reason, "LM-head TP2 native preparation failed");
      return nullptr;
    }
    instance->peer = std::make_unique<t::RdmaPeer>(
        false, input->local_ip, input->peer_ip, input->port, kWireLimits,
        Clock::now() + std::chrono::seconds(60), instance->cancelled);
    const auto hello = control(input->deployment, input->connection,
                               t::MessageKind::hello, 1);
    if (instance->peer->send(instance->key, hello, {}, deadline(),
                             instance->cancelled) != t::IoStatus::success ||
        !exact(instance->peer->receive(
                   instance->key,
                   {static_cast<std::byte*>(instance->response_host),
                    kShardOutputBytes},
                   deadline(), instance->cancelled),
               control(input->deployment, input->connection,
                       t::MessageKind::ready, 1),
               0)) {
      reject(reason, "LM-head TP2 authenticated activation failed");
      return nullptr;
    }
    instance->poisoned = false;
    return instance.release();
  } catch (...) {
    reject(reason, "LM-head TP2 activation failed");
    return nullptr;
  }
}

void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid =
      static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto incompatible =
      static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure =
      static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr)
    return invalid;
  if (!validate(request->descriptor, nullptr) ||
      request->descriptor->operation_id == nullptr ||
      instance->operation_id != request->descriptor->operation_id)
    return incompatible;
  if (request->tokens != 1 || request->session_id == 0 ||
      request->position >= kMaximumPosition ||
      reinterpret_cast<std::uintptr_t>(request->stream) <= 2 ||
      request->inputs == nullptr || request->outputs == nullptr ||
      request->resident_operands == nullptr)
    return invalid;
  const void* pointers[]{request->inputs[0], request->outputs[0],
                         request->resident_operands[0], request->workspace};
  constexpr std::size_t sizes[]{kInputBytes, kFullOutputBytes,
                                kFullWeightBytes, kWorkspaceBytes};
  for (std::size_t i = 0; i < std::size(pointers); ++i)
    if (!aligned_span(pointers[i], sizes[i], i == 3 ? 256 : 16))
      return invalid;
  for (std::size_t i = 0; i < std::size(pointers); ++i)
    for (std::size_t j = i + 1; j < std::size(pointers); ++j)
      if (!separated(pointers[i], sizes[i], pointers[j], sizes[j]))
        return invalid;
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance->activation.expected_context)
    return failure;
  std::unique_lock lock(instance->mutex, std::try_to_lock);
  if (!lock.owns_lock() || instance->poisoned ||
      instance->next_sequence == std::numeric_limits<std::uint64_t>::max())
    return failure;

  const auto stream = static_cast<CUstream>(request->stream);
  const auto hidden = static_cast<CUdeviceptr>(
      reinterpret_cast<std::uintptr_t>(request->inputs[0]));
  const auto output = static_cast<CUdeviceptr>(
      reinterpret_cast<std::uintptr_t>(request->outputs[0]));

  // Private exception to the enqueue-only Resident ABI: complete D2H first,
  // publish the remote request, enqueue rank0 immediately, then block only at
  // the remote join. No allocation, file/hash access, repack or JIT is here.
  if (cuMemcpyDtoHAsync(instance->request_host, hidden, kInputBytes, stream) !=
          CUDA_SUCCESS ||
      cuStreamSynchronize(stream) != CUDA_SUCCESS) {
    instance->quarantine();
    return failure;
  }
  const auto frame = execute(instance->activation.deployment,
                             instance->activation.connection,
                             instance->next_sequence++, request->session_id,
                             request->position);
  if (instance->peer->send(
          instance->key, frame,
          {static_cast<const std::byte*>(instance->request_host), kInputBytes},
          deadline(), instance->cancelled) != t::IoStatus::success) {
    instance->quarantine();
    return failure;
  }
  if (!gemm(instance->handle.value, stream, request->workspace,
            request->resident_operands[0], request->inputs[0],
            request->outputs[0])) {
    instance->quarantine();
    return failure;
  }
  const auto response = instance->peer->receive(
      instance->key,
      {static_cast<std::byte*>(instance->response_host), kShardOutputBytes},
      deadline(), instance->cancelled);
  auto expected = frame;
  expected.kind = t::MessageKind::result;
  if (!exact(response, expected, kShardOutputBytes) ||
      cuMemcpyHtoDAsync(output + kShardOutputBytes, instance->response_host,
                        kShardOutputBytes, stream) != CUDA_SUCCESS) {
    instance->quarantine();
    return failure;
  }
  return static_cast<std::int32_t>(KernelStatusV1::success);
}

class WorkerDevice final {
 public:
  WorkerDevice() {
    try {
      cuda(cuInit(0), "initialize CUDA");
      cuda(cuDeviceGet(&device_, 0), "get CUDA device");
      int major{}, minor{}, sms{};
      cuda(cuDeviceGetAttribute(&major,
                                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                device_),
           "read CUDA major");
      cuda(cuDeviceGetAttribute(&minor,
                                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                device_),
           "read CUDA minor");
      cuda(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                device_),
           "read CUDA SM count");
      require(major == 12 && minor == 1 && sms == 48,
              "LM-head TP2 Worker requires GB10 sm_121/48-SM");
      cuda(cuDevicePrimaryCtxRetain(&context_, device_),
           "retain primary CUDA context");
      retained_ = true;
      cuda(cuCtxPushCurrent(context_), "push primary CUDA context");
      pushed_ = true;
      cuda(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING),
           "create CUDA stream");
    } catch (...) {
      close();
      throw;
    }
  }
  ~WorkerDevice() noexcept { close(); }
  void close() noexcept {
    if (stream_ != nullptr && cuStreamSynchronize(stream_) != CUDA_SUCCESS)
      std::terminate();
    for (std::size_t i = used_; i != 0; --i)
      if (cuMemFree(allocations_[i - 1]) != CUDA_SUCCESS) std::terminate();
    used_ = 0;
    if (stream_ != nullptr && cuStreamDestroy(stream_) != CUDA_SUCCESS)
      std::terminate();
    stream_ = nullptr;
    if (pushed_) {
      CUcontext popped{};
      if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != context_)
        std::terminate();
      pushed_ = false;
    }
    if (retained_ && cuDevicePrimaryCtxRelease(device_) != CUDA_SUCCESS)
      std::terminate();
    retained_ = false;
  }
  CUdeviceptr allocate(std::size_t bytes) {
    require(used_ < allocations_.size(),
            "LM-head TP2 Worker CUDA allocation count exceeded");
    CUdeviceptr result{};
    cuda(cuMemAlloc(&result, bytes), "allocate Worker CUDA buffer");
    allocations_[used_++] = result;
    return result;
  }
  [[nodiscard]] CUstream stream() const noexcept { return stream_; }
  [[nodiscard]] CUcontext context() const noexcept { return context_; }

 private:
  CUdevice device_{};
  CUcontext context_{};
  CUstream stream_{};
  std::array<CUdeviceptr, 4> allocations_{};
  std::size_t used_{};
  bool retained_{}, pushed_{};
};

class PinnedBuffer final {
 public:
  explicit PinnedBuffer(std::size_t bytes) {
    cuda(cuMemHostAlloc(&data_, bytes, 0),
         "allocate pinned LM-head TP2 Worker buffer");
  }
  ~PinnedBuffer() noexcept {
    if (data_ != nullptr && cuMemFreeHost(data_) != CUDA_SUCCESS)
      std::terminate();
  }
  [[nodiscard]] void* get() const noexcept { return data_; }

 private:
  void* data_{};
};

bool same_file(const struct stat& left, const struct stat& right) noexcept {
#if defined(__APPLE__)
  const auto lm = left.st_mtimespec, rm = right.st_mtimespec;
  const auto lc = left.st_ctimespec, rc = right.st_ctimespec;
#else
  const auto lm = left.st_mtim, rm = right.st_mtim;
  const auto lc = left.st_ctim, rc = right.st_ctim;
#endif
  return left.st_dev == right.st_dev && left.st_ino == right.st_ino &&
         left.st_mode == right.st_mode && left.st_nlink == right.st_nlink &&
         left.st_uid == right.st_uid && left.st_gid == right.st_gid &&
         left.st_size == right.st_size && lm.tv_sec == rm.tv_sec &&
         lm.tv_nsec == rm.tv_nsec && lc.tv_sec == rc.tv_sec &&
         lc.tv_nsec == rc.tv_nsec;
}

std::filesystem::path checked_path(const std::filesystem::path& input) {
  require(!input.empty() && input.native().find('\0') == std::string::npos,
          "LM-head TP2 Worker rank1 weight path is not immutable");
  for (const auto& component : input)
    require(component != "..",
            "LM-head TP2 Worker rank1 weight path is not immutable");
  const auto absolute = std::filesystem::absolute(input);
  std::filesystem::path prefix;
  for (const auto& component : absolute) {
    prefix /= component;
    struct stat item{};
    require(::lstat(prefix.c_str(), &item) == 0 && !S_ISLNK(item.st_mode),
            "LM-head TP2 Worker rank1 weight path is not immutable");
  }
  return absolute;
}

struct InputFd final {
  std::filesystem::path path;
  int value{-1};
  struct stat before{};
  explicit InputFd(const std::filesystem::path& input)
      : path(checked_path(input)),
        value(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK |
                                      O_NOFOLLOW)) {}
  ~InputFd() noexcept {
    if (value >= 0) ::close(value);
  }
  InputFd(const InputFd&) = delete;
  InputFd& operator=(const InputFd&) = delete;
};

t::Digest upload_rank1_weight(const std::filesystem::path& path,
                              CUdeviceptr destination, CUstream stream) {
  InputFd file(path);
  require(file.value >= 0 && ::fstat(file.value, &file.before) == 0 &&
              S_ISREG(file.before.st_mode) && file.before.st_size >= 0 &&
              static_cast<std::uintmax_t>(file.before.st_size) ==
                  kShardWeightBytes,
          "LM-head TP2 Worker rank1 weight requires its exact regular file");
  PinnedBuffer staging(kUploadChunkBytes);
  detail::Sha256 digest;
  std::size_t offset{};
  while (offset < kShardWeightBytes) {
    const auto wanted =
        std::min(kShardWeightBytes - offset, kUploadChunkBytes);
    std::size_t received{};
    while (received < wanted) {
      const auto count = ::pread(
          file.value, static_cast<std::byte*>(staging.get()) + received,
          wanted - received, static_cast<off_t>(offset + received));
      if (count < 0 && errno == EINTR) continue;
      require(count > 0,
              "LM-head TP2 Worker rank1 weight changed during read");
      received += static_cast<std::size_t>(count);
    }
    digest.update(static_cast<const std::byte*>(staging.get()), wanted);
    cuda(cuMemcpyHtoDAsync(destination + offset, staging.get(), wanted, stream),
         "upload LM-head TP2 rank1 weight chunk");
    cuda(cuStreamSynchronize(stream),
         "complete LM-head TP2 rank1 weight chunk upload");
#if defined(POSIX_FADV_DONTNEED)
    static_cast<void>(::posix_fadvise(file.value, static_cast<off_t>(offset),
                                     static_cast<off_t>(wanted),
                                     POSIX_FADV_DONTNEED));
#endif
    offset += wanted;
  }
  struct stat after{}, named{};
  require(::fstat(file.value, &after) == 0 && same_file(file.before, after) &&
              ::lstat(file.path.c_str(), &named) == 0 &&
              same_file(file.before, named),
          "LM-head TP2 Worker rank1 weight identity changed during upload");
  return digest.finish();
}
}  // namespace

const ResidentKernelPluginV1& lm_head_tp_plugin() noexcept {
  const auto& base = backend::lm_head_plugin();
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1,
      "mirage.glm_moe_dsa.experimental_lm_head_tp2.v1",
      base.kernel_ids,
      base.kernel_count,
      &validate,
      &create,
      &destroy,
      &launch};
  return plugin;
}

int run_lm_head_tp_worker(const LmHeadTpWorkerInput& input) {
  require(!input.local_ip.empty() && !input.peer_ip.empty() &&
              input.port >= 1024 && !input.key_path.empty() &&
              !input.rank1_weight_path.empty() && nonzero(input.deployment) &&
              nonzero(input.connection) &&
              input.deployment != input.connection &&
              nonzero(input.rank1_weight_sha256),
          "LM-head TP2 Worker activation is incomplete");
  const auto key = private_key(input.key_path);

  WorkerDevice gpu;
  const auto d_workspace = gpu.allocate(kWorkspaceBytes);
  const auto d_hidden = gpu.allocate(kInputBytes);
  const auto d_weight = gpu.allocate(kShardWeightBytes);
  const auto d_output = gpu.allocate(kShardOutputBytes);
  require(upload_rank1_weight(input.rank1_weight_path, d_weight, gpu.stream()) ==
              input.rank1_weight_sha256,
          "LM-head TP2 Worker rank1 weight SHA-256 differs");

  NativeHandle handle;
  handle.expected_context = gpu.context();
  handle.retire_stream = gpu.stream();
  require(handle.prepare(), "LM-head TP2 Worker cuBLAS preparation failed");
  cuda(cuMemsetD8Async(d_hidden, 0, kInputBytes, gpu.stream()),
       "initialize LM-head TP2 Worker warmup input");
  require(gemm(handle.value, gpu.stream(), reinterpret_cast<void*>(d_workspace),
               reinterpret_cast<void*>(d_weight),
               reinterpret_cast<void*>(d_hidden),
               reinterpret_cast<void*>(d_output)),
          "LM-head TP2 Worker half-GEMM warmup failed");
  cuda(cuStreamSynchronize(gpu.stream()),
       "complete LM-head TP2 Worker half-GEMM warmup");

  PinnedBuffer request_host(kInputBytes), response_host(kShardOutputBytes);
  std::atomic_bool cancelled{false};
  t::RdmaPeer peer(true, input.local_ip, input.peer_ip, input.port, kWireLimits,
                   Clock::now() + std::chrono::minutes(10), cancelled);
  auto incoming = peer.receive(
      key, {static_cast<std::byte*>(request_host.get()), kInputBytes},
      deadline(), cancelled);
  const auto hello = control(input.deployment, input.connection,
                             t::MessageKind::hello, 1);
  require(exact(incoming, hello, 0),
          "LM-head TP2 Worker authenticated hello differs");
  const auto ready = control(input.deployment, input.connection,
                             t::MessageKind::ready, 1);
  require(peer.send(key, ready, {}, deadline(), cancelled) ==
              t::IoStatus::success,
          "LM-head TP2 Worker ready send failed");

  std::uint64_t next_sequence = 2;
  for (;;) {
    incoming = peer.receive(
        key, {static_cast<std::byte*>(request_host.get()), kInputBytes},
        idle_deadline(), cancelled);
    require(incoming.status == t::IoStatus::success &&
                incoming.header.sequence == next_sequence &&
                next_sequence != std::numeric_limits<std::uint64_t>::max(),
            "LM-head TP2 Worker stale/exhausted sequence");
    if (incoming.header.kind == t::MessageKind::close) {
      const auto expected = control(input.deployment, input.connection,
                                    t::MessageKind::close, next_sequence);
      require(exact(incoming, expected, 0),
              "LM-head TP2 Worker authenticated close differs");
      require(peer.send(key, expected, {}, deadline(), cancelled) ==
                  t::IoStatus::success,
              "LM-head TP2 Worker close acknowledgement failed");
      peer.close();
      return 0;
    }
    const auto& header = incoming.header;
    require(header.kind == t::MessageKind::execute &&
                header.deployment == input.deployment &&
                header.connection == input.connection &&
                header.session_id != 0 && header.position < kMaximumPosition &&
                header.owner == kOwner && header.node == kNode &&
                header.domain == kDomain && header.tokens == 1 &&
                header.route_count == 0 &&
                header.status == t::RemoteStatus::success &&
                incoming.payload_bytes == kInputBytes,
            "LM-head TP2 Worker execution identity/size differs");
    cuda(cuMemcpyHtoDAsync(d_hidden, request_host.get(), kInputBytes,
                           gpu.stream()),
         "upload remote LM-head hidden state");
    require(gemm(handle.value, gpu.stream(),
                 reinterpret_cast<void*>(d_workspace),
                 reinterpret_cast<void*>(d_weight),
                 reinterpret_cast<void*>(d_hidden),
                 reinterpret_cast<void*>(d_output)),
            "LM-head TP2 Worker half-GEMM launch failed");
    cuda(cuMemcpyDtoHAsync(response_host.get(), d_output, kShardOutputBytes,
                           gpu.stream()),
         "read remote LM-head rank1 logits");
    cuda(cuStreamSynchronize(gpu.stream()),
         "complete remote LM-head rank1 logits");
    auto response = header;
    response.kind = t::MessageKind::result;
    require(peer.send(key, response,
                      {static_cast<const std::byte*>(response_host.get()),
                       kShardOutputBytes},
                      deadline(), cancelled) == t::IoStatus::success,
            "LM-head TP2 Worker result send failed");
    ++next_sequence;
  }
}

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
