#include "attention_output_tp_runtime.hpp"

#include "mirage/backends/glm_moe_dsa_resident/attention_output_plugin.hpp"
#include "peer_connection.hpp"
#include "rdma_peer.hpp"
#include "sha256.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace {
namespace backend = backends::glm_moe_dsa_resident;
namespace t = expert_transport;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kHiddenBytes = 32'768;
constexpr std::size_t kQuantizedBytes = 16'384;
constexpr std::size_t kInputScaleBytes = 512;
constexpr std::size_t kWorkspaceBytes = kQuantizedBytes + kInputScaleBytes;
constexpr std::size_t kShardRows = 3'072;
constexpr std::size_t kColumns = 16'384;
constexpr std::size_t kShardOutputBytes = kShardRows * 2;
constexpr std::size_t kFullOutputBytes = 2 * kShardOutputBytes;
constexpr std::size_t kShardWeightBytes = kShardRows * kColumns;
constexpr std::size_t kShardScaleBytes = kShardRows * 32 * sizeof(std::int32_t);
constexpr std::size_t kFullWeightBytes = 2 * kShardWeightBytes;
constexpr std::size_t kFullScaleBytes = 2 * kShardScaleBytes;
constexpr std::size_t kUploadChunkBytes = 64 * 1024 * 1024;
constexpr std::size_t kMaximumCubinBytes = 64 * 1024 * 1024;
constexpr std::uint64_t kMaximumPosition = std::uint64_t{1} << 40;
constexpr std::uint32_t kOwner = 1, kNode = 0;
constexpr t::FrameLimits kWireLimits{kWorkspaceBytes, 0, 1};
constexpr std::string_view kHalfSymbol =
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj16384ELj128ELj128ELj1ELj64ELj16ELj128ELj128ELj128ELj0ELj9ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj64ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_";
constexpr std::string_view kQuantSymbol = "mirage_glm_shared_quantize_hidden_m1";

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
t::Deadline deadline() noexcept { return Clock::now() + std::chrono::seconds(5); }

t::FrameHeader control(const t::Digest& deployment, const t::Digest& connection,
                       t::MessageKind kind, std::uint64_t sequence) noexcept {
  return {kind, deployment, connection, sequence, 0, 0, kOwner, kNode, 0,
          0, 0, t::RemoteStatus::success};
}
t::FrameHeader execute(const t::Digest& deployment, const t::Digest& connection,
                       std::uint64_t sequence, std::uint64_t session,
                       std::uint64_t position, std::uint32_t layer) noexcept {
  return {t::MessageKind::execute, deployment, connection, sequence, session,
          position, kOwner, kNode, layer, 1, 0,
          t::RemoteStatus::success};
}
bool exact(const t::ReceivedFrame& actual, const t::FrameHeader& expected,
           std::size_t payload_bytes) noexcept {
  return actual.status == t::IoStatus::success && actual.header == expected &&
         actual.payload_bytes == payload_bytes;
}

bool encode(CUtensorMap& map, CUtensorMapDataType dtype, const void* pointer,
            cuuint64_t columns, cuuint64_t rows, cuuint64_t stride,
            cuuint32_t box_columns, cuuint32_t box_rows,
            CUtensorMapSwizzle swizzle) noexcept {
  const cuuint64_t shape[]{columns, rows}, strides[]{stride};
  const cuuint32_t box[]{box_columns, box_rows}, element_strides[]{1, 1};
  return cuTensorMapEncodeTiled(
             &map, dtype, 2, const_cast<void*>(pointer), shape, strides, box,
             element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

struct NativeFunctions final {
  CUmodule half_module{}, quant_module{};
  CUfunction half{}, quant{};

  bool load(const std::filesystem::path& half_path,
            const std::filesystem::path& quant_path,
            const t::Digest& expected_half,
            const t::Digest& expected_quant) {
    const auto half_image = read_regular_file(half_path, kMaximumCubinBytes);
    const auto quant_image = read_regular_file(quant_path, kMaximumCubinBytes);
    detail::Sha256 half_digest, quant_digest;
    half_digest.update(reinterpret_cast<const std::byte*>(half_image.data()),
                       half_image.size());
    quant_digest.update(reinterpret_cast<const std::byte*>(quant_image.data()),
                        quant_image.size());
    if (half_image.empty() || quant_image.empty() ||
        half_digest.finish() != expected_half ||
        quant_digest.finish() != expected_quant ||
        cuModuleLoadData(&half_module, half_image.data()) != CUDA_SUCCESS ||
        half_module == nullptr ||
        cuModuleGetFunction(&half, half_module, kHalfSymbol.data()) != CUDA_SUCCESS ||
        half == nullptr || cuFuncLoad(half) != CUDA_SUCCESS ||
        cuFuncSetAttribute(half, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                           95'872) != CUDA_SUCCESS ||
        cuModuleLoadData(&quant_module, quant_image.data()) != CUDA_SUCCESS ||
        quant_module == nullptr ||
        cuModuleGetFunction(&quant, quant_module, kQuantSymbol.data()) != CUDA_SUCCESS ||
        quant == nullptr || cuFuncLoad(quant) != CUDA_SUCCESS)
      return false;
    return true;
  }

  void close() noexcept {
    if (quant_module != nullptr && cuModuleUnload(quant_module) != CUDA_SUCCESS)
      std::terminate();
    quant_module = nullptr;
    quant = nullptr;
    if (half_module != nullptr && cuModuleUnload(half_module) != CUDA_SUCCESS)
      std::terminate();
    half_module = nullptr;
    half = nullptr;
  }
  ~NativeFunctions() noexcept { close(); }
};

bool launch_quant(CUfunction function, CUdeviceptr hidden, CUdeviceptr workspace,
                  CUstream stream) noexcept {
  CUdeviceptr scale = workspace + kQuantizedBytes;
  void* arguments[]{&hidden, &workspace, &scale};
  return cuLaunchKernel(function, 8, 1, 1, 256, 1, 1, 0, stream, arguments,
                        nullptr) == CUDA_SUCCESS;
}

bool launch_half(CUfunction function, CUdeviceptr weight, CUdeviceptr scale,
                 std::uint32_t scale_stride_rows, CUdeviceptr workspace,
                 CUdeviceptr output, CUstream stream) noexcept {
  static_assert(sizeof(CUtensorMap) == 128 && alignof(CUtensorMap) == 128);
  alignas(128) CUtensorMap maps[5]{};
  if (!encode(maps[0], CU_TENSOR_MAP_DATA_TYPE_UINT8,
              reinterpret_cast<void*>(weight), kColumns, kShardRows, kColumns,
              128, 64, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !encode(maps[1], CU_TENSOR_MAP_DATA_TYPE_UINT8,
              reinterpret_cast<void*>(workspace), kColumns, 1, kColumns, 128,
              16, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !encode(maps[2], CU_TENSOR_MAP_DATA_TYPE_INT32,
              reinterpret_cast<void*>(scale), kShardRows, 32,
              static_cast<cuuint64_t>(scale_stride_rows) * sizeof(std::int32_t),
              64, 1, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !encode(maps[3], CU_TENSOR_MAP_DATA_TYPE_INT32,
              reinterpret_cast<void*>(workspace + kQuantizedBytes), 4, 32, 16,
              16, 1, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !encode(maps[4], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
              reinterpret_cast<void*>(output), kShardRows, kShardRows,
              kShardOutputBytes, 16, 64, CU_TENSOR_MAP_SWIZZLE_NONE))
    return false;
  CUdeviceptr unused{};
  std::uint32_t m = kShardRows, n = 1, k = kColumns, stride_m = 1,
                stride_n = kShardRows, stride_batch = 0;
  void* arguments[]{&output, &unused, &unused, &unused, &unused, &unused,
                    &unused, &m, &n, &k, &stride_m, &stride_n, &stride_batch,
                    &maps[0], &maps[1], &maps[2], &maps[3], &maps[4]};
  const CUlaunchConfig config{48, 1, 1, 384, 1, 1, 95'872, stream, nullptr, 0};
  return cuLaunchKernelEx(&config, function, arguments, nullptr) == CUDA_SUCCESS;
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

std::optional<std::uint32_t> operation_layer(std::string_view operation) noexcept {
  constexpr std::string_view prefix = "layer.";
  constexpr std::string_view suffix = ".attention_output";
  if (!operation.starts_with(prefix) || !operation.ends_with(suffix) ||
      operation.size() <= prefix.size() + suffix.size())
    return std::nullopt;
  const auto digits = operation.substr(
      prefix.size(), operation.size() - prefix.size() - suffix.size());
  std::uint32_t layer{};
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), layer);
  if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size())
    return std::nullopt;
  return layer;
}

bool layer_range(std::uint32_t first, std::uint32_t count,
                 std::uint32_t& end) noexcept {
  if (count == 0 || first > std::numeric_limits<std::uint32_t>::max() - count)
    return false;
  end = first + count;
  return true;
}

struct Instance final {
  AttentionOutputTpActivationInput activation;
  std::vector<std::string> operation_ids;
  t::Digest key{};
  NativeFunctions functions;
  std::unique_ptr<t::RdmaPeer> peer;
  void* request_host{};
  void* response_host{};
  std::mutex mutex;
  std::atomic_bool cancelled{false};
  std::uint64_t next_sequence{2};
  bool poisoned{true};

  explicit Instance(const AttentionOutputTpActivationInput& input,
                    std::vector<std::string> operations)
      : activation(input), operation_ids(std::move(operations)),
        key(private_key(input.key_path)) {}

  void quarantine() noexcept {
    poisoned = true;
    if (peer) peer->close();
  }
  void authenticated_close() noexcept {
    if (!peer) return;
    if (!poisoned && next_sequence != std::numeric_limits<std::uint64_t>::max()) {
      const auto frame = control(activation.deployment, activation.connection,
                                 t::MessageKind::close, next_sequence++);
      if (peer->send(key, frame, {}, deadline(), cancelled) != t::IoStatus::success ||
          !exact(peer->receive(key,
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
    CUcontext current{};
    const auto expected = static_cast<CUcontext>(activation.expected_context);
    const bool push = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    if (push && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
    if (request_host != nullptr && cuMemFreeHost(request_host) != CUDA_SUCCESS)
      std::terminate();
    if (response_host != nullptr && cuMemFreeHost(response_host) != CUDA_SUCCESS)
      std::terminate();
    request_host = response_host = nullptr;
    functions.close();
    if (push && (cuCtxPopCurrent(&current) != CUDA_SUCCESS || current != expected))
      std::terminate();
  }
};

bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  return backend::attention_output_plugin().validate(node, reason);
}
bool activation_valid(const AttentionOutputTpActivationInput& input) noexcept {
  std::uint32_t end{};
  return input.expected_context != nullptr && input.context_owner.use_count() != 0 &&
         !input.local_ip.empty() && !input.peer_ip.empty() && input.port >= 1024 &&
         !input.half_cubin_path.empty() && !input.quant_cubin_path.empty() &&
         !input.key_path.empty() && nonzero(input.deployment) &&
         nonzero(input.half_cubin_sha256) && nonzero(input.quant_cubin_sha256) &&
         nonzero(input.connection) && input.deployment != input.connection &&
         layer_range(input.first_layer, input.layer_count, end);
}
bool reject(const char** reason, const char* message) noexcept {
  if (reason) *reason = message;
  return false;
}

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto* input = static_cast<const AttentionOutputTpActivationInput*>(opaque);
  if (input == nullptr || !activation_valid(*input) || nodes == nullptr ||
      count != input->layer_count) {
    if (reason && *reason == nullptr)
      *reason = "attention-output TP2 node range and private activation differ";
    return nullptr;
  }
  std::vector<std::string> operations;
  try {
    operations.resize(count);
    for (std::size_t index = 0; index < count; ++index) {
      if (nodes[index] == nullptr || !validate(nodes[index], reason) ||
          nodes[index]->operation_id == nullptr) return nullptr;
      const auto layer = operation_layer(nodes[index]->operation_id);
      if (!layer || *layer < input->first_layer ||
          *layer - input->first_layer >= input->layer_count) {
        reject(reason, "attention-output TP2 operation is outside its layer range");
        return nullptr;
      }
      auto& slot = operations[*layer - input->first_layer];
      if (!slot.empty()) {
        reject(reason, "attention-output TP2 layer is duplicated");
        return nullptr;
      }
      slot = nodes[index]->operation_id;
    }
    for (const auto& operation : operations) {
      if (operation.empty()) {
        reject(reason, "attention-output TP2 layer range contains a gap");
        return nullptr;
      }
    }
  } catch (...) {
    reject(reason, "attention-output TP2 operation mapping allocation failed");
    return nullptr;
  }
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  if (cuInit(0) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != input->expected_context || cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                           device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                           device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                           device) != CUDA_SUCCESS ||
      major != 12 || minor != 1 || sms != 48) {
    reject(reason,
           "attention-output TP2 requires current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input, std::move(operations));
    if (!instance->functions.load(input->half_cubin_path,
                                  input->quant_cubin_path,
                                  input->half_cubin_sha256,
                                  input->quant_cubin_sha256) ||
        cuMemHostAlloc(&instance->request_host, kWorkspaceBytes, 0) != CUDA_SUCCESS ||
        cuMemHostAlloc(&instance->response_host, kShardOutputBytes, 0) != CUDA_SUCCESS) {
      reject(reason, "attention-output TP2 native preload/allocation failed");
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
      reject(reason, "attention-output TP2 authenticated activation failed");
      return nullptr;
    }
    instance->poisoned = false;
    return instance.release();
  } catch (...) {
    reject(reason, "attention-output TP2 activation failed");
    return nullptr;
  }
}

void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto incompatible =
      static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr)
    return invalid;
  if (!validate(request->descriptor, nullptr) ||
      request->descriptor->operation_id == nullptr)
    return incompatible;
  const auto operation = std::find(instance->operation_ids.begin(),
                                   instance->operation_ids.end(),
                                   request->descriptor->operation_id);
  if (operation == instance->operation_ids.end()) return incompatible;
  const auto layer_index = static_cast<std::uint32_t>(
      operation - instance->operation_ids.begin());
  const auto layer = instance->activation.first_layer + layer_index;
  if (request->tokens != 1 || request->session_id == 0 ||
      request->position >= kMaximumPosition ||
      reinterpret_cast<std::uintptr_t>(request->stream) <= 2 ||
      request->inputs == nullptr || request->outputs == nullptr ||
      request->resident_operands == nullptr)
    return invalid;
  const void* pointers[]{request->inputs[0], request->outputs[0],
                         request->resident_operands[0],
                         request->resident_operands[1], request->workspace};
  constexpr std::size_t sizes[]{kHiddenBytes, kFullOutputBytes, kFullWeightBytes,
                                kFullScaleBytes, kWorkspaceBytes};
  for (std::size_t i = 0; i < std::size(pointers); ++i)
    if (!aligned_span(pointers[i], sizes[i], i == 4 ? 256 : 16)) return invalid;
  for (std::size_t i = 0; i < std::size(pointers); ++i)
    for (std::size_t j = i + 1; j < std::size(pointers); ++j)
      if (!separated(pointers[i], sizes[i], pointers[j], sizes[j])) return invalid;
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
  const auto weight = static_cast<CUdeviceptr>(
      reinterpret_cast<std::uintptr_t>(request->resident_operands[0]));
  const auto scale = static_cast<CUdeviceptr>(
      reinterpret_cast<std::uintptr_t>(request->resident_operands[1]));
  const auto workspace = static_cast<CUdeviceptr>(
      reinterpret_cast<std::uintptr_t>(request->workspace));

  // Experimental exception to ResidentKernelPluginV1's enqueue-only rule:
  // one bounded D2H + authenticated RDMA fork/join occurs inside launch. This
  // bridge is a full-layer decision gate and must not be promoted as the
  // production ABI. No allocation, file access, hashing, repack or JIT occurs.
  if (!launch_quant(instance->functions.quant, hidden, workspace, stream) ||
      cuMemcpyDtoHAsync(instance->request_host, workspace, kWorkspaceBytes,
                        stream) != CUDA_SUCCESS ||
      cuStreamSynchronize(stream) != CUDA_SUCCESS ||
      !launch_half(instance->functions.half, weight, scale, 6'144, workspace,
                   output, stream)) {
    instance->quarantine();
    return failure;
  }
  const auto frame = execute(instance->activation.deployment,
                             instance->activation.connection,
                             instance->next_sequence++, request->session_id,
                             request->position, layer);
  if (instance->peer->send(
          instance->key, frame,
          {static_cast<const std::byte*>(instance->request_host), kWorkspaceBytes},
          deadline(), instance->cancelled) != t::IoStatus::success) {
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
            "attention-output TP2 Worker requires GB10 sm_121/48-SM");
    cuda(cuDevicePrimaryCtxRetain(&context_, device_),
         "retain primary CUDA context");
    cuda(cuCtxPushCurrent(context_), "push primary CUDA context");
    cuda(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "create CUDA stream");
  }
  ~WorkerDevice() noexcept {
    if (stream_ != nullptr && cuStreamSynchronize(stream_) != CUDA_SUCCESS)
      std::terminate();
    for (std::size_t i = used_; i != 0; --i)
      if (cuMemFree(allocations_[i - 1]) != CUDA_SUCCESS) std::terminate();
    if (stream_ != nullptr && cuStreamDestroy(stream_) != CUDA_SUCCESS)
      std::terminate();
    CUcontext popped{};
    if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != context_ ||
        cuDevicePrimaryCtxRelease(device_) != CUDA_SUCCESS)
      std::terminate();
  }
  CUdeviceptr allocate(std::size_t bytes) {
    require(used_ < allocations_.size(), "Worker CUDA allocation count exceeded");
    CUdeviceptr result{};
    cuda(cuMemAlloc(&result, bytes), "allocate Worker CUDA buffer");
    allocations_[used_++] = result;
    return result;
  }
  [[nodiscard]] CUstream stream() const noexcept { return stream_; }

 private:
  CUdevice device_{};
  CUcontext context_{};
  CUstream stream_{};
  std::array<CUdeviceptr, 4> allocations_{};
  std::size_t used_{};
};

class PinnedBuffer final {
 public:
  explicit PinnedBuffer(std::size_t bytes) {
    cuda(cuMemHostAlloc(&data_, bytes, 0), "allocate pinned Worker buffer");
  }
  ~PinnedBuffer() noexcept {
    if (data_ != nullptr && cuMemFreeHost(data_) != CUDA_SUCCESS) std::terminate();
  }
  [[nodiscard]] void* get() const noexcept { return data_; }

 private:
 void* data_{};
};

struct InputFd final {
  int value{-1};
  explicit InputFd(const std::filesystem::path& path)
      : value(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK |
                                      O_NOFOLLOW)) {}
  ~InputFd() { if (value >= 0) ::close(value); }
  InputFd(const InputFd&) = delete;
  InputFd& operator=(const InputFd&) = delete;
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

std::size_t total_bytes(std::uint32_t count, std::size_t per_layer,
                        const char* message) {
  require(count != 0 && count <= std::numeric_limits<std::size_t>::max() / per_layer,
          message);
  return static_cast<std::size_t>(count) * per_layer;
}

t::Digest upload_regular_file(const std::filesystem::path& path,
                              std::size_t expected_bytes,
                              CUdeviceptr destination, CUstream stream) {
  require(expected_bytes != 0 && expected_bytes <=
              static_cast<std::uintmax_t>(std::numeric_limits<off_t>::max()),
          "attention-output TP2 Worker operand size is unsupported");
  InputFd file(path);
  struct stat before{}, after{}, named{};
  require(file.value >= 0 && ::fstat(file.value, &before) == 0 &&
              S_ISREG(before.st_mode) && before.st_size >= 0 &&
              static_cast<std::uintmax_t>(before.st_size) == expected_bytes,
          "attention-output TP2 Worker operand requires its exact regular file");
  PinnedBuffer staging(std::min(expected_bytes, kUploadChunkBytes));
  detail::Sha256 digest;
  std::size_t offset{};
  while (offset < expected_bytes) {
    const auto wanted = std::min(expected_bytes - offset, kUploadChunkBytes);
    std::size_t read{};
    while (read < wanted) {
      const auto count = ::pread(
          file.value, static_cast<std::byte*>(staging.get()) + read,
          wanted - read, static_cast<off_t>(offset + read));
      if (count < 0 && errno == EINTR) continue;
      require(count > 0, "attention-output TP2 Worker operand changed during read");
      read += static_cast<std::size_t>(count);
    }
    digest.update(static_cast<const std::byte*>(staging.get()), wanted);
    cuda(cuMemcpyHtoDAsync(destination + offset, staging.get(), wanted, stream),
         "upload rank1 O operand chunk");
    cuda(cuStreamSynchronize(stream), "complete rank1 O operand chunk upload");
#if defined(POSIX_FADV_DONTNEED)
    static_cast<void>(::posix_fadvise(file.value, static_cast<off_t>(offset),
                                     static_cast<off_t>(wanted),
                                     POSIX_FADV_DONTNEED));
#endif
    offset += wanted;
  }
  require(::fstat(file.value, &after) == 0 && same_file(before, after) &&
              ::lstat(path.c_str(), &named) == 0 && same_file(before, named),
          "attention-output TP2 Worker operand changed during upload");
  return digest.finish();
}
}  // namespace

const ResidentKernelPluginV1& attention_output_tp_plugin() noexcept {
  const auto& base = backend::attention_output_plugin();
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1,
      "mirage.glm_moe_dsa.experimental_attention_output_tp2.v1",
      base.kernel_ids,
      base.kernel_count,
      &validate,
      &create,
      &destroy,
      &launch};
  return plugin;
}

int run_attention_output_tp_worker(const AttentionOutputTpWorkerInput& input) {
  std::uint32_t layer_end{};
  require(!input.local_ip.empty() && !input.peer_ip.empty() && input.port >= 1024 &&
              !input.half_cubin_path.empty() && !input.quant_cubin_path.empty() &&
              !input.key_path.empty() && !input.rank1_weight_path.empty() &&
              !input.rank1_scale_path.empty() && nonzero(input.deployment) &&
              nonzero(input.connection) && input.deployment != input.connection &&
              nonzero(input.half_cubin_sha256) &&
              nonzero(input.quant_cubin_sha256) &&
              nonzero(input.rank1_weight_sha256) &&
              nonzero(input.rank1_scale_sha256) &&
              layer_range(input.first_layer, input.layer_count, layer_end),
          "attention-output TP2 Worker activation is incomplete");
  const auto weight_bytes = total_bytes(
      input.layer_count, kShardWeightBytes,
      "attention-output TP2 Worker weight arena size overflows");
  const auto scale_bytes = total_bytes(
      input.layer_count, kShardScaleBytes,
      "attention-output TP2 Worker scale arena size overflows");
  const auto key = private_key(input.key_path);

  WorkerDevice gpu;
  const auto d_workspace = gpu.allocate(kWorkspaceBytes);
  const auto d_weight = gpu.allocate(weight_bytes);
  const auto d_scale = gpu.allocate(scale_bytes);
  const auto d_output = gpu.allocate(kShardOutputBytes);
  require(upload_regular_file(input.rank1_weight_path, weight_bytes, d_weight,
                              gpu.stream()) == input.rank1_weight_sha256,
          "attention-output TP2 Worker rank1 weight SHA-256 differs");
  require(upload_regular_file(input.rank1_scale_path, scale_bytes, d_scale,
                              gpu.stream()) == input.rank1_scale_sha256,
          "attention-output TP2 Worker rank1 scale SHA-256 differs");
  NativeFunctions functions;
  require(functions.load(input.half_cubin_path, input.quant_cubin_path,
                         input.half_cubin_sha256,
                         input.quant_cubin_sha256),
          "attention-output TP2 Worker native preload/digest failed");
  PinnedBuffer request_host(kWorkspaceBytes), response_host(kShardOutputBytes);
  std::atomic_bool cancelled{false};
  t::RdmaPeer peer(true, input.local_ip, input.peer_ip, input.port, kWireLimits,
                   Clock::now() + std::chrono::minutes(10), cancelled);
  auto incoming = peer.receive(
      key, {static_cast<std::byte*>(request_host.get()), kWorkspaceBytes}, deadline(),
      cancelled);
  const auto hello = control(input.deployment, input.connection,
                             t::MessageKind::hello, 1);
  require(exact(incoming, hello, 0),
          "attention-output TP2 Worker authenticated hello differs");
  const auto ready = control(input.deployment, input.connection,
                             t::MessageKind::ready, 1);
  require(peer.send(key, ready, {}, deadline(), cancelled) == t::IoStatus::success,
          "attention-output TP2 Worker ready send failed");

  std::uint64_t next_sequence = 2;
  for (;;) {
    incoming = peer.receive(
        key, {static_cast<std::byte*>(request_host.get()), kWorkspaceBytes},
        deadline(), cancelled);
    require(incoming.status == t::IoStatus::success &&
                incoming.header.sequence == next_sequence &&
                next_sequence != std::numeric_limits<std::uint64_t>::max(),
            "attention-output TP2 Worker stale/exhausted sequence");
    if (incoming.header.kind == t::MessageKind::close) {
      const auto expected = control(input.deployment, input.connection,
                                    t::MessageKind::close, next_sequence);
      require(exact(incoming, expected, 0),
              "attention-output TP2 Worker authenticated close differs");
      require(peer.send(key, expected, {}, deadline(), cancelled) ==
                  t::IoStatus::success,
              "attention-output TP2 Worker close acknowledgement failed");
      peer.close();
      return 0;
    }
    const auto& header = incoming.header;
    require(header.kind == t::MessageKind::execute &&
                header.deployment == input.deployment &&
                header.connection == input.connection && header.session_id != 0 &&
                header.position < kMaximumPosition &&
                header.owner == kOwner && header.node == kNode &&
                header.domain >= input.first_layer &&
                header.domain < layer_end && header.tokens == 1 &&
                header.route_count == 0 &&
                header.status == t::RemoteStatus::success &&
                incoming.payload_bytes == kWorkspaceBytes,
            "attention-output TP2 Worker execution identity/size differs");
    cuda(cuMemcpyHtoDAsync(d_workspace, request_host.get(), kWorkspaceBytes,
                           gpu.stream()),
         "upload remote O quant workspace");
    const auto layer = static_cast<std::size_t>(header.domain - input.first_layer);
    require(launch_half(functions.half,
                        d_weight + layer * kShardWeightBytes,
                        d_scale + layer * kShardScaleBytes, kShardRows,
                        d_workspace, d_output, gpu.stream()),
            "attention-output TP2 Worker launch failed");
    cuda(cuMemcpyDtoHAsync(response_host.get(), d_output, kShardOutputBytes,
                           gpu.stream()),
         "read remote O output");
    cuda(cuStreamSynchronize(gpu.stream()),
         "complete remote O output");
    auto response = header;
    response.kind = t::MessageKind::result;
    require(peer.send(
                key, response,
                {static_cast<const std::byte*>(response_host.get()),
                 kShardOutputBytes},
                deadline(), cancelled) == t::IoStatus::success,
            "attention-output TP2 Worker result send failed");
    ++next_sequence;
  }
}

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
