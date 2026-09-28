#include "lm_head_tp_runtime.hpp"

#include "mirage/backends/glm_moe_dsa_resident/lm_head_plugin.hpp"
#include "peer_connection.hpp"
#include "rdma_peer.hpp"

#include <cublas_v2.h>
#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>

#include <sys/stat.h>
#include <unistd.h>

namespace d = mirage::experiments::glm_moe_dsa::dual_node;
namespace t = mirage::expert_transport;

std::atomic_bool forbid_tp_heap{false};
void* operator new(std::size_t bytes) {
  if (forbid_tp_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* pointer = std::malloc(bytes == 0 ? 1 : bytes)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_tp_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* pointer{};
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment),
                       bytes == 0 ? 1 : bytes) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
  return ::operator new(bytes, alignment);
}
void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes, tag);
}
void* operator new(std::size_t bytes, std::align_val_t alignment,
                   const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes, alignment); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, std::align_val_t alignment,
                     const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes, alignment, tag);
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, const std::nothrow_t&) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, const std::nothrow_t&) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, std::align_val_t,
                     const std::nothrow_t&) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::align_val_t,
                       const std::nothrow_t&) noexcept {
  std::free(pointer);
}

struct cublasContext {
  CUstream stream{};
  void* workspace{};
  bool alive{};
};

namespace {
using namespace mirage;

constexpr std::size_t kInputBytes = 12'288;
constexpr std::size_t kOutputBytes = 309'760;
constexpr std::size_t kRank1OutputBytes = 154'880;
constexpr std::size_t kFullWeightBytes = 1'903'165'440;
constexpr std::size_t kRank1WeightBytes = 951'582'720;
constexpr std::size_t kWorkspaceBytes = 33'554'432;
constexpr std::uintptr_t kWarmMemory = 0x400000000ULL;
constexpr std::uintptr_t kWarmStream = 0x6000;

enum class Event : std::uint8_t { d2h, synchronize, send, gemm, receive, h2d };
struct Fake final {
  CUcontext context{reinterpret_cast<CUcontext>(0xc000)};
  std::array<Event, 32> events{};
  std::size_t event_count{};
  std::size_t allocations{};
  std::size_t host_allocations{};
  std::size_t sent_bytes{}, received_capacity{};
  int m{}, n{}, k{}, lda{}, ldb{}, ldc{};
  bool fail_receive{}, closed{}, launch_pending{}, record_events{};
  std::filesystem::path mutate_path;
  t::FrameHeader last_header{};

  void event(Event value) {
    if (!record_events) return;
    if (event_count >= events.size()) std::abort();
    events[event_count++] = value;
  }
};
Fake fake;
cublasContext handles[4];

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}
void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }
t::Digest pattern(std::byte value) {
  t::Digest result{};
  result.fill(value);
  return result;
}
void reset_fake() {
  fake = {};
  fake.context = reinterpret_cast<CUcontext>(0xc000);
  for (auto& handle : handles) {
    require(!handle.alive, "previous test leaked a cuBLAS handle");
    handle = {};
  }
}

struct Node final {
  RuntimeTensorDescriptorV1 input{
      "normalized", kInputBytes, ScalarType::bf16, 2, {1, 6144}, {6144, 1}};
  RuntimeTensorDescriptorV1 output{
      "logits", kOutputBytes, ScalarType::bf16, 2,
      {1, 154880}, {154880, 1}};
  ResidentOperandDescriptorV1 weight{
      "head_weight", 4096, kFullWeightBytes, ScalarType::bf16, 2,
      {154880, 6144}, {6144, 1}};
  ResidentNodeDescriptorV1 descriptor{
      "lm_head", "glm_moe_dsa.lm_head_logits.v1", "sm_121",
      kWorkspaceBytes, 256, &input, 1, &output, 1, nullptr, 0, &weight, 1};
};

struct Request final {
  const void* inputs[1]{address(0x100000)};
  void* outputs[1]{address(0x200000)};
  const void* operands[1]{address(0x100000000ULL)};
  ResidentLaunchV1 value;
  explicit Request(const Node& node)
      : value{&node.descriptor, inputs, outputs, nullptr, operands,
              address(0x200000000ULL), 1, 7, 11, address(0x50000000)} {}
};

d::LmHeadTpActivationInput activation() {
  d::LmHeadTpActivationInput input;
  input.expected_context = fake.context;
  input.context_owner = std::make_shared<int>(7);
  input.local_ip = "10.0.0.1";
  input.peer_ip = "10.0.0.2";
  input.port = 12345;
  input.key_path = "/unused/private-key";
  input.deployment = pattern(std::byte{2});
  input.connection = pattern(std::byte{3});
  return input;
}

void descriptor_contract() {
  const auto& plugin = d::lm_head_tp_plugin();
  Node node;
  const char* reason = "not cleared";
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              std::strcmp(plugin.kernel_ids[0],
                          "glm_moe_dsa.lm_head_logits.v1") == 0 &&
              plugin.validate(&node.descriptor, &reason) && reason == nullptr,
          "TP2 must preserve the complete LM-head descriptor contract");
  node.output.shape[1] = 77'440;
  require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
          "TP2 admitted a half-vocabulary public descriptor");
}

void launch_overlaps_remote_and_local_without_allocation() {
  reset_fake();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto input = activation();
  auto* instance = d::lm_head_tp_plugin().create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "TP2 activation failed");
  fake.events = {};
  fake.event_count = fake.allocations = 0;
  fake.record_events = true;
  Request request(node);
  forbid_tp_heap.store(true, std::memory_order_release);
  const auto status = d::lm_head_tp_plugin().launch(instance, &request.value);
  forbid_tp_heap.store(false, std::memory_order_release);
  constexpr std::array expected{Event::d2h, Event::synchronize, Event::send,
                                Event::gemm, Event::receive, Event::h2d};
  require(status == static_cast<std::int32_t>(KernelStatusV1::success) &&
              fake.event_count == expected.size() &&
              std::equal(expected.begin(), expected.end(), fake.events.begin()),
          "launch is not D2H-complete -> send -> local enqueue -> receive/join");
  require(fake.sent_bytes == kInputBytes &&
              fake.received_capacity == kRank1OutputBytes &&
              fake.m == 77'440 && fake.n == 1 && fake.k == 6144 &&
              fake.lda == 6144 && fake.ldb == 6144 && fake.ldc == 77'440 &&
              fake.allocations == 0,
          "launch shape, wire extent, or allocation contract differs");
  d::lm_head_tp_plugin().destroy(instance);
}

void failed_join_quarantines_the_connection() {
  reset_fake();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto input = activation();
  auto* instance = d::lm_head_tp_plugin().create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "failure test activation failed");
  fake.event_count = 0;
  fake.record_events = true;
  fake.fail_receive = true;
  Request request(node);
  require(d::lm_head_tp_plugin().launch(instance, &request.value) ==
                  static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
              fake.closed,
          "failed remote join did not quarantine the connection");
  const auto calls = fake.event_count;
  require(d::lm_head_tp_plugin().launch(instance, &request.value) ==
                  static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
              fake.event_count == calls,
          "quarantined connection was reused");
  d::lm_head_tp_plugin().destroy(instance);
}

struct Temp final {
  std::filesystem::path root;
  Temp() {
    std::array<char, 64> name{};
#if defined(__APPLE__)
    constexpr char value[] = "/private/tmp/mirage-lm-head-tp.XXXXXX";
#else
    constexpr char value[] = "/tmp/mirage-lm-head-tp.XXXXXX";
#endif
    std::copy(std::begin(value), std::end(value), name.begin());
    const auto* created = ::mkdtemp(name.data());
    require(created != nullptr, "cannot create TP2 test directory");
    root = created;
  }
  ~Temp() {
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
  }
};
void sparse(const std::filesystem::path& path, std::size_t bytes) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  require(file.good() && bytes != 0, "cannot create sparse rank1 weight");
  file.seekp(static_cast<std::streamoff>(bytes - 1));
  file.put('\0');
  file.close();
  require(file.good(), "cannot finish sparse rank1 weight");
}
d::LmHeadTpWorkerInput worker_input(const std::filesystem::path& weight) {
  d::LmHeadTpWorkerInput input;
  input.local_ip = "10.0.0.2";
  input.peer_ip = "10.0.0.1";
  input.port = 12345;
  input.key_path = "/unused/private-key";
  input.rank1_weight_path = weight;
  input.deployment = pattern(std::byte{2});
  input.connection = pattern(std::byte{3});
  input.rank1_weight_sha256 = pattern(std::byte{4});
  return input;
}
void rejected(const d::LmHeadTpWorkerInput& input, const char* expected) {
  try {
    (void)d::run_lm_head_tp_worker(input);
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()) != expected) {
      std::cerr << "expected: " << expected << "\nactual: " << error.what()
                << '\n';
      std::exit(1);
    }
    return;
  }
  require(false, "Worker accepted an invalid rank1 artifact");
}

void worker_rejects_digest_and_file_identity_errors() {
  reset_fake();
  Temp temp;
  const auto small = temp.root / "small";
  sparse(small, 1);
  auto input = worker_input(small);
  rejected(input, "LM-head TP2 Worker rank1 weight requires its exact regular file");

  const auto fifo = temp.root / "fifo";
  require(::mkfifo(fifo.c_str(), 0600) == 0, "cannot create Worker FIFO fixture");
  input.rank1_weight_path = fifo;
  rejected(input, "LM-head TP2 Worker rank1 weight requires its exact regular file");

  const auto link = temp.root / "weight-link";
  require(::symlink(small.c_str(), link.c_str()) == 0,
          "cannot create Worker symlink fixture");
  input.rank1_weight_path = link;
  rejected(input, "LM-head TP2 Worker rank1 weight path is not immutable");

  const auto changed = temp.root / "changed";
  sparse(changed, kRank1WeightBytes);
  input.rank1_weight_path = changed;
  fake.mutate_path = changed;
  rejected(input, "LM-head TP2 Worker rank1 weight changed during read");
  fake.mutate_path.clear();

  const auto weight = temp.root / "weight";
  sparse(weight, kRank1WeightBytes);
  input.rank1_weight_path = weight;
  rejected(input, "LM-head TP2 Worker rank1 weight SHA-256 differs");

  input.rank1_weight_sha256 = {};
  fake.allocations = 0;
  rejected(input, "LM-head TP2 Worker activation is incomplete");
  require(fake.allocations == 0,
          "zero artifact digest reached Worker CUDA activation");
}
}  // namespace

namespace mirage::expert_transport {
t::Digest private_key(const std::filesystem::path&) {
  return pattern(std::byte{1});
}
}  // namespace mirage::expert_transport

namespace mirage::expert_transport {
struct RdmaPeer::Impl {};
RdmaPeer::RdmaPeer(bool, std::string_view, std::string_view, std::uint16_t,
                   FrameLimits, Deadline, const std::atomic_bool&)
    : impl_(std::make_unique<Impl>()) {}
RdmaPeer::~RdmaPeer() = default;
IoStatus RdmaPeer::send(const Digest&, const FrameHeader& header,
                        std::span<const std::byte> payload, Deadline,
                        const std::atomic_bool&) noexcept {
  fake.event(Event::send);
  fake.last_header = header;
  fake.sent_bytes = payload.size();
  return IoStatus::success;
}
ReceivedFrame RdmaPeer::receive(const Digest&, std::span<std::byte> payload,
                                Deadline, const std::atomic_bool&) noexcept {
  fake.event(Event::receive);
  fake.received_capacity = payload.size();
  if (fake.fail_receive) return {};
  auto header = fake.last_header;
  if (header.kind == MessageKind::hello) header.kind = MessageKind::ready;
  else if (header.kind == MessageKind::execute) header.kind = MessageKind::result;
  return {IoStatus::success, header,
          header.kind == MessageKind::result ? payload.size() : 0};
}
void RdmaPeer::close() noexcept { fake.closed = true; }
const char* RdmaPeer::device_name() const noexcept { return "fake"; }
std::uint8_t RdmaPeer::port_number() const noexcept { return 1; }
std::size_t RdmaPeer::registered_bytes() const noexcept { return 0; }
}  // namespace mirage::expert_transport

extern "C" {
CUresult cuInit(unsigned flags) {
  return flags == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
CUresult cuCtxGetCurrent(CUcontext* out) { *out = fake.context; return CUDA_SUCCESS; }
CUresult cuCtxGetDevice(CUdevice* out) { *out = 0; return CUDA_SUCCESS; }
CUresult cuDeviceGet(CUdevice* out, int ordinal) {
  *out = ordinal;
  return ordinal == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
CUresult cuDeviceGetAttribute(int* out, CUdevice_attribute attribute, CUdevice) {
  *out = attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? 12 :
      attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? 1 : 48;
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext* out, CUdevice) {
  *out = fake.context;
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice) { return CUDA_SUCCESS; }
CUresult cuCtxPushCurrent(CUcontext context) { fake.context = context; return CUDA_SUCCESS; }
CUresult cuCtxPopCurrent(CUcontext* out) { *out = fake.context; return CUDA_SUCCESS; }
CUresult cuStreamCreate(CUstream* out, unsigned) {
  *out = reinterpret_cast<CUstream>(kWarmStream);
  return CUDA_SUCCESS;
}
CUresult cuStreamSynchronize(CUstream) {
  fake.event(Event::synchronize);
  fake.launch_pending = false;
  return CUDA_SUCCESS;
}
CUresult cuStreamDestroy(CUstream) { return CUDA_SUCCESS; }
CUresult cuMemAlloc(CUdeviceptr* out, std::size_t) {
  *out = kWarmMemory + (++fake.allocations * 0x100000000ULL);
  return CUDA_SUCCESS;
}
CUresult cuMemFree(CUdeviceptr) { return CUDA_SUCCESS; }
CUresult cuMemHostAlloc(void** out, std::size_t bytes, unsigned) {
  *out = std::malloc(bytes);
  if (*out == nullptr) return CUDA_ERROR_OUT_OF_MEMORY;
  ++fake.host_allocations;
  return CUDA_SUCCESS;
}
CUresult cuMemFreeHost(void* pointer) {
  std::free(pointer);
  --fake.host_allocations;
  return CUDA_SUCCESS;
}
CUresult cuMemsetD8Async(CUdeviceptr, unsigned char, std::size_t, CUstream) {
  return CUDA_SUCCESS;
}
CUresult cuMemcpyDtoHAsync(void*, CUdeviceptr, std::size_t bytes, CUstream) {
  require(bytes == kInputBytes || bytes == kRank1OutputBytes,
          "unexpected D2H extent");
  fake.event(Event::d2h);
  return CUDA_SUCCESS;
}
CUresult cuMemcpyHtoDAsync(CUdeviceptr, const void*, std::size_t bytes, CUstream) {
  fake.event(Event::h2d);
  if (!fake.mutate_path.empty()) {
    const auto path = fake.mutate_path;
    fake.mutate_path.clear();
    require(::truncate(path.c_str(), 1) == 0,
            "cannot mutate Worker identity fixture");
  }
  require(bytes != 0, "zero H2D extent");
  return CUDA_SUCCESS;
}

cublasStatus_t cublasCreate(cublasHandle_t* out) {
  for (auto& handle : handles) {
    if (!handle.alive) {
      handle.alive = true;
      *out = &handle;
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasDestroy(cublasHandle_t handle) {
  handle->alive = false;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t mode) {
  return mode == CUBLAS_DEFAULT_MATH ? CUBLAS_STATUS_SUCCESS
                                    : CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasSetPointerMode(cublasHandle_t, cublasPointerMode_t mode) {
  return mode == CUBLAS_POINTER_MODE_HOST ? CUBLAS_STATUS_SUCCESS
                                         : CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t stream) {
  handle->stream = stream;
  if (stream == nullptr) handle->workspace = nullptr;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void* workspace,
                                  std::size_t bytes) {
  if (bytes != kWorkspaceBytes) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->workspace = workspace;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t ta,
                            cublasOperation_t tb, int m, int n, int k,
                            const void* alpha, const void*, cudaDataType at,
                            int lda, const void*, cudaDataType bt, int ldb,
                            const void* beta, void*, cudaDataType ct, int ldc,
                            cublasComputeType_t compute,
                            cublasGemmAlgo_t algorithm) {
  require(handle->workspace != nullptr && ta == CUBLAS_OP_T && tb == CUBLAS_OP_N &&
              at == CUDA_R_16BF && bt == CUDA_R_16BF && ct == CUDA_R_16BF &&
              compute == CUBLAS_COMPUTE_32F &&
              algorithm == CUBLAS_GEMM_DEFAULT_TENSOR_OP &&
              *static_cast<const float*>(alpha) == 1 &&
              *static_cast<const float*>(beta) == 0,
          "TP2 GemmEx provider contract differs");
  fake.m = m; fake.n = n; fake.k = k;
  fake.lda = lda; fake.ldb = ldb; fake.ldc = ldc;
  fake.event(Event::gemm);
  fake.launch_pending = true;
  return CUBLAS_STATUS_SUCCESS;
}
}  // extern "C"

int main() {
  descriptor_contract();
  launch_overlaps_remote_and_local_without_allocation();
  failed_join_quarantines_the_connection();
  worker_rejects_digest_and_file_identity_errors();
  require(fake.host_allocations == 0, "test observed leaked pinned memory");
  std::cout << "LM-head TP2 private contract tests passed\n";
}
