// Bounded O-projection TP2 decision probe. This is deliberately not a
// ModelRuntime/Plugin integration: it measures the existing authenticated
// RDMA host-staging path plus one frozen DeepGEMM cubin per node.
#include "peer_connection.hpp"
#include "rdma_peer.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace t = mirage::expert_transport;
namespace d = mirage::experiments::glm_moe_dsa::dual_node;

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t kRows = 6144, kShardRows = 3072, kColumns = 16384;
constexpr std::size_t kInputBytes = 16384 + 512;
constexpr std::size_t kOutputBytes = kRows * 2, kShardOutputBytes = kShardRows * 2;
constexpr std::size_t kWeightBytes = kRows * kColumns;
constexpr std::size_t kShardWeightBytes = kShardRows * kColumns;
constexpr std::size_t kScaleBytes = kRows * 32 * 4;
constexpr std::size_t kShardScaleBytes = kShardRows * 32 * 4;
constexpr std::size_t kWarmups = 100, kMeasured = 1000, kRounds = kWarmups + kMeasured;
constexpr std::string_view kFullSymbol =
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj16384ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_";
constexpr std::string_view kShardSymbol =
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj16384ELj128ELj128ELj1ELj64ELj16ELj128ELj128ELj128ELj0ELj9ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj64ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_";
const std::atomic_bool kNotCancelled{false};

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void cuda(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name{};
  (void)cuGetErrorName(status, &name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void io(t::IoStatus status, const char* message) {
  require(status == t::IoStatus::success, message);
}

t::Digest pattern(std::byte seed) {
  t::Digest result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = static_cast<std::byte>(std::to_integer<unsigned>(seed) + i);
  return result;
}
const t::Digest kKey = pattern(std::byte{0x31});
const t::Digest kDeployment = pattern(std::byte{0x51});
const t::Digest kConnection = pattern(std::byte{0x71});
constexpr t::FrameLimits kLimits{kInputBytes, 0, 1};

t::Deadline deadline() { return Clock::now() + std::chrono::seconds(5); }
t::FrameHeader control(t::MessageKind kind, std::uint64_t sequence) {
  return {kind, kDeployment, kConnection, sequence, 0, 0, 1, 0, 0, 0, 0,
          t::RemoteStatus::success};
}
t::FrameHeader request(std::uint64_t sequence, std::uint64_t position) {
  return {t::MessageKind::execute, kDeployment, kConnection, sequence, 1, position,
          1, 0, 0, 1, 0, t::RemoteStatus::success};
}
void exact(const t::ReceivedFrame& actual, const t::FrameHeader& expected,
           std::size_t payload_bytes) {
  if (actual.status == t::IoStatus::success && actual.header == expected &&
      actual.payload_bytes == payload_bytes) return;
  const auto& got = actual.header;
  std::cerr << "RDMA mismatch io=" << static_cast<unsigned>(actual.status)
            << " bytes=" << actual.payload_bytes << '/' << payload_bytes
            << " kind=" << static_cast<unsigned>(got.kind) << '/'
            << static_cast<unsigned>(expected.kind) << " seq=" << got.sequence
            << '/' << expected.sequence << " session=" << got.session_id << '/'
            << expected.session_id << " position=" << got.position << '/'
            << expected.position << " owner=" << got.owner << '/' << expected.owner
            << " node=" << got.node << '/' << expected.node << " domain="
            << got.domain << '/' << expected.domain << " tokens=" << got.tokens
            << '/' << expected.tokens << " routes=" << got.route_count << '/'
            << expected.route_count << " status=" << static_cast<unsigned>(got.status)
            << '/' << static_cast<unsigned>(expected.status) << '\n';
  throw std::runtime_error("RDMA response identity/status/length differs");
}

std::string file(const char* path, std::size_t bytes) {
  auto result = d::read_regular_file(path, bytes);
  require(result.size() == bytes, "probe artifact size differs");
  return result;
}

std::vector<std::byte> shard_scale(std::span<const std::byte> source,
                                   std::size_t first_row) {
  require(source.size() == kScaleBytes && first_row <= kRows - kShardRows,
          "invalid O-projection scale shard source");
  std::vector<std::byte> result(kShardScaleBytes);
  for (std::size_t column = 0; column < 32; ++column) {
    const auto source_offset = (column * kRows + first_row) * 4;
    const auto output_offset = column * kShardRows * 4;
    std::memcpy(result.data() + output_offset, source.data() + source_offset,
                kShardRows * 4);
  }
  return result;
}

bool encode(CUtensorMap& map, CUtensorMapDataType dtype, const void* pointer,
            cuuint64_t columns, cuuint64_t rows, cuuint64_t stride,
            cuuint32_t box_columns, cuuint32_t box_rows,
            CUtensorMapSwizzle swizzle) {
  const cuuint64_t shape[]{columns, rows}, strides[]{stride};
  const cuuint32_t box[]{box_columns, box_rows}, element_strides[]{1, 1};
  return cuTensorMapEncodeTiled(
             &map, dtype, 2, const_cast<void*>(pointer), shape, strides, box,
             element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

struct Projection {
  CUlibrary library{};
  CUfunction function{};
  CUdeviceptr weight{}, scale{}, input{}, output{};
  std::uint32_t rows{}, scale_stride_rows{}, block_rows{}, block_columns{};
  CUtensorMapSwizzle swizzle{};
  std::size_t dynamic_shared{};

  void load(const char* cubin, std::string_view symbol) {
    cuda(cuLibraryLoadFromFile(&library, cubin, nullptr, nullptr, 0, nullptr,
                               nullptr, 0),
         "load O-projection cubin");
    unsigned int count{};
    cuda(cuLibraryGetKernelCount(&count, library), "count O-projection kernels");
    require(count == 1, "O-projection cubin must contain one kernel");
    CUkernel kernel{};
    cuda(cuLibraryEnumerateKernels(&kernel, 1, library),
         "enumerate O-projection kernel");
    const char* actual_symbol{};
    cuda(cuKernelGetName(&actual_symbol, kernel), "name O-projection kernel");
    require(actual_symbol != nullptr && symbol == actual_symbol,
            "O-projection cubin symbol differs");
    cuda(cuKernelGetFunction(&function, kernel), "get O-projection function");
    cuda(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            static_cast<int>(dynamic_shared)),
         "prepare O-projection dynamic shared memory");
  }

  void launch(CUstream stream) const {
    alignas(128) CUtensorMap maps[5]{};
    require(encode(maps[0], CU_TENSOR_MAP_DATA_TYPE_UINT8,
                   reinterpret_cast<void*>(weight), kColumns, rows, kColumns,
                   block_columns, block_rows, swizzle) &&
                encode(maps[1], CU_TENSOR_MAP_DATA_TYPE_UINT8,
                       reinterpret_cast<void*>(input), kColumns, 1, kColumns,
                       block_columns, 16, swizzle) &&
                encode(maps[2], CU_TENSOR_MAP_DATA_TYPE_INT32,
                       reinterpret_cast<void*>(scale), rows, 32,
                       scale_stride_rows * 4,
                       block_rows, 1, CU_TENSOR_MAP_SWIZZLE_NONE) &&
                encode(maps[3], CU_TENSOR_MAP_DATA_TYPE_INT32,
                       reinterpret_cast<void*>(input + 16384), 4, 32, 16,
                       16, 1, CU_TENSOR_MAP_SWIZZLE_NONE) &&
                encode(maps[4], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                       reinterpret_cast<void*>(output), rows, rows, rows * 2,
                       16, block_rows, CU_TENSOR_MAP_SWIZZLE_NONE),
            "encode O-projection TMA maps");
    CUdeviceptr destination = output, unused{};
    std::uint32_t m = rows, n = 1, k = kColumns, stride_m = 1,
                  stride_n = rows, stride_batch = 0;
    void* arguments[]{&destination, &unused, &unused, &unused, &unused, &unused,
                      &unused, &m, &n, &k, &stride_m, &stride_n,
                      &stride_batch, &maps[0], &maps[1], &maps[2], &maps[3],
                      &maps[4]};
    const CUlaunchConfig config{48, 1, 1, 384, 1, 1,
                                static_cast<unsigned>(dynamic_shared), stream,
                                nullptr, 0};
    cuda(cuLaunchKernelEx(&config, function, arguments, nullptr),
         "launch O-projection kernel");
  }
};

std::uint64_t ns(Clock::time_point begin, Clock::time_point end) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}
struct Summary {
  std::uint64_t minimum{}, p50{}, p95{}, maximum{};
  long double mean{};
};
Summary summarize(std::vector<std::uint64_t> values) {
  require(values.size() == kMeasured, "timing sample count differs");
  long double sum{};
  for (auto value : values) sum += value;
  std::sort(values.begin(), values.end());
  return {values.front(), values[values.size() / 2],
          values[(95 * values.size() + 99) / 100 - 1], values.back(),
          sum / values.size()};
}
void emit_timing(const char* name, const Summary& value) {
  std::cout << '\"' << name << "_ns\":{\"mean\":" << value.mean
            << ",\"p50\":" << value.p50 << ",\"p95\":" << value.p95
            << ",\"min\":" << value.minimum << ",\"max\":" << value.maximum
            << '}';
}

struct Device {
  CUdevice device{};
  CUcontext context{};
  CUstream stream{};
  std::vector<CUdeviceptr> allocations;

  Device() {
    cuda(cuInit(0), "initialize CUDA");
    cuda(cuDeviceGet(&device, 0), "get CUDA device");
    int major{}, minor{}, sms{};
    cuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                              device), "read CUDA major");
    cuda(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                              device), "read CUDA minor");
    cuda(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                              device), "read CUDA SM count");
    require(major == 12 && minor == 1 && sms == 48,
            "TP probe requires one GB10 sm_121/48-SM device");
    cuda(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
    cuda(cuCtxPushCurrent(context), "push primary context");
    cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create CUDA stream");
  }
  CUdeviceptr allocate(std::size_t bytes) {
    CUdeviceptr result{};
    cuda(cuMemAlloc(&result, bytes), "allocate CUDA buffer");
    allocations.push_back(result);
    return result;
  }
  void close(std::span<Projection> kernels) {
    cuda(cuStreamSynchronize(stream), "drain CUDA stream");
    for (auto& kernel : kernels)
      if (kernel.library) cuda(cuLibraryUnload(kernel.library), "unload cubin");
    for (auto pointer : allocations) cuda(cuMemFree(pointer), "free CUDA buffer");
    if (stream) cuda(cuStreamDestroy(stream), "destroy CUDA stream");
    CUcontext popped{};
    cuda(cuCtxPopCurrent(&popped), "pop primary context");
    require(popped == context, "CUDA context stack changed");
    cuda(cuDevicePrimaryCtxRelease(device), "release primary context");
  }
};

void upload(CUdeviceptr destination, std::span<const std::byte> source) {
  cuda(cuMemcpyHtoD(destination, source.data(), source.size()), "upload probe artifact");
}
std::span<const std::byte> bytes(const std::string& value) {
  return {reinterpret_cast<const std::byte*>(value.data()), value.size()};
}

int worker(const char* local_ip, const char* peer_ip, std::uint16_t port,
           const char* shard_cubin, const char* weight_path,
           const char* scale_path) {
  auto weight = file(weight_path, kWeightBytes);
  auto scale = file(scale_path, kScaleBytes);
  auto packed_scale = shard_scale(bytes(scale), kShardRows);
  Device gpu;
  const auto d_input = gpu.allocate(kInputBytes);
  const auto d_weight = gpu.allocate(kShardWeightBytes);
  const auto d_scale = gpu.allocate(kShardScaleBytes);
  const auto d_output = gpu.allocate(kShardOutputBytes);
  upload(d_weight, bytes(weight).subspan(kShardWeightBytes, kShardWeightBytes));
  upload(d_scale, packed_scale);
  Projection shard{nullptr, nullptr, d_weight, d_scale, d_input, d_output,
                   kShardRows, kShardRows, 64, 128,
                   CU_TENSOR_MAP_SWIZZLE_128B, 95872};
  shard.load(shard_cubin, kShardSymbol);
  void* request_host{};
  void* response_host{};
  cuda(cuMemHostAlloc(&request_host, kInputBytes, 0), "allocate pinned request");
  cuda(cuMemHostAlloc(&response_host, kShardOutputBytes, 0), "allocate pinned response");
  t::RdmaPeer peer(true, local_ip, peer_ip, port, kLimits,
                   Clock::now() + std::chrono::seconds(60), kNotCancelled);
  auto received = peer.receive(kKey,
      {static_cast<std::byte*>(request_host), kInputBytes}, deadline(), kNotCancelled);
  exact(received, control(t::MessageKind::hello, 1), 0);
  auto ready = control(t::MessageKind::ready, 1);
  io(peer.send(kKey, ready, {}, deadline(), kNotCancelled), "send RDMA ready");
  std::vector<std::uint64_t> timings;
  timings.reserve(kMeasured);
  for (std::size_t round = 0; round < kRounds; ++round) {
    const auto expected = request(round + 2, round);
    received = peer.receive(kKey, {static_cast<std::byte*>(request_host), kInputBytes},
                            deadline(), kNotCancelled);
    exact(received, expected, kInputBytes);
    const auto begin = Clock::now();
    cuda(cuMemcpyHtoDAsync(d_input, request_host, kInputBytes, gpu.stream),
         "upload remote O input");
    shard.launch(gpu.stream);
    cuda(cuMemcpyDtoHAsync(response_host, d_output, kShardOutputBytes, gpu.stream),
         "read remote O result");
    cuda(cuStreamSynchronize(gpu.stream), "drain remote O result");
    auto response = expected;
    response.kind = t::MessageKind::result;
    io(peer.send(kKey, response,
                 {static_cast<const std::byte*>(response_host), kShardOutputBytes},
                 deadline(), kNotCancelled), "send remote O result");
    const auto end = Clock::now();
    if (round >= kWarmups) timings.push_back(ns(begin, end));
  }
  received = peer.receive(kKey, {static_cast<std::byte*>(request_host), kInputBytes},
                          deadline(), kNotCancelled);
  const auto close = control(t::MessageKind::close, kRounds + 2);
  exact(received, close, 0);
  io(peer.send(kKey, close, {}, deadline(), kNotCancelled), "send RDMA close");
  peer.close();
  const auto timing = summarize(std::move(timings));
  std::cout << std::fixed << std::setprecision(3)
            << "{\"kind\":\"attention-output-tp2-rdma-v1\",\"role\":\"worker\",";
  emit_timing("service", timing);
  std::cout << ",\"warmups\":" << kWarmups << ",\"measured\":" << kMeasured
            << ",\"request_bytes\":" << kInputBytes
            << ",\"response_bytes\":" << kShardOutputBytes
            << ",\"online_jit\":false,\"online_allocation\":false}\n";
  std::cout.flush();
  cuda(cuMemFreeHost(request_host), "free pinned request");
  cuda(cuMemFreeHost(response_host), "free pinned response");
  std::array kernels{shard};
  gpu.close(kernels);
  return 0;
}

int head(const char* local_ip, const char* peer_ip, std::uint16_t port,
         const char* shard_cubin, const char* full_cubin, const char* fp8_path,
         const char* input_scale_path, const char* weight_path,
         const char* scale_path, const char* oracle_path) {
  auto fp8 = file(fp8_path, 16384);
  auto input_scale = file(input_scale_path, 512);
  auto weight = file(weight_path, kWeightBytes);
  auto scale = file(scale_path, kScaleBytes);
  auto oracle = file(oracle_path, kOutputBytes);
  std::array<std::byte, kInputBytes> input{};
  std::memcpy(input.data(), fp8.data(), fp8.size());
  std::memcpy(input.data() + fp8.size(), input_scale.data(), input_scale.size());
  Device gpu;
  const auto d_input = gpu.allocate(kInputBytes);
  const auto d_weight = gpu.allocate(kWeightBytes);
  const auto d_full_scale = gpu.allocate(kScaleBytes);
  const auto d_full_output = gpu.allocate(kOutputBytes);
  const auto d_tp_output = gpu.allocate(kOutputBytes);
  upload(d_input, input);
  upload(d_weight, bytes(weight));
  upload(d_full_scale, bytes(scale));
  Projection full{nullptr, nullptr, d_weight, d_full_scale, d_input, d_full_output,
                  kRows, kRows, 128, 64, CU_TENSOR_MAP_SWIZZLE_64B, 98816};
  // Rank 0 can consume its row interval directly from the verified full
  // column-major scale matrix; only a remote rank needs an offline repack.
  Projection shard{nullptr, nullptr, d_weight, d_full_scale, d_input, d_tp_output,
                   kShardRows, kRows, 64, 128,
                   CU_TENSOR_MAP_SWIZZLE_128B, 95872};
  full.load(full_cubin, kFullSymbol);
  shard.load(shard_cubin, kShardSymbol);
  void* request_host{};
  void* response_host{};
  cuda(cuMemHostAlloc(&request_host, kInputBytes, 0), "allocate pinned request");
  cuda(cuMemHostAlloc(&response_host, kShardOutputBytes, 0), "allocate pinned response");
  t::RdmaPeer peer(false, local_ip, peer_ip, port, kLimits,
                   Clock::now() + std::chrono::seconds(60), kNotCancelled);
  const auto hello = control(t::MessageKind::hello, 1);
  io(peer.send(kKey, hello, {}, deadline(), kNotCancelled), "send RDMA hello");
  auto received = peer.receive(kKey, {static_cast<std::byte*>(response_host), kShardOutputBytes},
                               deadline(), kNotCancelled);
  exact(received, control(t::MessageKind::ready, 1), 0);

  std::vector<std::uint64_t> full_timings;
  full_timings.reserve(kMeasured);
  for (std::size_t round = 0; round < kRounds; ++round) {
    const auto begin = Clock::now();
    full.launch(gpu.stream);
    cuda(cuStreamSynchronize(gpu.stream), "drain full O projection");
    const auto end = Clock::now();
    if (round >= kWarmups) full_timings.push_back(ns(begin, end));
  }
  std::vector<std::byte> actual(kOutputBytes);
  cuda(cuMemcpyDtoH(actual.data(), d_full_output, actual.size()), "read full O result");
  require(std::memcmp(actual.data(), oracle.data(), actual.size()) == 0,
          "full O result differs from frozen Oracle");

  std::vector<std::uint64_t> tp_timings;
  tp_timings.reserve(kMeasured);
  for (std::size_t round = 0; round < kRounds; ++round) {
    const auto expected = request(round + 2, round);
    const auto begin = Clock::now();
    cuda(cuMemcpyDtoHAsync(request_host, d_input, kInputBytes, gpu.stream),
         "stage O input for RDMA");
    cuda(cuStreamSynchronize(gpu.stream), "retire O input staging");
    shard.launch(gpu.stream);
    io(peer.send(kKey, expected,
                 {static_cast<const std::byte*>(request_host), kInputBytes},
                 deadline(), kNotCancelled), "send remote O request");
    received = peer.receive(kKey,
        {static_cast<std::byte*>(response_host), kShardOutputBytes},
        deadline(), kNotCancelled);
    auto response = expected;
    response.kind = t::MessageKind::result;
    exact(received, response, kShardOutputBytes);
    cuda(cuMemcpyHtoDAsync(d_tp_output + kShardOutputBytes, response_host,
                           kShardOutputBytes, gpu.stream),
         "join remote O result");
    cuda(cuStreamSynchronize(gpu.stream), "retire local/remote O results");
    const auto end = Clock::now();
    if (round >= kWarmups) tp_timings.push_back(ns(begin, end));
  }
  cuda(cuMemcpyDtoH(actual.data(), d_tp_output, actual.size()), "read TP2 O result");
  require(std::memcmp(actual.data(), oracle.data(), actual.size()) == 0,
          "TP2 concatenation differs from frozen Oracle");
  const auto close = control(t::MessageKind::close, kRounds + 2);
  io(peer.send(kKey, close, {}, deadline(), kNotCancelled), "send RDMA close");
  received = peer.receive(kKey, {static_cast<std::byte*>(response_host), kShardOutputBytes},
                          deadline(), kNotCancelled);
  exact(received, close, 0);
  peer.close();

  const auto full_summary = summarize(std::move(full_timings));
  const auto tp_summary = summarize(std::move(tp_timings));
  std::cout << std::fixed << std::setprecision(3)
            << "{\"kind\":\"attention-output-tp2-rdma-v1\",\"role\":\"head\",";
  emit_timing("full", full_summary);
  std::cout << ',';
  emit_timing("tp2_end_to_end", tp_summary);
  std::cout << ",\"p50_speedup\":"
            << static_cast<long double>(full_summary.p50) / tp_summary.p50
            << ",\"p95_speedup\":"
            << static_cast<long double>(full_summary.p95) / tp_summary.p95
            << ",\"bit_exact\":true,\"warmups\":" << kWarmups
            << ",\"measured\":" << kMeasured
            << ",\"request_bytes\":" << kInputBytes
            << ",\"response_bytes\":" << kShardOutputBytes
            << ",\"input_transport\":\"prequantized-fp8-plus-complete-scale\""
               ",\"online_jit\":false,\"online_allocation\":false}\n";
  std::cout.flush();
  cuda(cuMemFreeHost(request_host), "free pinned request");
  cuda(cuMemFreeHost(response_host), "free pinned response");
  std::array kernels{full, shard};
  gpu.close(kernels);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 2, "usage: attention_output_tp_probe head|worker ...");
    const std::string_view role(argv[1]);
    require(role == "head" || role == "worker", "role must be head or worker");
    const auto port_value = role == "head" ? (argc == 12 ? std::stoul(argv[4]) : 0)
                                             : (argc == 8 ? std::stoul(argv[4]) : 0);
    require(port_value >= 1024 && port_value <= 65535, "invalid argument count or port");
    if (role == "worker")
      return worker(argv[2], argv[3], static_cast<std::uint16_t>(port_value), argv[5],
                    argv[6], argv[7]);
    return head(argv[2], argv[3], static_cast<std::uint16_t>(port_value), argv[5],
                argv[6], argv[7], argv[8], argv[9], argv[10], argv[11]);
  } catch (const std::exception& error) {
    std::cerr << "attention-output TP2 probe failed: " << error.what() << '\n' << std::flush;
    std::_Exit(1);
  }
}
