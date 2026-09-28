// Private GLM grouped-Expert correctness/performance gate. This executable is
// deliberately outside Generic ModelRuntime until the native path proves a win.
#include "fixed_routed_expert_contract.hpp"
#include "glm_indirect_artifacts.hpp"
#include "mirage/backends/deepgemm_aot/routed/driver_routed_bundle.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_contract.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_executor.hpp"
#include "sha256.hpp"

#include <cuda.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace d = mirage::backends::deepgemm_aot::routed;
namespace i = mirage::backends::deepgemm_aot::routed::indirect;
namespace e = mirage::backends::deepgemm_aot::routed::indirect::embedded;
namespace g = mirage::experiments::glm_moe_dsa;
using Json = nlohmann::json;

namespace {
using Bytes = std::vector<std::byte>;
constexpr std::size_t block_bytes = 38'043'648;
constexpr std::size_t hidden_bytes = 12'288;
constexpr std::size_t row_elements = 6'144;
constexpr std::size_t row_bytes = hidden_bytes;
constexpr std::size_t route_count = 8;
constexpr std::size_t grouped_route_bytes = i::Workspace::rows * row_bytes;
constexpr auto direct_layout = d::RoutedM1WorkspaceLayout::frozen();
constexpr const char* capture_sha =
    "fb7d3789ce6fe7f34ac090f3cea987e2c5102a2c47be809c7f5445094f2468be";

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error(message);
}
void require(bool value, const std::string& message) {
  if (!value) fail(message);
}
void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* name{};
  static_cast<void>(cuGetErrorName(result, &name));
  fail(std::string(operation) + ": " + (name == nullptr ? "CUDA error" : name));
}
void success(mirage::KernelStatusV1 status, const char* operation) {
  require(status == mirage::KernelStatusV1::success, operation);
}
std::string sha(std::span<const std::byte> bytes) {
  return mirage::detail::sha256_hex(bytes);
}

Bytes read_regular(const std::filesystem::path& path, std::size_t maximum) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
  require(fd >= 0, "cannot open regular artifact: " + path.string());
  struct Close final {
    int fd;
    ~Close() { static_cast<void>(::close(fd)); }
  } close{fd};
  struct stat before{}, after{};
  require(::fstat(fd, &before) == 0 && S_ISREG(before.st_mode) && before.st_size >= 0 &&
              static_cast<std::uint64_t>(before.st_size) <= maximum,
          "artifact is not a bounded regular file: " + path.string());
  Bytes result(static_cast<std::size_t>(before.st_size));
  std::size_t offset{};
  while (offset < result.size()) {
    const auto count = ::pread(fd, result.data() + offset, result.size() - offset,
                               static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    require(count > 0, "short artifact read: " + path.string());
    offset += static_cast<std::size_t>(count);
  }
  require(::fstat(fd, &after) == 0 && before.st_dev == after.st_dev &&
              before.st_ino == after.st_ino && before.st_size == after.st_size &&
              before.st_mtim.tv_sec == after.st_mtim.tv_sec &&
              before.st_mtim.tv_nsec == after.st_mtim.tv_nsec &&
              before.st_ctim.tv_sec == after.st_ctim.tv_sec &&
              before.st_ctim.tv_nsec == after.st_ctim.tv_nsec,
          "artifact changed during read: " + path.string());
  return result;
}

struct Capture final {
  std::filesystem::path root;
  Json receipt;
  std::map<std::string, std::pair<std::size_t, std::string>> artifacts;

  explicit Capture(std::filesystem::path value) : root(std::move(value)) {
    const auto raw = read_regular(root / "capture.json", 2 * 1024 * 1024);
    require(sha(raw) == capture_sha, "grouped capture identity differs");
    receipt = Json::parse(reinterpret_cast<const char*>(raw.data()),
                          reinterpret_cast<const char*>(raw.data() + raw.size()));
    require(receipt.at("schema_version") == 1 && receipt.at("status") == "pass" &&
                receipt.at("kind") == "glm53-routed-grouped-reference-capture" &&
                receipt.at("geometry").at("m_sum") == i::Workspace::rows &&
                receipt.at("geometry").at("active_experts") == route_count,
            "grouped capture contract differs");
    for (const auto& row : receipt.at("artifacts")) {
      const auto name = row.at("file").get<std::string>();
      require(std::filesystem::path(name).filename() == name &&
                  artifacts.emplace(name, std::pair{row.at("bytes").get<std::size_t>(),
                                                    row.at("sha256").get<std::string>()}).second,
              "capture artifact name is unsafe or repeated");
    }
    require(artifacts.size() == 9, "grouped capture artifact set differs");
  }

  Bytes read(const std::string& name) const {
    const auto found = artifacts.find(name);
    require(found != artifacts.end(), "missing capture artifact: " + name);
    auto result = read_regular(root / name, found->second.first);
    require(result.size() == found->second.first && sha(result) == found->second.second,
            "capture artifact changed: " + name);
    return result;
  }
};

struct Pack final {
  int fd{-1};
  struct stat identity{};
  explicit Pack(const g::PackageSelection& selection) {
    fd = ::open(selection.pack_path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
    require(fd >= 0 && ::fstat(fd, &identity) == 0 && S_ISREG(identity.st_mode) &&
                identity.st_size == static_cast<off_t>(selection.pack_bytes),
            "cannot retain verified Expert pack");
  }
  ~Pack() { if (fd >= 0) static_cast<void>(::close(fd)); }
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;

  Bytes read(const g::SelectedRouteBlock& block) const {
    require(block.block_bytes == block_bytes &&
                block.pack_offset <= static_cast<std::uint64_t>(identity.st_size) &&
                block.block_bytes <= static_cast<std::uint64_t>(identity.st_size) - block.pack_offset,
            "Expert Block range differs");
    Bytes result(block.block_bytes);
    std::size_t offset{};
    while (offset < result.size()) {
      const auto count = ::pread(fd, result.data() + offset, result.size() - offset,
                                 static_cast<off_t>(block.pack_offset + offset));
      if (count < 0 && errno == EINTR) continue;
      require(count > 0, "short Expert Block read");
      offset += static_cast<std::size_t>(count);
    }
    require(sha(result) == block.block_sha256, "Expert Block changed after Package verification");
    return result;
  }
  void stable() const {
    struct stat after{};
    require(::fstat(fd, &after) == 0 && identity.st_dev == after.st_dev &&
                identity.st_ino == after.st_ino && identity.st_size == after.st_size &&
                identity.st_mtim.tv_sec == after.st_mtim.tv_sec &&
                identity.st_mtim.tv_nsec == after.st_mtim.tv_nsec &&
                identity.st_ctim.tv_sec == after.st_ctim.tv_sec &&
                identity.st_ctim.tv_nsec == after.st_ctim.tv_nsec,
            "Expert pack changed while materializing Blocks");
  }
};

struct Context final {
  CUdevice device{};
  CUcontext value{};
  Context() {
    check(cuInit(0), "cuInit");
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&value, device), "cuDevicePrimaryCtxRetain");
    check(cuCtxSetCurrent(value), "cuCtxSetCurrent");
    int major{}, minor{}, sms{};
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
          "read compute major");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
          "read compute minor");
    check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device),
          "read SM count");
    require(major == 12 && minor == 1 && sms == 48, "grouped gate requires GB10/sm_121");
  }
  ~Context() {
    if (cuCtxSynchronize() != CUDA_SUCCESS || cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS)
      std::terminate();
  }
};

struct Buffer final {
  CUdeviceptr pointer{};
  std::size_t bytes{};
  explicit Buffer(std::size_t count) : bytes(count) { check(cuMemAlloc(&pointer, bytes), "cuMemAlloc"); }
  ~Buffer() { if (pointer != 0 && cuMemFree(pointer) != CUDA_SUCCESS) std::terminate(); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
struct Stream final {
  CUstream value{};
  Stream() { check(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "cuStreamCreate"); }
  ~Stream() {
    if (cuStreamSynchronize(value) != CUDA_SUCCESS || cuStreamDestroy(value) != CUDA_SUCCESS)
      std::terminate();
  }
};
struct Events final {
  CUevent begin{}, end{};
  Events() {
    check(cuEventCreate(&begin, CU_EVENT_DEFAULT), "cuEventCreate(begin)");
    check(cuEventCreate(&end, CU_EVENT_DEFAULT), "cuEventCreate(end)");
  }
  ~Events() {
    if (cuEventDestroy(end) != CUDA_SUCCESS || cuEventDestroy(begin) != CUDA_SUCCESS)
      std::terminate();
  }
};

bool encode(CUtensorMap& map, const i::TmaRecipe& recipe, CUdeviceptr pointer,
            CUtensorMapDataType type) {
  const cuuint64_t dimensions[]{recipe.dimensions[0], recipe.dimensions[1]};
  const cuuint64_t strides[]{recipe.outer_stride_bytes};
  const cuuint32_t box[]{recipe.box[0], recipe.box[1]}, element_strides[]{1, 1};
  return cuTensorMapEncodeTiled(
             &map, type, 2, reinterpret_cast<void*>(pointer), dimensions, strides, box,
             element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
             recipe.swizzle_bytes == 128 ? CU_TENSOR_MAP_SWIZZLE_128B
                                         : CU_TENSOR_MAP_SWIZZLE_NONE,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

struct alignas(128) BlockMaps final {
  CUtensorMap weight[route_count];
  CUtensorMap scale[route_count];
};
static_assert(sizeof(BlockMaps) == 2'048 && offsetof(BlockMaps, scale) == 1'024);

struct Prepared final {
  CUtensorMap common[2][3]{};
  BlockMaps blocks[2]{};
  unsigned active{};
};

class Candidate final {
 public:
  Candidate() {
    const void* images[]{e::w13_cubin, e::w2_cubin, e::glue_cubin};
    const i::GemmArtifact* projections[]{&e::w13, &e::w2};
    for (unsigned index = 0; index < 3; ++index)
      check(cuModuleLoadData(&modules_[index], images[index]), "cuModuleLoadData(grouped)");
    for (unsigned index = 0; index < 2; ++index) {
      check(cuModuleGetFunction(&gemm_[index], modules_[index], projections[index]->entry),
            "cuModuleGetFunction(grouped GEMM)");
      check(cuFuncLoad(gemm_[index]), "cuFuncLoad(grouped GEMM)");
      check(cuFuncSetAttribute(gemm_[index], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                               static_cast<int>(projections[index]->smem_bytes)),
            "cuFuncSetAttribute(grouped GEMM)");
    }
    const char* names[]{e::quantize_entry, e::swiglu_entry, e::reduce_entry};
    for (unsigned index = 0; index < 3; ++index) {
      check(cuModuleGetFunction(&glue_[index], modules_[2], names[index]),
            "cuModuleGetFunction(grouped glue)");
      check(cuFuncLoad(glue_[index]), "cuFuncLoad(grouped glue)");
    }
  }
  ~Candidate() {
    for (std::size_t index = 3; index-- > 0;)
      if (modules_[index] != nullptr && cuModuleUnload(modules_[index]) != CUDA_SUCCESS)
        std::terminate();
  }
  Candidate(const Candidate&) = delete;
  Candidate& operator=(const Candidate&) = delete;

  Prepared prepare(std::span<const CUdeviceptr> blocks, CUdeviceptr workspace,
                   CUdeviceptr route_rows) const {
    require(!blocks.empty() && blocks.size() <= route_count && workspace % 256 == 0,
            "invalid grouped preparation");
    Prepared result{};
    result.active = static_cast<unsigned>(blocks.size());
    const i::GemmArtifact* projections[]{&e::w13, &e::w2};
    const CUdeviceptr shared[2][3]{
        {workspace + i::Workspace::a1, workspace + i::Workspace::sf1,
         workspace + i::Workspace::gate_up},
        {workspace + i::Workspace::a2, workspace + i::Workspace::sf2, route_rows}};
    constexpr unsigned recipe_index[]{0, 2, 4};
    constexpr CUtensorMapDataType types[]{CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                          CU_TENSOR_MAP_DATA_TYPE_INT32,
                                          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16};
    constexpr std::size_t weight_offsets[]{0, 25'362'432};
    constexpr std::size_t scale_offsets[]{25'165'824, 37'945'344};
    for (unsigned projection = 0; projection < 2; ++projection) {
      for (unsigned item = 0; item < 3; ++item) {
        auto recipe = projections[projection]->tma[recipe_index[item]];
        if (item == 1) {
          recipe.dimensions[0] = i::Workspace::rows;
          recipe.outer_stride_bytes = i::Workspace::rows * sizeof(std::uint32_t);
        } else {
          recipe.dimensions[1] = i::Workspace::rows;
        }
        require(encode(result.common[projection][item], recipe, shared[projection][item], types[item]),
                "cannot encode grouped common TMA map");
      }
      for (unsigned ordinal = 0; ordinal < result.active; ++ordinal) {
        require(encode(result.blocks[projection].weight[ordinal], projections[projection]->tma[1],
                       blocks[ordinal] + weight_offsets[projection], CU_TENSOR_MAP_DATA_TYPE_UINT8) &&
                    encode(result.blocks[projection].scale[ordinal], projections[projection]->tma[3],
                           blocks[ordinal] + scale_offsets[projection], CU_TENSOR_MAP_DATA_TYPE_INT32),
                "cannot encode grouped Expert TMA map");
      }
      for (unsigned ordinal = result.active; ordinal < route_count; ++ordinal) {
        result.blocks[projection].weight[ordinal] = result.blocks[projection].weight[0];
        result.blocks[projection].scale[ordinal] = result.blocks[projection].scale[0];
      }
    }
    return result;
  }

  void launch_rows(const Prepared& maps, CUdeviceptr hidden, CUdeviceptr workspace,
                   CUdeviceptr route_rows, CUstream stream) const {
    check(cuMemsetD8Async(workspace, 0, i::Workspace::bytes, stream), "clear grouped workspace");
    CUdeviceptr a1 = workspace + i::Workspace::a1;
    CUdeviceptr sf1 = workspace + i::Workspace::sf1;
    CUdeviceptr indices = workspace + i::Workspace::indices;
    CUdeviceptr gate = workspace + i::Workspace::gate_up;
    CUdeviceptr a2 = workspace + i::Workspace::a2;
    CUdeviceptr sf2 = workspace + i::Workspace::sf2;
    unsigned rows = i::Workspace::rows, active = maps.active;
    void* quantize[]{&hidden, &a1, &sf1, &indices, &rows, &active};
    check(cuLaunchKernel(glue_[0], 3, active, 1, 256, 1, 1, 0, stream, quantize, nullptr),
          "launch grouped quantize");
    launch_gemm(0, maps, gate, indices, stream);
    void* swiglu[]{&gate, &a2, &sf2, &rows, &active};
    check(cuLaunchKernel(glue_[1], 2, active, 1, 128, 1, 1, 0, stream, swiglu, nullptr),
          "launch grouped SwiGLU");
    launch_gemm(1, maps, route_rows, indices, stream);
  }

  void reduce(CUdeviceptr route_rows, CUdeviceptr weights, CUdeviceptr output,
              unsigned active, CUstream stream) const {
    unsigned stride = i::Workspace::local_rows * row_elements;
    void* arguments[]{&route_rows, &weights, &output, &active, &stride};
    check(cuLaunchKernel(glue_[2], 8, 1, 1, 256, 1, 1, 0, stream, arguments, nullptr),
          "launch grouped reduction");
  }

 private:
  void launch_gemm(unsigned projection, const Prepared& maps, CUdeviceptr output,
                   CUdeviceptr indices, CUstream stream) const {
    const i::GemmArtifact* artifacts[]{&e::w13, &e::w2};
    const auto& artifact = *artifacts[projection];
    CUdeviceptr unused{};
    unsigned m = maps.active * i::Workspace::local_rows;
    unsigned n = artifact.n, k = artifact.k, stride = n, zero{};
    void* arguments[]{&output, &unused, &unused, &unused, &indices, &unused, &unused,
                      &m, &n, &k, &stride, &zero, &zero,
                      const_cast<CUtensorMap*>(&maps.common[projection][0]),
                      const_cast<BlockMaps*>(&maps.blocks[projection]),
                      const_cast<CUtensorMap*>(&maps.common[projection][1]),
                      const_cast<CUtensorMap*>(&maps.common[projection][2])};
    check(cuLaunchKernel(gemm_[projection], 48, 1, 1, 384, 1, 1,
                         artifact.smem_bytes, stream, arguments, nullptr),
          "launch grouped GEMM");
  }

  CUmodule modules_[3]{};
  CUfunction gemm_[2]{}, glue_[3]{};
};

Bytes device_bytes(CUdeviceptr pointer, std::size_t bytes) {
  Bytes result(bytes);
  check(cuMemcpyDtoH(result.data(), pointer, bytes), "cuMemcpyDtoH");
  return result;
}
void exact(std::span<const std::byte> actual, std::span<const std::byte> expected,
           const std::string& label) {
  require(actual.size() == expected.size() &&
              std::equal(actual.begin(), actual.end(), expected.begin()),
          label + " differs (actual=" + sha(actual) + ", expected=" + sha(expected) + ")");
}
std::uint32_t packed_scale(const std::byte* values) {
  std::uint32_t result{};
  for (unsigned item = 0; item < 4; ++item) {
    std::uint32_t bits{};
    std::memcpy(&bits, values + item * sizeof(float), sizeof(bits));
    require((bits & 0x807fffffU) == 0 && ((bits >> 23U) & 255U) != 255U,
            "reference input scale is not a positive finite power of two");
    result |= ((bits >> 23U) & 255U) << (item * 8U);
  }
  return result;
}

struct Samples final {
  std::vector<double> cuda_ms;
  std::vector<double> wall_ms;
};
template <class Submit>
Samples benchmark(CUstream stream, Submit&& submit) {
  Events events;
  Samples result;
  for (unsigned iteration = 0; iteration < 110; ++iteration) {
    const auto wall_start = std::chrono::steady_clock::now();
    check(cuEventRecord(events.begin, stream), "record timing begin");
    submit();
    check(cuEventRecord(events.end, stream), "record timing end");
    check(cuEventSynchronize(events.end), "synchronize timing end");
    float elapsed{};
    check(cuEventElapsedTime(&elapsed, events.begin, events.end), "read CUDA elapsed time");
    const auto wall = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_start).count();
    if (iteration >= 10) {
      result.cuda_ms.push_back(elapsed);
      result.wall_ms.push_back(wall);
    }
  }
  return result;
}
Json statistics(std::vector<double> values) {
  require(values.size() == 100, "timing sample count differs");
  std::sort(values.begin(), values.end());
  double sum{};
  for (const auto value : values) sum += value;
  return {{"samples", values.size()}, {"p50", (values[49] + values[50]) / 2.0},
          {"p95", values[94]}, {"mean", sum / values.size()}};
}

Json execute(const std::filesystem::path& package_root,
             const std::filesystem::path& direct_bundle,
             const std::filesystem::path& capture_root) {
  const Capture capture(capture_root);
  const g::SelectionRequest request{3, {0, 1, 2, 3, 4, 5, 6, 7}, std::nullopt};
  const auto selection = g::load_and_select_package(package_root, request);
  g::verify_pack_integrity(selection);
  require(selection.gate == g::EvidenceGate::bounded_eight_distinct_experts &&
              selection.distinct_block_count == route_count &&
              capture.receipt.at("package").at("index_sha256") == selection.package_index_sha256 &&
              capture.receipt.at("package").at("pack_sha256") == selection.pack_sha256,
          "candidate Package differs from grouped reference");
  const auto fixed = g::make_fixed_input(request);
  const auto expected_hidden = capture.read("grouped-input.bf16.raw");
  exact(std::as_bytes(std::span(fixed.hidden_bf16)), expected_hidden, "fixed hidden");

  Pack pack(selection);
  std::array<Bytes, route_count> host_blocks;
  for (unsigned ordinal = 0; ordinal < route_count; ++ordinal)
    host_blocks[ordinal] = pack.read(selection.routes[ordinal]);
  pack.stable();

  Context context;
  Buffer arena(route_count * block_bytes + 4'095), hidden(hidden_bytes), weights(32),
      grouped_workspace(i::Workspace::bytes), grouped_rows(grouped_route_bytes),
      grouped_output(hidden_bytes), direct_workspace(direct_layout.bytes), direct_output(hidden_bytes);
  Stream stream;
  const CUdeviceptr block_base = (arena.pointer + 4'095) & ~CUdeviceptr{4'095};
  std::array<CUdeviceptr, route_count> blocks{};
  std::array<mirage::RoutedExpertBindingV1, route_count> bindings{};
  std::array<std::uint32_t, route_count> ordinals{};
  for (unsigned ordinal = 0; ordinal < route_count; ++ordinal) {
    blocks[ordinal] = block_base + ordinal * block_bytes;
    ordinals[ordinal] = ordinal;
    bindings[ordinal] = {3, ordinal, ordinal, ordinal + 1, reinterpret_cast<void*>(blocks[ordinal]),
                         block_bytes};
    check(cuMemcpyHtoD(blocks[ordinal], host_blocks[ordinal].data(), block_bytes),
          "upload Expert Block");
  }
  check(cuMemcpyHtoD(hidden.pointer, fixed.hidden_bf16.data(), hidden_bytes), "upload hidden");
  check(cuMemcpyHtoD(weights.pointer, fixed.route_weights.data(), 32), "upload weights");
  check(cuCtxSynchronize(), "finish immutable uploads");

  Candidate candidate;
  auto direct = d::DriverRoutedM1Bundle::activate(direct_bundle);
  const g::FixedDescriptorBundle descriptor(3);
  require(direct->receipt().oracle.package_index_sha256 == selection.package_index_sha256 &&
              direct->receipt().oracle.pack_sha256 == selection.pack_sha256,
          "direct control bundle differs from Package");

  const auto expected_input = capture.read("grouped-input.fp8.raw");
  const auto expected_input_scale = capture.read("grouped-input-scale.i32.raw");
  const auto expected_gate = capture.read("grouped-gate-up.bf16.raw");
  const auto expected_activation = capture.read("grouped-activation.fp8.raw");
  const auto expected_activation_scale = capture.read("grouped-activation-scale.i32.raw");
  const auto expected_indices = capture.read("grouped-indices.i32.raw");
  const auto expected_rows = capture.read("grouped-route-outputs.bf16.raw");
  const auto expected_output = capture.read("grouped-output.bf16.raw");

  check(cuMemsetD8Async(grouped_rows.pointer, 0, grouped_rows.bytes, stream.value),
        "clear audit rows");
  const auto audit = candidate.prepare(blocks, grouped_workspace.pointer, grouped_rows.pointer);
  candidate.launch_rows(audit, hidden.pointer, grouped_workspace.pointer, grouped_rows.pointer, stream.value);
  candidate.reduce(grouped_rows.pointer, weights.pointer, grouped_output.pointer, route_count, stream.value);
  check(cuStreamSynchronize(stream.value), "finish grouped numerical audit");
  const auto workspace = device_bytes(grouped_workspace.pointer, grouped_workspace.bytes);
  const auto route_rows = device_bytes(grouped_rows.pointer, grouped_rows.bytes);
  const auto output = device_bytes(grouped_output.pointer, grouped_output.bytes);

  for (unsigned ordinal = 0; ordinal < route_count; ++ordinal) {
    const auto row = ordinal * i::Workspace::local_rows;
    exact(std::span(workspace).subspan(i::Workspace::a1 + row * 6'144, 6'144),
          std::span(expected_input).subspan(ordinal * 6'144, 6'144),
          "grouped input FP8 route " + std::to_string(ordinal));
    exact(std::span(workspace).subspan(i::Workspace::gate_up + row * 8'192, 8'192),
          std::span(expected_gate).subspan(ordinal * 8'192, 8'192),
          "grouped gate/up route " + std::to_string(ordinal));
    exact(std::span(workspace).subspan(i::Workspace::a2 + row * 2'048, 2'048),
          std::span(expected_activation).subspan(ordinal * 2'048, 2'048),
          "grouped activation route " + std::to_string(ordinal));
    for (unsigned pack_index = 0; pack_index < 12; ++pack_index) {
      std::uint32_t actual{};
      std::memcpy(&actual, workspace.data() + i::Workspace::sf1 +
                               (pack_index * i::Workspace::rows + row) * 4, 4);
      require(actual == packed_scale(expected_input_scale.data() + ordinal * 192 + pack_index * 16),
              "grouped input scale differs");
    }
    for (unsigned pack_index = 0; pack_index < 4; ++pack_index)
      exact(std::span(workspace).subspan(i::Workspace::sf2 +
                                            (pack_index * i::Workspace::rows + row) * 4, 4),
            std::span(expected_activation_scale).subspan(ordinal * 16 + pack_index * 4, 4),
            "grouped activation scale route " + std::to_string(ordinal));
    exact(std::span(route_rows).subspan(row * row_bytes, row_bytes),
          std::span(expected_rows).subspan(ordinal * row_bytes, row_bytes),
          "grouped route output " + std::to_string(ordinal));
  }
  exact(std::span(workspace).subspan(i::Workspace::indices, expected_indices.size()),
        expected_indices, "complete grouped indices");
  exact(output, expected_output, "grouped final output");
  for (unsigned row = 0; row < i::Workspace::rows; ++row) {
    const bool active = row % i::Workspace::local_rows == 0;
    for (unsigned pack_index = 0; pack_index < 12; ++pack_index) {
      std::uint32_t actual{};
      std::memcpy(&actual, workspace.data() + i::Workspace::sf1 +
                               (pack_index * i::Workspace::rows + row) * 4, 4);
      require(active || actual == 0, "inactive grouped input scale is nonzero");
    }
    if (!active) for (unsigned pack_index = 0; pack_index < 4; ++pack_index) {
      std::uint32_t actual{};
      std::memcpy(&actual, workspace.data() + i::Workspace::sf2 +
                               (pack_index * i::Workspace::rows + row) * 4, 4);
      require(actual == 0, "inactive grouped activation scale is nonzero");
    }
  }

  check(cuMemsetD8Async(direct_workspace.pointer, 0, direct_workspace.bytes, stream.value),
        "clear direct workspace");
  success(d::launch_routed_m1_subset(*direct, {&descriptor.node(), &descriptor.domain(),
      bindings.data(), ordinals.data(), route_count, reinterpret_cast<void*>(hidden.pointer),
      hidden.bytes, reinterpret_cast<void*>(direct_workspace.pointer), direct_workspace.bytes,
      stream.value}), "launch direct control rows");
  success(direct->weighted_reduce({direct_workspace.pointer + direct_layout.route_outputs_bf16.offset,
      direct_layout.route_outputs_bf16.bytes, weights.pointer, weights.bytes, direct_output.pointer,
      direct_output.bytes, stream.value}), "launch direct control reduction");
  check(cuStreamSynchronize(stream.value), "finish direct numerical control");
  exact(device_bytes(direct_workspace.pointer + direct_layout.route_outputs_bf16.offset,
                     direct_layout.route_outputs_bf16.bytes), expected_rows,
        "direct route outputs");
  exact(device_bytes(direct_output.pointer, direct_output.bytes), expected_output,
        "direct final output");

  Json cases = Json::array();
  for (const unsigned count : {1U, 2U, 4U, 6U, 8U}) {
    const auto grouped = candidate.prepare(std::span(blocks).first(count),
                                           grouped_workspace.pointer, grouped_workspace.pointer);
    const auto candidate_samples = benchmark(stream.value, [&] {
      candidate.launch_rows(grouped, hidden.pointer, grouped_workspace.pointer,
                            grouped_workspace.pointer, stream.value);
    });
    const auto direct_samples = benchmark(stream.value, [&] {
      success(d::launch_routed_m1_subset(*direct, {&descriptor.node(), &descriptor.domain(),
          bindings.data(), ordinals.data(), count, reinterpret_cast<void*>(hidden.pointer), hidden.bytes,
          reinterpret_cast<void*>(direct_workspace.pointer), direct_workspace.bytes, stream.value}),
          "benchmark direct rows");
    });
    const auto grouped_cuda = statistics(candidate_samples.cuda_ms);
    const auto direct_cuda = statistics(direct_samples.cuda_ms);
    cases.push_back({{"experts", count}, {"direct_launches", 1 + 3 * count},
                     {"grouped_launches", 4},
                     {"direct_cuda_ms", direct_cuda},
                     {"grouped_cuda_ms", grouped_cuda},
                     {"direct_wall_ms", statistics(direct_samples.wall_ms)},
                     {"grouped_wall_ms", statistics(candidate_samples.wall_ms)},
                     {"cuda_speedup", direct_cuda.at("p50").get<double>() /
                                          grouped_cuda.at("p50").get<double>()}});
  }
  const auto complete_grouped = candidate.prepare(blocks, grouped_workspace.pointer,
                                                   grouped_workspace.pointer);
  const auto grouped_complete = benchmark(stream.value, [&] {
    candidate.launch_rows(complete_grouped, hidden.pointer, grouped_workspace.pointer,
                          grouped_workspace.pointer, stream.value);
    candidate.reduce(grouped_workspace.pointer, weights.pointer, grouped_output.pointer,
                     route_count, stream.value);
  });
  const auto direct_complete = benchmark(stream.value, [&] {
    success(d::launch_routed_m1_subset(*direct, {&descriptor.node(), &descriptor.domain(),
        bindings.data(), ordinals.data(), route_count, reinterpret_cast<void*>(hidden.pointer), hidden.bytes,
        reinterpret_cast<void*>(direct_workspace.pointer), direct_workspace.bytes, stream.value}),
        "benchmark direct complete rows");
    success(direct->weighted_reduce({direct_workspace.pointer + direct_layout.route_outputs_bf16.offset,
        direct_layout.route_outputs_bf16.bytes, weights.pointer, weights.bytes, direct_output.pointer,
        direct_output.bytes, stream.value}), "benchmark direct complete reduce");
  });

  return {{"schema_version", 1}, {"kind", "glm53-independent-block-grouped-driver-gate"},
          {"status", "pass"}, {"layer", 3}, {"expert_ids", {0, 1, 2, 3, 4, 5, 6, 7}},
          {"capture_sha256", capture_sha}, {"package_index_sha256", selection.package_index_sha256},
          {"pack_sha256", selection.pack_sha256}, {"all_intermediates_bit_exact", true},
          {"direct_control_bit_exact", true}, {"cases", cases},
          {"complete_top8", {{"direct_cuda_ms", statistics(direct_complete.cuda_ms)},
                              {"grouped_cuda_ms", statistics(grouped_complete.cuda_ms)},
                              {"direct_wall_ms", statistics(direct_complete.wall_ms)},
                              {"grouped_wall_ms", statistics(grouped_complete.wall_ms)}}},
          {"online_runtime_integrated", false}, {"two_nodes_executed", false}};
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 4, "usage: grouped_expert_harness PACKAGE DIRECT_BUNDLE CAPTURE_DIR");
    std::cout << execute(argv[1], argv[2], argv[3]).dump(2) << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "GLM grouped Driver gate: " << error.what() << '\n';
    return 1;
  }
}
