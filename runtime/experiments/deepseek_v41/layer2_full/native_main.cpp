#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "model_package_loader.hpp"
#include "package_runtime_adapter.hpp"
#include "sha256.hpp"
#include "strict_json.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace model = mirage::model_runtime_candidate;
namespace gpu = mirage::model_runtime_candidate::cuda;
namespace native = mirage::backends::deepseek_v41_ffn;

namespace {

constexpr char full_attention_kernel[] =
    "deepseek_v41.attention.full_ratio2.tp2_h16x2.v1";
constexpr char reuse_attention_kernel[] =
    "deepseek_v41.attention.reuse_ratio2.tp2_h16x2.v1";
constexpr char reindex_attention_kernel[] =
    "deepseek_v41.attention.reindex_ratio1_513_position512.tp2_h16x2.v1";
constexpr char window_attention_kernel[] =
    "deepseek_v41.attention.window.tp2_h16x2.v1";
constexpr char engram_kernel[] = "deepseek_v41.engram_bounded24.v1";
constexpr char streamed_engram_kernel[] = "deepseek_v41.engram_streamed.v1";
constexpr char router_kernel[] = "deepseek_v41.router_sqrtsoftplus_top6.v1";
constexpr std::size_t route_weight_bytes = 24;
constexpr std::size_t engram_output_bytes = 4 * 5120 * 2;
constexpr std::uint64_t engram_table_rows = 384'006'168;
constexpr std::uint64_t engram_shard_bytes = 101'535'150'936;
constexpr std::uint64_t engram_weight_offset = 664;
constexpr std::uint64_t engram_scale_offset = 98'305'579'672;
constexpr char row_store_receipt_sha[] =
    "16f66321657c50beb8314f2d8ab9df7d51305dd1ed17f6862d2160d614cd8bf3";
constexpr char engram_shard_sha[] =
    "824db4881320407ac340736d14dcee5ecd748c27d0f5836b8127ecc2e3781b0f";

bool sparse_attention(const char* kernel) {
  return std::strcmp(kernel, full_attention_kernel) == 0 ||
         std::strcmp(kernel, reuse_attention_kernel) == 0 ||
         std::strcmp(kernel, reindex_attention_kernel) == 0;
}

bool tracked_attention(const char* kernel) {
  return std::strcmp(kernel, window_attention_kernel) == 0 ||
         sparse_attention(kernel);
}

bool engram(const char* kernel) {
  return std::strcmp(kernel, engram_kernel) == 0 ||
         std::strcmp(kernel, streamed_engram_kernel) == 0;
}

void require(bool value, const std::string& reason) {
  if (!value) throw std::runtime_error(reason);
}

std::vector<std::byte> read_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(stream), "cannot open " + path.string());
  const auto end = stream.tellg();
  require(end >= 0, "cannot size " + path.string());
  std::vector<std::byte> result(static_cast<std::size_t>(end));
  stream.seekg(0);
  require(result.empty() ||
              static_cast<bool>(stream.read(reinterpret_cast<char*>(result.data()), end)),
          "short read from " + path.string());
  return result;
}

struct RowStoreFiles final {
  int directory{-1};
  int weight{-1};
  int scale{-1};
  ~RowStoreFiles() noexcept {
    if (scale >= 0) close(scale);
    if (weight >= 0) close(weight);
    if (directory >= 0) close(directory);
  }
};

std::vector<std::byte> read_fd(int fd, std::size_t bytes,
                               const char* label) {
  std::vector<std::byte> result(bytes);
  std::size_t done = 0;
  while (done != bytes) {
    const auto count = pread(fd, result.data() + done, bytes - done,
                             static_cast<off_t>(done));
    if (count > 0) {
      done += static_cast<std::size_t>(count);
    } else if (count < 0 && errno == EINTR) {
      continue;
    } else {
      throw std::runtime_error(std::string("short read from ") + label);
    }
  }
  return result;
}

std::shared_ptr<RowStoreFiles> open_row_store(
    const std::filesystem::path& root) {
  auto result = std::make_shared<RowStoreFiles>();
  result->directory = open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC |
                                           O_NOFOLLOW | O_NONBLOCK);
  require(result->directory >= 0, "cannot open Engram row-store directory");
  const auto open_child = [&](const char* name) {
    const int value = openat(result->directory, name,
                             O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    require(value >= 0, std::string("cannot open Engram row-store ") + name);
    return value;
  };
  const int receipt = open_child("receipt.json");
  try {
    struct stat receipt_stat {};
    require(fstat(receipt, &receipt_stat) == 0 &&
                S_ISREG(receipt_stat.st_mode) && receipt_stat.st_size > 0 &&
                receipt_stat.st_size <= 64 * 1024,
            "Engram row-store receipt extent differs");
    const auto payload = read_fd(receipt,
                                 static_cast<std::size_t>(receipt_stat.st_size),
                                 "Engram row-store receipt");
    require(mirage::detail::sha256_hex(std::span(payload)) ==
                row_store_receipt_sha,
            "Engram row-store receipt SHA-256 differs");
  } catch (...) {
    close(receipt);
    throw;
  }
  close(receipt);
  result->weight = open_child("weight.pack");
  result->scale = open_child("scale.pack");
  for (const auto& [fd, bytes] :
       std::array<std::pair<int, std::uint64_t>, 2>{
           std::pair{result->weight, engram_table_rows * 256},
           std::pair{result->scale, engram_table_rows * 8}}) {
    struct stat value {};
    require(fstat(fd, &value) == 0 && S_ISREG(value.st_mode) &&
                value.st_size >= 0 &&
                static_cast<std::uint64_t>(value.st_size) == bytes,
            "Engram row-store data extent differs");
  }
  return result;
}

struct Context final {
  CUdevice device{};
  CUcontext context{};
  Context() {
    int major{}, minor{}, sms{};
    require(cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                     device) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                     device) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                     device) == CUDA_SUCCESS &&
                major == 12 && minor == 1 && sms == 48,
            "DeepSeek sparse-layer acceptance requires NVIDIA GB10 sm_121");
    require(cuDevicePrimaryCtxRetain(&context, device) == CUDA_SUCCESS &&
                cuCtxPushCurrent(context) == CUDA_SUCCESS,
            "cannot retain the primary CUDA context");
  }
  ~Context() noexcept {
    CUcontext current{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&current) != CUDA_SUCCESS || current != context ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};

struct ProbeInstance;

struct ProbeActivation final {
  native::ActivationInput native_input;
  const std::vector<std::vector<std::byte>>* initial_state{};
  mutable ProbeInstance* active{};
  mutable bool cleanup_ok{true};
};

struct ProbeInstance final {
  explicit ProbeInstance(const ProbeActivation* owner_value) : owner(owner_value) {}
  ~ProbeInstance() noexcept {
    if (inner != nullptr) native::resident_plugin().destroy(inner);
    if (capture != 0 && cuMemFree(capture) != CUDA_SUCCESS) owner->cleanup_ok = false;
    owner->active = nullptr;
  }
  const ProbeActivation* owner;
  void* inner{};
  CUdeviceptr capture{};
  std::array<const void*, 6> state{};
  std::size_t state_count{};
};

bool probe_validate(const mirage::ResidentNodeDescriptorV1* descriptor,
                    const char** reason) noexcept {
  const bool accepted = native::resident_plugin().validate(descriptor, reason);
  if (!accepted)
    std::fprintf(stderr, "%s: %s\n",
                 descriptor == nullptr ? "<null>" : descriptor->operation_id,
                 reason == nullptr || *reason == nullptr ? "unspecified rejection" : *reason);
  return accepted;
}

void* probe_create(const void* opaque,
                   const mirage::ResidentNodeDescriptorV1* const* nodes,
                   std::size_t count, const char** reason) noexcept {
  const auto* activation = static_cast<const ProbeActivation*>(opaque);
  if (activation == nullptr) {
    if (reason != nullptr) *reason = "sparse-layer probe activation is missing";
    return nullptr;
  }
  try {
    auto result = std::make_unique<ProbeInstance>(activation);
    result->inner = native::resident_plugin().create(
        &activation->native_input, nodes, count, reason);
    if (result->inner == nullptr) return nullptr;
    if (cuMemAlloc(&result->capture,
                   2 * route_weight_bytes + engram_output_bytes) != CUDA_SUCCESS) {
      if (reason != nullptr) *reason = "sparse-layer probe capture allocation failed";
      return nullptr;
    }
    activation->active = result.get();
    return result.release();
  } catch (...) {
    if (reason != nullptr) *reason = "sparse-layer probe activation exception";
    return nullptr;
  }
}

void probe_destroy(void* opaque) noexcept {
  delete static_cast<ProbeInstance*>(opaque);
}

std::int32_t probe_launch(void* opaque,
                          const mirage::ResidentLaunchV1* request) noexcept {
  auto* instance = static_cast<ProbeInstance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr)
    return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
  const auto stream = static_cast<CUstream>(request->stream);
  if (tracked_attention(request->descriptor->kernel_id)) {
    if (request->descriptor->mutable_state_count == 0 ||
        request->descriptor->mutable_state_count > instance->state.size())
      return static_cast<std::int32_t>(mirage::KernelStatusV1::incompatible_descriptor);
    instance->state_count = request->descriptor->mutable_state_count;
    std::copy_n(request->mutable_state, instance->state_count,
                instance->state.begin());
    const auto* initial = instance->owner->initial_state;
    if (initial != nullptr && request->position == 0) {
      if (initial->size() != instance->state_count)
        return static_cast<std::int32_t>(
            mirage::KernelStatusV1::incompatible_descriptor);
      for (std::size_t index = 0; index < initial->size(); ++index) {
        if (cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(instance->state[index]),
                (*initial)[index].data(), (*initial)[index].size(), stream) !=
            CUDA_SUCCESS)
          return static_cast<std::int32_t>(
              mirage::KernelStatusV1::launch_failure);
      }
    }
  }
  const auto status = native::resident_plugin().launch(instance->inner, request);
  if (status != 0 || request->position > 1) return status;
  if (engram(request->descriptor->kernel_id)) {
    if (request->descriptor->output_count != 1 ||
        cuMemcpyDtoDAsync(instance->capture + 2 * route_weight_bytes,
                          reinterpret_cast<CUdeviceptr>(request->outputs[0]),
                          engram_output_bytes, stream) != CUDA_SUCCESS)
      return static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure);
  }
  if (std::strcmp(request->descriptor->kernel_id, router_kernel) == 0) {
    if (request->descriptor->output_count < 2 ||
        cuMemcpyDtoDAsync(instance->capture + request->position * route_weight_bytes,
                          reinterpret_cast<CUdeviceptr>(request->outputs[1]),
                          route_weight_bytes, stream) != CUDA_SUCCESS)
      return static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure);
  }
  return status;
}

mirage::ResidentKernelPluginV1 probe_plugin() {
  auto result = native::resident_plugin();
  result.plugin_id = "mirage.deepseek_v41.sparse_layer_acceptance_probe.v1";
  result.validate = &probe_validate;
  result.create = &probe_create;
  result.destroy = &probe_destroy;
  result.launch = &probe_launch;
  return result;
}

void compare_device(CUdeviceptr device, std::size_t bytes,
                    const std::vector<std::byte>& expected,
                    const std::string& label) {
  require(device != 0 && bytes == expected.size(), label + " descriptor differs");
  std::vector<std::byte> observed(expected.size());
  require(cuMemcpyDtoH(observed.data(), device, observed.size()) == CUDA_SUCCESS,
          label + " download failed");
  if (observed != expected) {
    const auto mismatch = std::mismatch(observed.begin(), observed.end(), expected.begin());
    const auto index = static_cast<std::size_t>(mismatch.first - observed.begin());
    const auto word = index / sizeof(float);
    float observed_float{}, expected_float{};
    if (expected.size() <= 6 * sizeof(float)) {
      std::memcpy(&observed_float, observed.data() + word * sizeof(float), sizeof(float));
      std::memcpy(&expected_float, expected.data() + word * sizeof(float), sizeof(float));
    }
    throw std::runtime_error(
        label + " differs at byte " + std::to_string(index) +
        ": observed=" + std::to_string(std::to_integer<unsigned>(*mismatch.first)) +
        " expected=" + std::to_string(std::to_integer<unsigned>(*mismatch.second)) +
        (expected.size() <= 6 * sizeof(float)
             ? " float=" + std::to_string(observed_float) +
                   "/" + std::to_string(expected_float)
             : ""));
  }
}

struct Fp32Comparison final {
  std::size_t mismatches{};
  std::uint32_t maximum_ulp{};
};

Fp32Comparison compare_fp32_ulp(const model::BufferView& view,
                                const std::vector<std::byte>& expected,
                                std::uint32_t maximum_ulp,
                                const std::string& label) {
  require(view.device != nullptr && view.bytes == expected.size() &&
              expected.size() % sizeof(float) == 0,
          label + " descriptor differs");
  std::vector<std::byte> observed(expected.size());
  require(cuMemcpyDtoH(observed.data(), reinterpret_cast<CUdeviceptr>(view.device),
                       observed.size()) == CUDA_SUCCESS,
          label + " download failed");
  Fp32Comparison result{};
  for (std::size_t offset = 0; offset < expected.size(); offset += sizeof(float)) {
    std::uint32_t actual_bits{}, expected_bits{};
    std::memcpy(&actual_bits, observed.data() + offset, sizeof(actual_bits));
    std::memcpy(&expected_bits, expected.data() + offset, sizeof(expected_bits));
    const auto distance = actual_bits > expected_bits ? actual_bits - expected_bits
                                                       : expected_bits - actual_bits;
    if (distance != 0) ++result.mismatches;
    result.maximum_ulp = std::max(result.maximum_ulp, distance);
    float actual{}, wanted{};
    std::memcpy(&actual, &actual_bits, sizeof(actual));
    std::memcpy(&wanted, &expected_bits, sizeof(wanted));
    require((actual_bits >> 31) == (expected_bits >> 31) && distance <= maximum_ulp,
            label + " exceeds FP32 ULP gate at element " +
                std::to_string(offset / sizeof(float)) + ": " +
                std::to_string(actual) + "/" + std::to_string(wanted) +
                " distance=" + std::to_string(distance));
  }
  return result;
}

struct Bf16Comparison final {
  std::size_t mismatches{};
  float maximum_absolute{};
};

float bf16_float(const std::uint16_t value) {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float result{};
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

Bf16Comparison compare_bf16(const model::BufferView& view,
                            const std::vector<std::byte>& expected,
                            float maximum_absolute, const std::string& label) {
  require(view.device != nullptr && view.bytes == expected.size() &&
              expected.size() % sizeof(std::uint16_t) == 0,
          label + " descriptor differs");
  std::vector<std::byte> observed(expected.size());
  require(cuMemcpyDtoH(observed.data(), reinterpret_cast<CUdeviceptr>(view.device),
                       observed.size()) == CUDA_SUCCESS,
          label + " download failed");
  Bf16Comparison result{};
  for (std::size_t offset = 0; offset < expected.size();
       offset += sizeof(std::uint16_t)) {
    std::uint16_t actual_bits{}, expected_bits{};
    std::memcpy(&actual_bits, observed.data() + offset, sizeof(actual_bits));
    std::memcpy(&expected_bits, expected.data() + offset, sizeof(expected_bits));
    if (actual_bits == expected_bits) continue;
    ++result.mismatches;
    result.maximum_absolute = std::max(
        result.maximum_absolute,
        std::fabs(bf16_float(actual_bits) - bf16_float(expected_bits)));
  }
  require(result.maximum_absolute <= maximum_absolute,
          label + " exceeds BF16 absolute gate: " +
              std::to_string(result.maximum_absolute));
  return result;
}

void compare_ids(const model::BufferView& view,
                 const std::vector<std::byte>& expected_i64,
                 const std::string& label) {
  require(view.device != nullptr && view.bytes == 6 * sizeof(std::int32_t) &&
              expected_i64.size() == 6 * sizeof(std::int64_t),
          label + " descriptor differs");
  std::array<std::int32_t, 6> observed{};
  std::array<std::int64_t, 6> expected{};
  std::memcpy(expected.data(), expected_i64.data(), expected_i64.size());
  require(cuMemcpyDtoH(observed.data(), reinterpret_cast<CUdeviceptr>(view.device),
                       sizeof(observed)) == CUDA_SUCCESS,
          label + " download failed");
  for (std::size_t index = 0; index < observed.size(); ++index)
    require(observed[index] == expected[index], label + " differs");
}

}  // namespace

int main(int argc, char** argv) try {
  const bool external_streamed = argc == 5 &&
                                 std::strcmp(argv[3], "--engram-row-store") == 0;
  const bool bound_streamed = argc == 4 &&
                              std::strcmp(argv[3], "--bound-engram-row-store") == 0;
  const bool streamed = external_streamed || bound_streamed;
  require(argc == 3 || (argc == 4 && !streamed) || streamed,
          "usage: mirage_deepseek_v41_sparse_layer ACTIVATION "
          "[LAYER2_ORACLE_DIR] ORACLE_DIR | ACTIVATION ORACLE_DIR "
          "--engram-row-store ROW_STORE | ACTIVATION ORACLE_DIR "
          "--bound-engram-row-store");
  const std::filesystem::path activation(argv[1]);
  const bool chain = argc == 4 && !bound_streamed;
  const std::filesystem::path input_oracle(argv[2]);
  const std::filesystem::path oracle(argv[chain ? 3 : 2]);
  const bool engram = std::filesystem::is_regular_file(
      oracle / "engram_output_bf16.bin");
  require(!streamed || engram,
          "streamed row store is valid only for the layer1 Engram gate");
  const bool reindex = !engram && std::filesystem::is_regular_file(
      oracle / "input_hidden_bf16.bin");
  const bool reuse = !reindex && std::filesystem::is_regular_file(
      oracle / "input_compressed_kv_bf16.bin");
  const std::size_t position_count = (reindex || engram) ? 1 : 2;
  std::vector<std::vector<std::byte>> hidden, pre_mix, final, final_pre_mix;
  std::vector<std::vector<std::byte>> ids, weights;
  if (reindex || engram) {
    hidden.push_back(read_file(oracle / "input_hidden_bf16.bin"));
    pre_mix.push_back(read_file(oracle / "input_pre_mix_fp32.bin"));
    final.push_back(read_file(oracle / "output_hidden_bf16.bin"));
    final_pre_mix.push_back(read_file(oracle / "output_pre_mix_fp32.bin"));
    ids.push_back(read_file(oracle / "route_ids_i64.bin"));
    weights.push_back(read_file(oracle / "route_weights_fp32.bin"));
  } else {
    for (std::size_t position = 0; position < position_count; ++position) {
      const auto suffix = std::to_string(position);
      hidden.push_back(read_file(input_oracle / ("input_step" + suffix +
                                           "_hidden_bf16.bin")));
      pre_mix.push_back(read_file(
          input_oracle / (chain ? "input_pre_mix_fp32.bin"
                          : reuse ? "input_step" + suffix + "_pre_mix_fp32.bin"
                          : "input_pre_mix_fp32.bin")));
      final.push_back(read_file(oracle / ("output_step" + suffix +
                                          "_hidden_bf16.bin")));
      final_pre_mix.push_back(read_file(
          oracle / ("output_step" + suffix + "_pre_mix_fp32.bin")));
      ids.push_back(read_file(oracle / ("route_step" + suffix + "_ids_i64.bin")));
      weights.push_back(read_file(
          oracle / ("route_step" + suffix + "_weights_fp32.bin")));
    }
  }
  const std::vector<std::string> state_files = reindex
      ? std::vector<std::string>{"state_window_kv_bf16.bin",
                                 "input_compressed_kv_bf16.bin",
                                 "state_index_topk_i32.bin",
                                 "input_index_k_bf16.bin",
                                 "input_candidates_u8.bin"}
      : engram
      ? std::vector<std::string>{"state_window_kv_bf16.bin"}
      : reuse
      ? std::vector<std::string>{"state_window_kv_bf16.bin",
                                 "input_compressed_kv_bf16.bin",
                                 "input_index_topk_i32.bin"}
      : std::vector<std::string>{"state_window_kv_bf16.bin",
                                 "state_compressed_kv_bf16.bin",
                                 "state_index_k_bf16.bin",
                                 "state_compressor_kv_tail_fp32.bin",
                                 "state_compressor_score_tail_fp32.bin",
                                 "state_index_topk_i32.bin"};
  std::vector<std::vector<std::byte>> states;
  for (const auto& file : state_files) states.push_back(read_file(oracle / file));
  std::vector<std::vector<std::byte>> initial_states;
  if (reindex) {
    initial_states = {
        read_file(oracle / "input_window_kv_bf16.bin"), states[1],
        std::vector<std::byte>(512 * sizeof(std::int32_t)), states[3], states[4]};
  }
  for (std::size_t position = 0; position < position_count; ++position) {
    require(hidden[position].size() == 40960 && final[position].size() == 40960 &&
                final_pre_mix[position].size() == 16 && ids[position].size() == 48 &&
                weights[position].size() == route_weight_bytes,
            "oracle artifact sizes differ");
  }
  require(pre_mix[0].size() == 16 &&
              (position_count == 1 || pre_mix[1].size() == 16) &&
              (!reuse || (states[1].size() == 64 * 512 * 2 &&
                           states[2].size() == sizeof(std::int32_t))) &&
              (!reindex ||
               (states[0].size() == 128 * 512 * 2 &&
                states[1].size() == 513 * 512 * 2 &&
                states[2].size() == 512 * sizeof(std::int32_t) &&
                states[3].size() == 513 * 128 * 2 &&
                states[4].size() == 513)),
          "pre-mix/shared-state oracle size differs");

  const auto context = std::make_shared<Context>();
  const auto platform = std::make_shared<gpu::CudaExecutionPlatform>(
      gpu::make_cuda_runtime_api());
  const auto row_store = external_streamed
      ? open_row_store(std::filesystem::path(argv[4]))
      : std::shared_ptr<RowStoreFiles>{};
  native::ActivationInput native_input{context->context, context};
  const auto engram_io_stats = std::make_shared<native::EngramIoStats>();
  if (row_store) {
    native_input.engram_tables[0] = native::EngramTableInput{
        row_store->weight, 0, row_store->scale, 0, engram_table_rows, row_store,
        engram_io_stats};
  }
  const auto probe = std::make_shared<ProbeActivation>(
      ProbeActivation{native_input,
                      reindex ? &initial_states : nullptr, nullptr, true});
  const std::shared_ptr<const void> routed_activation(probe, &probe->native_input);
  mirage::RuntimeSnapshot cold{}, warm{};
  std::array<Bf16Comparison, 2> hidden_comparisons{};
  std::array<Fp32Comparison, 2> pre_mix_comparisons{};
  Bf16Comparison engram_comparison{};
  {
    mirage::KernelRegistry registry;
    registry.register_resident_plugin(probe_plugin(), probe);
    registry.register_routed_expert_plugin(native::routed_plugin(), routed_activation);
    mirage::PackageRuntime* pool{};
    const model::ExpertStoreFactory factory{
        0, [&](std::unique_ptr<mirage::PackageRuntime> value,
               const model::PlanSpec&, std::size_t index) {
          require(index == 0 && pool == nullptr,
                  "bounded package must have one Expert pool");
          pool = value.get();
          return std::make_shared<model::PackageRuntimeExpertStore>(
              std::move(value), 1);
        }};
    const model::ModelArtifactFactory artifact_factory{
        0, [&](std::span<const model::BoundModelArtifact> artifacts) {
          const auto find = [&](const char* id, const char* role,
                                std::uint64_t bytes) ->
              const model::BoundModelArtifact& {
            const auto found = std::find_if(
                artifacts.begin(), artifacts.end(), [&](const auto& artifact) {
                  return artifact.artifact_id == id;
                });
            require(found != artifacts.end() && found->role == role &&
                        (bytes == 0 || found->bytes == bytes) && found->fd >= 0 &&
                        found->owner,
                    std::string("bound Engram row-store artifact differs: ") + id);
            return *found;
          };
          if (artifacts.size() == 3) {
            const auto& receipt = find(
                "engram.layer1.rows.receipt", "random-access-index", 0);
            const auto& weight = find(
                "engram.layer1.rows.weight", "random-access-weight",
                engram_table_rows * 256);
            const auto& scale = find(
                "engram.layer1.rows.scale", "random-access-scale",
                engram_table_rows * 8);
            require(receipt.sha256 == row_store_receipt_sha &&
                        receipt.owner == weight.owner && weight.owner == scale.owner,
                    "bound Engram row-store provenance differs");
            probe->native_input.engram_tables[0] = native::EngramTableInput{
                weight.fd, 0, scale.fd, 0, engram_table_rows, weight.owner,
                engram_io_stats};
            return;
          }
          require(artifacts.size() == 2,
                  "bound Engram store artifact count differs");
          const auto& descriptor = find(
              "engram.layer1.rows.descriptor", "random-access-index", 0);
          const auto& shard = find(
              "engram.layer1.rows.shard", "random-access-store",
              engram_shard_bytes);
          require(descriptor.bytes <= 64 * 1024 &&
                      descriptor.owner == shard.owner &&
                      shard.sha256 == engram_shard_sha,
                  "bound Engram shard-store provenance differs");
          const auto raw = read_fd(descriptor.fd,
                                   static_cast<std::size_t>(descriptor.bytes),
                                   "Engram shard-store descriptor");
          const std::string payload(
              reinterpret_cast<const char*>(raw.data()), raw.size());
          const auto document = mirage::detail::parse_strict_json(payload);
          const auto& table = document.at("table");
          const auto& weight = table.at("weight");
          const auto& scale = table.at("scale");
          require(document.is_object() && document.size() == 6 &&
                      document.at("schema_version") == 1 &&
                      document.at("kind") == "deepseek-v41-engram-shard-store" &&
                      document.at("model_id") ==
                          "deepseek-ai/DeepSeek-V4.1-Flash" &&
                      document.at("revision") ==
                          "dba1be0a40aa45a94ad051997016db3960a90277" &&
                      document.at("source_layout_sha256") ==
                          "e5ac58cfa405c414404f6109b2cee84fa1ce7a7d65b089d9e450854066128c6b" &&
                      table.is_object() && table.size() == 6 &&
                      table.at("table_index") == 0 && table.at("layer_id") == 1 &&
                      table.at("rows") == engram_table_rows &&
                      table.at("artifact_id") == "engram.layer1.rows.shard" &&
                      weight.is_object() && weight.size() == 4 &&
                      weight.at("offset") == engram_weight_offset &&
                      weight.at("bytes") == engram_table_rows * 256 &&
                      weight.at("row_bytes") == 256 &&
                      weight.at("dtype") == "F8_E4M3" &&
                      scale.is_object() && scale.size() == 4 &&
                      scale.at("offset") == engram_scale_offset &&
                      scale.at("bytes") == engram_table_rows * 8 &&
                      scale.at("row_bytes") == 8 &&
                      scale.at("dtype") == "F8_E8M0",
                  "bound Engram shard-store descriptor differs");
          probe->native_input.engram_tables[0] = native::EngramTableInput{
              shard.fd, engram_weight_offset, shard.fd, engram_scale_offset,
              engram_table_rows, shard.owner, engram_io_stats};
        }};
    auto runtime = model::activate_model_package(
        activation, registry, platform, &factory, nullptr,
        bound_streamed ? &artifact_factory : nullptr);
    require(pool != nullptr && probe->active != nullptr,
            "sparse-layer plugins were not activated");
    const auto before = pool->snapshot();
    require(before.expert_pages == (chain ? 768 : 384) &&
                before.arena_slots == (chain ? 24 : engram ? 8 : 12) &&
                before.ready_pages == 0 && before.loading_pages == 0,
            "cold Expert pool state differs");
    {
      auto session = runtime->open_session();
      require(session.input_count() == (streamed ? 3U : 2U) &&
                  session.output_count() == 3,
              "bounded session ports differ");
      for (int replay = 0; replay < 2; ++replay) {
        if (replay != 0) session.reset();
        for (std::size_t position = 0; position < position_count; ++position) {
          if (reuse && !chain && position == 1) {
            require(probe->active->state_count == 3 &&
                        cuMemcpyHtoD(
                            reinterpret_cast<CUdeviceptr>(probe->active->state[1]),
                            states[1].data(), states[1].size()) == CUDA_SUCCESS &&
                        cuMemcpyHtoD(
                            reinterpret_cast<CUdeviceptr>(probe->active->state[2]),
                            states[2].data(), states[2].size()) == CUDA_SUCCESS,
                    "shared attention state upload failed");
          }
          const auto hidden_view = session.input(0);
          const auto pre_mix_view = session.input(1);
          const std::int64_t token_id = 0;
          require(hidden_view.bytes == hidden[position].size() &&
                      pre_mix_view.bytes == pre_mix[position].size() &&
                      cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(hidden_view.device),
                                   hidden[position].data(), hidden[position].size()) ==
                          CUDA_SUCCESS &&
                      cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(pre_mix_view.device),
                                   pre_mix[position].data(),
                                   pre_mix[position].size()) == CUDA_SUCCESS,
                  "sparse layer input upload failed");
          if (streamed) {
            const auto token_view = session.input(2);
            require(token_view.bytes == sizeof(token_id) &&
                        cuMemcpyHtoD(
                            reinterpret_cast<CUdeviceptr>(token_view.device),
                            &token_id, sizeof(token_id)) == CUDA_SUCCESS,
                    "streamed Engram token upload failed");
          }
          session.run(1);
          if (reindex) {
            for (std::size_t index = 0; index < states.size(); ++index)
              compare_device(
                  reinterpret_cast<CUdeviceptr>(probe->active->state[index]),
                  states[index].size(), states[index], state_files[index]);
          }
          hidden_comparisons[position] = compare_bf16(
              session.output(0), final[position], 1.0F / 524288.0F,
              "sparse-layer hidden step " + std::to_string(position));
          pre_mix_comparisons[position] = compare_fp32_ulp(
              session.output(1), final_pre_mix[position], reuse ? 2U : 1U,
              "sparse-layer pre-mix step " + std::to_string(position));
          compare_ids(session.output(2), ids[position],
                      "sparse-layer route IDs step " + std::to_string(position));
          compare_device(probe->active->capture + position * route_weight_bytes,
                         route_weight_bytes, weights[position],
                         "sparse-layer route weights step " +
                             std::to_string(position));
          if (engram)
            engram_comparison = compare_bf16(
                model::BufferView{
                    reinterpret_cast<void*>(probe->active->capture +
                                            2 * route_weight_bytes),
                    nullptr, engram_output_bytes, mirage::ScalarType::bf16,
                    3, {1, 4, 5120, 0}, {20480, 5120, 1, 0}},
                read_file(oracle / "engram_output_bf16.bin"),
                1.0F / 8192.0F, "layer1 Engram output");
        }
        if (!reindex)
          for (std::size_t index = 0; index < states.size(); ++index)
            compare_device(
                reinterpret_cast<CUdeviceptr>(probe->active->state[index]),
                states[index].size(), states[index], state_files[index]);
        if (replay == 0) cold = pool->snapshot();
        else warm = pool->snapshot();
      }
    }
    const auto state = runtime->snapshot();
    require(state.active_sessions == 0 &&
                state.successful_steps == 2 * position_count &&
                state.failed_steps == 0,
            "ModelRuntime lifecycle differs");
  }
  require(probe->active == nullptr && probe->cleanup_ok,
          "sparse-layer probe resources did not retire");
  if (streamed) {
    require(engram_io_stats->read_calls.load() == 48 &&
                engram_io_stats->read_bytes.load() == 24 * (256 + 8) &&
                engram_io_stats->demand_hits.load() == 1,
            "streamed Engram row-cache evidence differs");
  }
  const auto retired = platform->snapshot();
  require(retired.active_device_allocations == 0 &&
              retired.active_host_allocations == 0 &&
              retired.active_streams == 0 && retired.active_events == 0,
          "CUDA ExecutionPlatform resources did not retire");
  const std::uint64_t expected_faults = chain ? 22 : (reindex || engram) ? 6 : 11;
  require(cold.faults == expected_faults &&
              cold.ready_pages == expected_faults &&
              warm.faults == cold.faults &&
              warm.filesystem_reads == cold.filesystem_reads &&
              warm.filesystem_bytes == cold.filesystem_bytes,
          "cold-fault/warm-hit evidence differs");
  std::cout << "DeepSeek-V4.1 "
            << (chain ? "full layer2 -> reuse layer3"
                : engram ? (streamed ? "streamed Engram + window layer1"
                                     : "Engram + window layer1")
                : reindex ? "Reindex layer24 position512"
                        : reuse ? "reuse layer3" : "full layer2")
            << ((reindex || engram) ? " one-step" : " two-step")
            << " Package -> ModelRuntime "
               "numeric gate passed; hidden_mismatches="
            << hidden_comparisons[0].mismatches
            << ((reindex || engram) ? "" : "," + std::to_string(
                                      hidden_comparisons[1].mismatches))
            << " hidden_max_abs=" << hidden_comparisons[0].maximum_absolute
            << ((reindex || engram) ? "" : "," + std::to_string(
                                      hidden_comparisons[1].maximum_absolute))
            << " pre_mix_mismatches=" << pre_mix_comparisons[0].mismatches
            << ((reindex || engram) ? "" : "," + std::to_string(
                                      pre_mix_comparisons[1].mismatches))
            << " pre_mix_max_ulp=" << pre_mix_comparisons[0].maximum_ulp
            << ((reindex || engram) ? "" : "," + std::to_string(
                                      pre_mix_comparisons[1].maximum_ulp))
            << (engram ? " engram_mismatches=" +
                              std::to_string(engram_comparison.mismatches) +
                              " engram_max_abs=" +
                              std::to_string(engram_comparison.maximum_absolute)
                        : "")
            << (streamed ? " row_reads=" +
                               std::to_string(engram_io_stats->read_calls.load()) +
                               " row_cache_hits=" +
                               std::to_string(engram_io_stats->demand_hits.load())
                         : "")
            << " cold_faults="
            << cold.faults << " warm_additional_reads="
            << (warm.filesystem_reads - cold.filesystem_reads) << '\n';
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
