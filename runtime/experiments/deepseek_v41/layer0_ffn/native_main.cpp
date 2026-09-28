#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "model_package_loader.hpp"
#include "package_runtime_adapter.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace model = mirage::model_runtime_candidate;
namespace gpu = mirage::model_runtime_candidate::cuda;
namespace native = mirage::backends::deepseek_v41_ffn;

namespace {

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
            "DeepSeek layer0 acceptance requires NVIDIA GB10 sm_121");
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

void compare_device(const model::BufferView& view,
                    const std::vector<std::byte>& expected,
                    const char* label) {
  require(view.device != nullptr && view.bytes == expected.size(),
          std::string(label) + " descriptor differs");
  std::vector<std::byte> observed(expected.size());
  require(cuMemcpyDtoH(observed.data(),
                       reinterpret_cast<CUdeviceptr>(view.device), observed.size()) ==
              CUDA_SUCCESS,
          std::string(label) + " download failed");
  if (observed != expected) {
    const auto mismatch = std::mismatch(observed.begin(), observed.end(), expected.begin());
    const auto index = static_cast<std::size_t>(mismatch.first - observed.begin());
    throw std::runtime_error(
        std::string(label) + " differs at byte " + std::to_string(index) +
        ": observed=" + std::to_string(std::to_integer<unsigned>(*mismatch.first)) +
        " expected=" + std::to_string(std::to_integer<unsigned>(*mismatch.second)));
  }
}

void compare_ids(const model::BufferView& view,
                 const std::vector<std::byte>& expected_i64) {
  require(view.device != nullptr && view.bytes == 6 * sizeof(std::int32_t) &&
              expected_i64.size() == 6 * sizeof(std::int64_t),
          "route-ID descriptor differs");
  std::array<std::int32_t, 6> observed{};
  std::array<std::int64_t, 6> expected{};
  std::memcpy(expected.data(), expected_i64.data(), expected_i64.size());
  require(cuMemcpyDtoH(observed.data(), reinterpret_cast<CUdeviceptr>(view.device),
                       sizeof(observed)) == CUDA_SUCCESS,
          "route-ID download failed");
  for (std::size_t index = 0; index < observed.size(); ++index) {
    require(observed[index] == expected[index], "route IDs differ");
  }
}

}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3, "usage: mirage_deepseek_v41_layer0_ffn ACTIVATION FULL_ORACLE_DIR");
  const std::filesystem::path activation(argv[1]);
  const std::filesystem::path oracle(argv[2]);
  const auto hidden = read_file(oracle / "input_hidden_bf16.bin");
  const auto pre_mix = read_file(oracle / "input_pre_mix_fp32.bin");
  const auto final = read_file(oracle / "output_hidden_bf16.bin");
  const auto final_pre_mix = read_file(oracle / "output_pre_mix_fp32.bin");
  const auto ids = read_file(oracle / "route_ids_i64.bin");
  require(hidden.size() == 40960 && pre_mix.size() == 16 &&
              final.size() == 40960 && final_pre_mix.size() == 16 &&
              ids.size() == 48,
          "oracle artifact sizes differ");

  const auto context = std::make_shared<Context>();
  const auto platform = std::make_shared<gpu::CudaExecutionPlatform>(
      gpu::make_cuda_runtime_api());
  mirage::RuntimeSnapshot cold{}, warm{};
  {
    mirage::KernelRegistry registry;
    const auto activation_input = std::make_shared<const native::ActivationInput>(
        native::ActivationInput{context->context, context});
    registry.register_resident_plugin(native::resident_plugin(), activation_input);
    registry.register_routed_expert_plugin(native::routed_plugin(), activation_input);
    mirage::PackageRuntime* pool{};
    const model::ExpertStoreFactory factory{0, [&](std::unique_ptr<mirage::PackageRuntime> value,
                                                   const model::PlanSpec&, std::size_t index) {
      require(index == 0 && pool == nullptr, "bounded package must have one Expert pool");
      pool = value.get();
      return std::make_shared<model::PackageRuntimeExpertStore>(std::move(value), 1);
    }};
    auto runtime = model::activate_model_package(activation, registry, platform, &factory);
    require(pool != nullptr, "Expert pool was not activated");
    const auto before = pool->snapshot();
    require(before.expert_pages == 384 && before.arena_slots == 8 &&
                before.ready_pages == 0 && before.loading_pages == 0,
            "cold Expert pool state differs");
    {
      auto session = runtime->open_session();
      require(session.input_count() == 2 && session.output_count() == 3,
              "bounded session ports differ");
      for (int replay = 0; replay < 2; ++replay) {
        if (replay != 0) session.reset();
        const auto hidden_view = session.input(0);
        const auto pre_mix_view = session.input(1);
        require(hidden_view.bytes == hidden.size() &&
                    pre_mix_view.bytes == pre_mix.size() &&
                    cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(hidden_view.device),
                                 hidden.data(), hidden.size()) == CUDA_SUCCESS &&
                    cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(pre_mix_view.device),
                                 pre_mix.data(), pre_mix.size()) == CUDA_SUCCESS,
                "full layer input upload failed");
        session.run(1);
        compare_device(session.output(1), final_pre_mix, "layer0 pre-mix output");
        compare_ids(session.output(2), ids);
        compare_device(session.output(0), final, "layer0 output");
        if (replay == 0) cold = pool->snapshot();
        else warm = pool->snapshot();
      }
    }
    const auto state = runtime->snapshot();
    require(state.active_sessions == 0 && state.successful_steps == 2 &&
                state.failed_steps == 0,
            "ModelRuntime lifecycle differs");
  }
  const auto retired = platform->snapshot();
  require(retired.active_device_allocations == 0 &&
              retired.active_host_allocations == 0 &&
              retired.active_streams == 0 && retired.active_events == 0,
          "CUDA ExecutionPlatform resources did not retire");
  require(cold.faults == 6 && cold.ready_pages == 6 &&
              warm.faults == cold.faults &&
              warm.filesystem_reads == cold.filesystem_reads &&
              warm.filesystem_bytes == cold.filesystem_bytes,
          "cold-fault/warm-hit evidence differs");
  std::cout << "DeepSeek-V4.1 full layer0 Package -> ModelRuntime bit-exact; "
            << "cold_faults=" << cold.faults
            << " warm_additional_reads="
            << (warm.filesystem_reads - cold.filesystem_reads) << '\n';
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
