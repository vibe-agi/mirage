// Real immutable Package -> existing ModelRuntime -> native Plugins.
// Bounded prefix0 diagnostic only; no checkpoint reader or reference injection.
#include "model_package_loader.hpp"
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "mirage/backends/glm_moe_dsa_resident/token_io_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/norm_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/qkv_a_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/kw_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/q_b_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/latent_bmm_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/query_rope_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/indexer_select_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/sparse_mla_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/attention_output_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/dense_ffn_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/lm_head_plugin.hpp"
#include <cuda.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef MIRAGE_LAYER0_STATE_PROBE
#include "state_probe.hpp"
#endif

namespace model = mirage::model_runtime_candidate;
namespace native = mirage::backends::glm_moe_dsa_resident;
namespace gpu = model::cuda;
namespace {
#ifdef MIRAGE_LAYER0_SEQUENCE_PROBE
// Fixed supplied-token qualification sequence from the already-frozen Worker.
// These constants belong only to this bounded experiment, never ModelRuntime.
constexpr unsigned positions = 65;
#else
constexpr unsigned positions = 1;
#endif
void require(bool ok, const char* label) { if (!ok) throw std::runtime_error(label); }
void check(CUresult result, const char* label) { require(result == CUDA_SUCCESS, label); }
struct PrimaryContext final {
  CUdevice device{}; CUcontext context{};
  PrimaryContext() {
    check(cuInit(0), "cuInit"); check(cuDeviceGet(&device, 0), "device");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
    if (cuCtxPushCurrent(context) != CUDA_SUCCESS) {
      if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
      throw std::runtime_error("push primary context");
    }
  }
  ~PrimaryContext() {
    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context ||
        cuCtxSynchronize() != CUDA_SUCCESS || cuCtxPopCurrent(&current) != CUDA_SUCCESS ||
        current != context || cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS)
      std::terminate();
  }
};
#ifdef MIRAGE_LAYER0_STATE_PROBE
namespace probe = mirage::experiments::layer0_state_probe;
struct PinnedSnapshot final {
  std::shared_ptr<PrimaryContext> context;
  void* data{};
  explicit PinnedSnapshot(std::shared_ptr<PrimaryContext> owner) : context(std::move(owner)) {
    check(cuMemHostAlloc(&data, probe::snapshot_bytes, 0), "allocate experiment snapshot before activation");
  }
  ~PinnedSnapshot() { if (data && cuMemFreeHost(data) != CUDA_SUCCESS) std::terminate(); }
};
bool capture_async(void* host, const void* device, std::size_t bytes, void* stream) noexcept {
  return cuMemcpyDtoHAsync(host,reinterpret_cast<CUdeviceptr>(device),bytes,
                          static_cast<CUstream>(stream)) == CUDA_SUCCESS;
}
template<class Input>
void add_observed(mirage::KernelRegistry& registry, const mirage::ResidentKernelPluginV1& plugin,
                  const std::shared_ptr<PrimaryContext>& context,
                  const std::shared_ptr<probe::Probe>& state) {
  const auto binding = probe::observe(plugin,
      std::make_shared<const Input>(Input{context->context,context}),state);
  registry.register_resident_plugin(binding.plugin,binding.activation_input);
}
#endif
template<class Input>
void add(mirage::KernelRegistry& registry, const mirage::ResidentKernelPluginV1& plugin,
         const std::shared_ptr<PrimaryContext>& context) {
  registry.register_resident_plugin(plugin, std::make_shared<const Input>(Input{context->context, context}));
}
void input_contract(const model::BufferView& view) {
  require(view.device != nullptr && view.bytes == 8 && view.dtype == mirage::ScalarType::int64 &&
          view.rank == 1 && view.shape[0] == 1 && view.element_strides[0] == 1,
          "expected actual Plan I64 token/position input");
}
}

int main(int argc, char** argv) {
  try {
    require(argc == 2 && std::endian::native == std::endian::little,
            "usage: layer0_native ACTUAL_ACTIVATION_MANIFEST");
    std::vector<std::byte> first;
    {
      auto context = std::make_shared<PrimaryContext>();
#ifdef MIRAGE_LAYER0_STATE_PROBE
      // Declared before registry/runtime: storage survives all callback owners
      // and Runtime drains, including exceptional unwinding after a failed copy.
      PinnedSnapshot snapshot(context);
      auto state = std::make_shared<probe::Probe>(
          std::span(static_cast<std::byte*>(snapshot.data),probe::snapshot_bytes),&capture_async);
#endif
      mirage::KernelRegistry registry;
      add<native::TokenIoActivationInput>(registry, native::token_io_plugin(), context);
#ifdef MIRAGE_LAYER0_STATE_PROBE
      add_observed<native::NormActivationInput>(registry, native::norm_plugin(), context, state);
#else
      add<native::NormActivationInput>(registry, native::norm_plugin(), context);
#endif
      add<native::QkvAActivationInput>(registry, native::qkv_a_plugin(), context);
      add<native::KwActivationInput>(registry, native::kw_plugin(), context);
#ifdef MIRAGE_LAYER0_STATE_PROBE
      add_observed<native::NormRopeActivationInput>(registry, native::norm_rope_plugin(), context, state);
#else
      add<native::NormRopeActivationInput>(registry, native::norm_rope_plugin(), context);
#endif
      add<native::QbActivationInput>(registry, native::q_b_plugin(), context);
      add<native::LatentBmmActivationInput>(registry, native::latent_bmm_plugin(), context);
      add<native::QueryRopeActivationInput>(registry, native::query_rope_plugin(), context);
#ifdef MIRAGE_LAYER0_STATE_PROBE
      add_observed<native::IndexerSelectActivationInput>(registry, native::indexer_select_plugin(), context, state);
#else
      add<native::IndexerSelectActivationInput>(registry, native::indexer_select_plugin(), context);
#endif
      add<native::SparseMlaActivationInput>(registry, native::sparse_mla_plugin(), context);
      add<native::AttentionOutputActivationInput>(registry, native::attention_output_plugin(), context);
#ifdef MIRAGE_LAYER0_STATE_PROBE
      add_observed<native::DenseFfnActivationInput>(registry, native::dense_ffn_plugin(), context, state);
#else
      add<native::DenseFfnActivationInput>(registry, native::dense_ffn_plugin(), context);
#endif
      add<native::LmHeadActivationInput>(registry, native::lm_head_plugin(), context);
      auto platform = std::make_shared<gpu::CudaExecutionPlatform>(gpu::make_cuda_runtime_api());
      auto runtime = model::activate_model_package(argv[1], registry, platform);
      const auto reserved = runtime->snapshot().reserved_session_bytes;
      for (unsigned lifecycle = 0; lifecycle < 2; ++lifecycle) {
        auto session = runtime->open_session();
        require(session.input_count() == 2 && session.output_count() == 3,
                "bounded Plan input/output counts differ");
        for (unsigned replay = 0; replay < 2; ++replay) {
          if (replay) session.reset();
          require(session.snapshot().position == 0, "session did not start/reset at position0");
          std::vector<std::byte> sequence;
#ifdef MIRAGE_LAYER0_SEQUENCE_PROBE
          sequence.reserve(positions * probe::snapshot_bytes);
#endif
          for (unsigned position = 0; position < positions; ++position) {
            require(session.snapshot().position == position, "session position skipped or repeated");
            const std::array<std::int64_t, 2> values{42 + position, position};
            for (std::size_t i = 0; i < values.size(); ++i) {
              const auto view = session.input(i); input_contract(view);
              check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(view.device), &values[i], 8),
                    "upload actual token/position only");
            }
            check(cuCtxSynchronize(), "finish uploads before nonblocking Session stream");
#ifdef MIRAGE_LAYER0_STATE_PROBE
            require(state->begin(position), "cannot begin isolated state observation");
#endif
            session.run(1);
            require(session.snapshot().position == position + 1 && !session.snapshot().poisoned,
                    "whole Plan did not complete exactly one step");
            std::vector<std::byte> result;
            const std::array<std::size_t, 3> sizes{12288, 309760, 8};
            for (std::size_t i = 0; i < sizes.size(); ++i) {
              const auto view = session.output(i);
              require(view.device != nullptr && view.bytes == sizes[i] &&
                      view.dtype == (i == 2 ? mirage::ScalarType::int64 : mirage::ScalarType::bf16),
                      "actual Plan output extent/type differs");
#ifndef MIRAGE_LAYER0_SEQUENCE_PROBE
              const auto begin = result.size(); result.resize(begin + view.bytes);
              check(cuMemcpyDtoH(result.data() + begin, reinterpret_cast<CUdeviceptr>(view.device), view.bytes),
                    "download actual ModelRuntime output");
#endif
            }
#ifdef MIRAGE_LAYER0_STATE_PROBE
            require(state->finish(), "layer0 state capture missing, duplicated, or failed");
            const auto* begin = static_cast<const std::byte*>(snapshot.data);
            result.insert(result.end(),begin,begin+probe::snapshot_bytes);
#endif
            sequence.insert(sequence.end(), result.begin(), result.end());
#ifdef MIRAGE_LAYER0_SEQUENCE_PROBE
            if (position == 0 || position == 63 || position == 64)
              std::cerr << "sequence_session=" << lifecycle << " replay=" << replay
                        << " position=" << position << " completed=true\n" << std::flush;
#endif
          }
          if (first.empty()) first = std::move(sequence);
          else require(first == sequence, "whole Plan reset/new-session output differs");
        }
      }
      require(runtime->snapshot().active_sessions == 0 &&
              runtime->snapshot().successful_steps == 4 * positions &&
              runtime->snapshot().failed_steps == 0 &&
              runtime->snapshot().reserved_session_bytes == reserved,
              "bounded ModelRuntime lifecycle counters differ");
      runtime.reset();
      const auto remaining = platform->snapshot();
      require(remaining.active_device_allocations == 0 && remaining.active_host_allocations == 0 &&
              remaining.active_device_bytes == 0 && remaining.active_host_bytes == 0 &&
              remaining.active_streams == 0 && remaining.active_events == 0,
              "platform-owned resources did not retire");
      std::cerr << "whole_plan_steps=" << 4 * positions
                << " reset_replays=2 sessions=2 platform_resources_retired=true\n";
#ifdef MIRAGE_LAYER0_SEQUENCE_PROBE
      std::cerr << "layer0_sequence_positions=65 state_copies_per_step=6 caller_event_drained=true\n";
#elif defined(MIRAGE_LAYER0_STATE_PROBE)
      std::cerr << "layer0_state_bytes=145920 state_copies_per_step=6 caller_event_drained=true\n";
#endif
    }
    std::cout.write(reinterpret_cast<const char*>(first.data()), first.size());
    std::cout.flush(); require(std::cout.good(), "cannot publish complete prefix outputs");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    std::_Exit(1);
  }
}
