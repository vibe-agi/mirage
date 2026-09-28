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
#ifdef MIRAGE_LAYER0_ATTENTION_OUTPUT_TP
#include "attention_output_tp_runtime.hpp"
#include "peer_connection.hpp"
#endif
#include <cuda.h>

#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>
#ifdef MIRAGE_LAYER0_INTERMEDIATE_PROBE
#include "intermediate_probe.hpp"
#elif defined(MIRAGE_LAYER0_STATE_PROBE)
#include "state_probe.hpp"
#endif
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
#include "producer_negative.hpp"
#endif

namespace model = mirage::model_runtime_candidate;
namespace native = mirage::backends::glm_moe_dsa_resident;
namespace gpu = model::cuda;
#ifdef MIRAGE_LAYER0_ATTENTION_OUTPUT_TP
namespace attention_tp = mirage::experiments::glm_moe_dsa::dual_node;
#endif
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
namespace negative = mirage::experiments::layer0_producer_negative;
#endif
namespace {
#ifdef MIRAGE_LAYER0_SEQUENCE_PROBE
// Fixed supplied-token qualification sequence from the already-frozen Worker.
// These constants belong only to this bounded experiment, never ModelRuntime.
constexpr unsigned positions = 65;
#else
constexpr unsigned positions = 1;
#endif
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
constexpr unsigned lifecycles = 1, replays = 1;
#elif defined(MIRAGE_LAYER0_TIMING)
constexpr unsigned lifecycles = 1, replays = 31;
#else
constexpr unsigned lifecycles = 2, replays = 2;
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
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
struct FaultStorage final {
  std::shared_ptr<PrimaryContext> context;
  CUdeviceptr scratch{};
  void* audit{};
  explicit FaultStorage(std::shared_ptr<PrimaryContext> owner) : context(std::move(owner)) {
    check(cuMemAlloc(&scratch, negative::cache_bytes), "allocate diagnostic scratch before activation");
    if (cuMemHostAlloc(&audit, negative::audit_bytes, 0) != CUDA_SUCCESS) {
      if (cuMemFree(scratch) != CUDA_SUCCESS) std::terminate();
      scratch = 0;
      throw std::runtime_error("allocate diagnostic pinned audit");
    }
  }
  ~FaultStorage() {
    const auto host = audit ? cuMemFreeHost(audit) : CUDA_SUCCESS;
    const auto device = scratch ? cuMemFree(scratch) : CUDA_SUCCESS;
    if (host != CUDA_SUCCESS || device != CUDA_SUCCESS) std::terminate();
  }
};
bool fault_set(void* pointer, std::int32_t value, void* stream) noexcept {
  return cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(pointer),
      static_cast<unsigned>(value), 1, static_cast<CUstream>(stream)) == CUDA_SUCCESS;
}
bool fault_copy(void* dest, const void* source, std::size_t bytes, void* stream) noexcept {
  return cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(dest), reinterpret_cast<CUdeviceptr>(source),
      bytes, static_cast<CUstream>(stream)) == CUDA_SUCCESS;
}
bool fault_drain(void* stream) noexcept { return cuStreamSynchronize(static_cast<CUstream>(stream)) == CUDA_SUCCESS; }
#endif
#ifdef MIRAGE_LAYER0_STATE_PROBE
#ifdef MIRAGE_LAYER0_INTERMEDIATE_PROBE
namespace probe = mirage::experiments::layer0_intermediate_probe;
#else
namespace probe = mirage::experiments::layer0_state_probe;
#endif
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
                  const std::shared_ptr<probe::Probe>& state
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
                  , const std::shared_ptr<negative::Injection>& injection = {}
#endif
                  ) {
  const auto input = std::make_shared<const Input>(Input{context->context,context});
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
  const auto inner = injection ? negative::inject(plugin,input,injection) :
      mirage::ResidentKernelBinding{plugin,input};
  const auto binding = probe::observe(inner.plugin,inner.activation_input,state);
#else
  const auto binding = probe::observe(plugin,
      input,state);
#endif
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
#ifdef MIRAGE_LAYER0_ATTENTION_OUTPUT_TP
std::uint16_t port(std::string_view text) {
  unsigned value{};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
              value >= 1024 && value <= 65535,
          "invalid attention-output TP2 port");
  return static_cast<std::uint16_t>(value);
}
#endif
}

int main(int argc, char** argv) {
  try {
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
    require(argc == 3 && std::endian::native == std::endian::little,
            "usage: layer0_producer_negative ACTUAL_ACTIVATION_MANIFEST CASE");
    const auto selected_case = negative::parse(argv[2]);
    const bool stops_before_sparse = selected_case == negative::Case::out_of_range_selected_id;
    bool expected_rejection = false;
#elif defined(MIRAGE_LAYER0_ATTENTION_OUTPUT_TP)
    require(argc == 12 && std::endian::native == std::endian::little,
            "usage: layer0_attention_output_tp ACTIVATION LOCAL_IP PEER_IP PORT "
            "HALF_CUBIN QUANT_CUBIN KEY DEPLOYMENT_HEX CONNECTION_HEX "
            "HALF_CUBIN_SHA256 QUANT_CUBIN_SHA256");
#else
    require(argc == 2 && std::endian::native == std::endian::little,
            "usage: layer0_native ACTUAL_ACTIVATION_MANIFEST");
#endif
    std::vector<std::byte> first;
    {
      auto context = std::make_shared<PrimaryContext>();
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
      auto fault_storage = std::make_shared<FaultStorage>(context);
      auto injection = std::make_shared<negative::Injection>(selected_case,
          negative::Storage{reinterpret_cast<void*>(fault_storage->scratch),
              std::span(static_cast<std::byte*>(fault_storage->audit),negative::audit_bytes),fault_storage},
          negative::DeviceOps{&fault_set,&capture_async,&fault_copy,&fault_drain});
#endif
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
#ifdef MIRAGE_LAYER0_INTERMEDIATE_PROBE
      add_observed<native::QueryRopeActivationInput>(registry, native::query_rope_plugin(), context, state);
#else
      add<native::QueryRopeActivationInput>(registry, native::query_rope_plugin(), context);
#endif
#ifdef MIRAGE_LAYER0_STATE_PROBE
      add_observed<native::IndexerSelectActivationInput>(registry, native::indexer_select_plugin(), context, state
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
          , injection
#endif
          );
#else
      add<native::IndexerSelectActivationInput>(registry, native::indexer_select_plugin(), context);
#endif
#ifdef MIRAGE_LAYER0_INTERMEDIATE_PROBE
      add_observed<native::SparseMlaActivationInput>(registry, native::sparse_mla_plugin(), context, state
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
          , injection
#endif
          );
#else
      add<native::SparseMlaActivationInput>(registry, native::sparse_mla_plugin(), context);
#endif
#ifdef MIRAGE_LAYER0_ATTENTION_OUTPUT_TP
      registry.register_resident_plugin(
          attention_tp::attention_output_tp_plugin(),
          std::make_shared<const attention_tp::AttentionOutputTpActivationInput>(
              attention_tp::AttentionOutputTpActivationInput{
                  context->context, context, argv[2], argv[3], port(argv[4]),
                  argv[5], argv[6], argv[7],
                  attention_tp::parse_digest(argv[10]),
                  attention_tp::parse_digest(argv[11]),
                  attention_tp::parse_digest(argv[8]),
                  attention_tp::parse_digest(argv[9])}));
#else
      add<native::AttentionOutputActivationInput>(registry, native::attention_output_plugin(), context);
#endif
#ifdef MIRAGE_LAYER0_STATE_PROBE
      add_observed<native::DenseFfnActivationInput>(registry, native::dense_ffn_plugin(), context, state);
#else
      add<native::DenseFfnActivationInput>(registry, native::dense_ffn_plugin(), context);
#endif
      add<native::LmHeadActivationInput>(registry, native::lm_head_plugin(), context);
      auto platform = std::make_shared<gpu::CudaExecutionPlatform>(gpu::make_cuda_runtime_api());
      auto runtime = model::activate_model_package(argv[1], registry, platform);
      const auto reserved = runtime->snapshot().reserved_session_bytes;
      for (unsigned lifecycle = 0; lifecycle < lifecycles; ++lifecycle) {
        auto session = runtime->open_session();
        require(session.input_count() == 2 && session.output_count() == 3,
                "bounded Plan input/output counts differ");
        for (unsigned replay = 0; replay < replays; ++replay) {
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
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
            try { session.run(1); }
            catch (const model::ModelRuntimeError& error) {
              require(stops_before_sparse && position == 64 &&
                      // The existing Runtime maps Plugin invalid_launch to
                      // unsupported_plugin; preserve that public error contract.
                      error.code() == model::ModelRuntimeErrorCode::unsupported_plugin &&
                      injection->evidence.preconsumer_rejected && injection->evidence.sparse_at_fault == 0 &&
                      session.snapshot().poisoned && session.snapshot().position == 64,
                      "not the expected experimental preconsumer rejection");
              expected_rejection = true;
              const auto* ids = static_cast<const std::byte*>(fault_storage->audit) + negative::ids_bytes;
              sequence.insert(sequence.end(),ids,ids+negative::ids_bytes);
              break; // incomplete p64 is NOT published as a normal observation
            }
#else
#ifdef MIRAGE_LAYER0_TIMING
            const auto step_started = std::chrono::steady_clock::now();
#endif
            session.run(1);
#ifdef MIRAGE_LAYER0_TIMING
            std::cerr << "layer0_step_ns="
                      << std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - step_started)
                             .count()
                      << '\n';
#endif
#endif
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
#ifdef MIRAGE_LAYER0_INTERMEDIATE_PROBE
            result.insert(result.end(),begin,begin+probe::frame_bytes(position));
#else
            result.insert(result.end(),begin,begin+probe::snapshot_bytes);
#endif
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
      const auto successful_steps = runtime->snapshot().successful_steps;
      const auto failed_steps = runtime->snapshot().failed_steps;
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
      require(expected_rejection == stops_before_sparse && successful_steps == positions - (stops_before_sparse ? 1U : 0U) &&
              failed_steps == (stops_before_sparse ? 1U : 0U), "negative step/rejection accounting differs");
      const auto evidence = injection->evidence;
      require(evidence.selector_calls == 65 && evidence.sparse_calls == successful_steps &&
              evidence.selector_at_fault == 1 && evidence.sparse_at_fault == (stops_before_sparse ? 0U : 1U) &&
              evidence.injections == (selected_case == negative::Case::control ? 0U : 1U) &&
              evidence.audit_parts == (stops_before_sparse ? 7U : 15U) && evidence.producer_pointer_matched &&
              evidence.failed == stops_before_sparse, "negative actual delegate/audit accounting differs");
      const auto* audit = static_cast<const std::byte*>(fault_storage->audit);
      first.insert(first.end(),audit,audit+negative::audit_bytes);
#else
      require(successful_steps == lifecycles * replays * positions && failed_steps == 0,
              "bounded ModelRuntime step counters differ");
#endif
      require(runtime->snapshot().active_sessions == 0 &&
              runtime->snapshot().reserved_session_bytes == reserved,
              "bounded ModelRuntime lifecycle counters differ");
      runtime.reset();
      const auto remaining = platform->snapshot();
      require(remaining.active_device_allocations == 0 && remaining.active_host_allocations == 0 &&
              remaining.active_device_bytes == 0 && remaining.active_host_bytes == 0 &&
              remaining.active_streams == 0 && remaining.active_events == 0,
              "platform-owned resources did not retire");
      std::cerr << "whole_plan_steps=" << successful_steps
                << " reset_replays=" << lifecycles * (replays - 1) << " sessions=" << lifecycles
                << " platform_resources_retired=true\n";
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
      std::cerr << "producer_negative={\"case\":\"" << negative::name(selected_case)
                << "\",\"position\":64,\"injections\":" << evidence.injections
                << ",\"selector_calls\":" << evidence.selector_calls << ",\"sparse_calls\":" << evidence.sparse_calls
                << ",\"selector_at_fault\":" << evidence.selector_at_fault << ",\"sparse_at_fault\":" << evidence.sparse_at_fault
                << ",\"selector_position\":" << evidence.selector_position << ",\"sparse_position\":" << evidence.sparse_position
                << ",\"audit_parts\":" << evidence.audit_parts << ",\"audit_bytes\":" << negative::audit_bytes
                << ",\"preconsumer_rejected\":" << (expected_rejection ? "true" : "false")
                << ",\"session_poisoned\":" << (expected_rejection ? "true" : "false")
                << ",\"failed_steps\":" << failed_steps << ",\"producer_pointer_matched\":true"
                << ",\"production_device_guard\":false,\"diagnostic_device_bytes\":" << negative::cache_bytes << "}\n";
#endif
#ifdef MIRAGE_LAYER0_INTERMEDIATE_PROBE
      std::cerr << "layer0_intermediate_positions=1,63,64 sequence_positions=65 caller_event_drained=true\n";
#elif defined(MIRAGE_LAYER0_SEQUENCE_PROBE)
      std::cerr << "layer0_sequence_positions=65 state_copies_per_step=6 caller_event_drained=true\n";
#elif defined(MIRAGE_LAYER0_STATE_PROBE)
      std::cerr << "layer0_state_bytes=145920 state_copies_per_step=6 caller_event_drained=true\n";
#endif
    }
#ifdef MIRAGE_LAYER0_PRODUCER_NEGATIVE
    std::cerr << "producer_negative_resources_retired=true caller_event_drained=true\n";
#endif
    std::cout.write(reinterpret_cast<const char*>(first.data()), first.size());
    std::cout.flush(); require(std::cout.good(), "cannot publish complete prefix outputs");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    std::_Exit(1);
  }
}
