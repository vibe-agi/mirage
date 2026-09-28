// Separate S5 experiment. Preserve the accepted normal binary/source unchanged.
// Only token/position enter ModelRuntime; no reference or replacement math.
#include "model_package_loader.hpp"
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "prefix3_producer_negative.hpp"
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
#include "mirage/backends/glm_moe_dsa_resident/plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/shared_plugin.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"
#include <cuda.h>
#include <nlohmann/json.hpp>

#include <array>
#include <bit>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>

namespace model = mirage::model_runtime_candidate;
namespace native = mirage::backends::glm_moe_dsa_resident;
namespace routed = mirage::backends::deepgemm_aot::routed;
namespace gpu = model::cuda;
namespace probe = mirage::experiments::prefix3_probe;
namespace negative = mirage::experiments::prefix3_producer_negative;
using Json = nlohmann::json;
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
void check(CUresult status, const char* message) { require(status == CUDA_SUCCESS, message); }
struct Context final {
  CUdevice device{};
  CUcontext context{};
  Context() {
    check(cuInit(0), "cuInit"); check(cuDeviceGet(&device, 0), "device");
    int major{}, minor{};
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "SM major");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "SM minor");
    require(major == 12 && minor == 1, "prefix3 negative requires sm_121");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain context");
    if (cuCtxPushCurrent(context) != CUDA_SUCCESS) {
      if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
      throw std::runtime_error("push context");
    }
  }
  ~Context() {
    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context ||
        cuCtxSynchronize() != CUDA_SUCCESS || cuCtxPopCurrent(&current) != CUDA_SUCCESS ||
        current != context || cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
struct Frame final {
  std::shared_ptr<Context> context;
  void* data{};
  Frame(std::shared_ptr<Context> owner, std::size_t bytes) : context(std::move(owner)) {
    check(cuMemHostAlloc(&data, bytes, 0), "preallocate pinned observation");
  }
  ~Frame() { if (data && cuMemFreeHost(data) != CUDA_SUCCESS) std::terminate(); }
};
struct Storage final {
  Frame audit;
  CUdeviceptr stale{};
  explicit Storage(const std::shared_ptr<Context>& context) : audit(context, negative::audit_bytes) {
    check(cuMemAlloc(&stale, negative::ids_bytes), "preallocate retained p63 indices");
  }
  ~Storage() { if (stale && cuMemFree(stale) != CUDA_SUCCESS) std::terminate(); }
};
// Construct after Runtime: even unexpected exceptions drain before destroying
// Runtime/Plugins and before freeing either pinned frame or retained device row.
struct DrainOnExit final {
  std::shared_ptr<Context> context;
  ~DrainOnExit() { if (cuCtxSynchronize() != CUDA_SUCCESS) std::terminate(); }
};
bool copy_host(void* host, const void* device, std::size_t bytes, void* stream) noexcept {
  return cuMemcpyDtoHAsync(host, reinterpret_cast<CUdeviceptr>(device), bytes,
      static_cast<CUstream>(stream)) == CUDA_SUCCESS;
}
bool copy_device(void* destination, const void* source, std::size_t bytes, void* stream) noexcept {
  return cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(destination),
      reinterpret_cast<CUdeviceptr>(source), bytes, static_cast<CUstream>(stream)) == CUDA_SUCCESS;
}

// Actual native callback entry, BELOW the unmodified Probe and the injection.
// This is not a counter inferred from the outer observer's rejection status.
struct SparseCalls final { std::array<unsigned, 65> layer3{}; };
struct SparseActivation final {
  mirage::ResidentKernelPluginV1 plugin;
  std::shared_ptr<const native::SparseMlaActivationInput> input;
  std::shared_ptr<SparseCalls> calls;
};
struct SparseInstance final {
  SparseActivation activation;
  void* native{};
  ~SparseInstance() { if (native) activation.plugin.destroy(native); }
};
void* sparse_create(const void* opaque, const mirage::ResidentNodeDescriptorV1* const* nodes,
                    std::size_t count, const char** reason) noexcept {
  try {
    const auto* input = static_cast<const SparseActivation*>(opaque);
    if (!input || !input->input || !input->calls) return nullptr;
    auto instance = std::make_unique<SparseInstance>(SparseInstance{*input, nullptr});
    instance->native = input->plugin.create(input->input.get(), nodes, count, reason);
    return instance->native ? instance.release() : nullptr;
  } catch (...) { return nullptr; }
}
void sparse_destroy(void* opaque) noexcept { delete static_cast<SparseInstance*>(opaque); }
std::int32_t sparse_launch(void* opaque, const mirage::ResidentLaunchV1* request) noexcept {
  const auto* instance = static_cast<const SparseInstance*>(opaque);
  if (!instance || !request || !request->descriptor || !request->descriptor->operation_id || request->position >= 65)
    return negative::invalid_launch;
  if (std::string_view(request->descriptor->operation_id) == "layer.3.sparse_attention")
    ++instance->activation.calls->layer3[request->position];
  return instance->activation.plugin.launch(instance->native, request);
}
void register_observed(mirage::KernelRegistry& registry, const mirage::ResidentKernelPluginV1& plugin,
          std::shared_ptr<const void> owner, const std::shared_ptr<probe::Probe>& observer,
          const std::shared_ptr<negative::Injection>& injection) {
  auto wrapped = negative::inject(plugin, std::move(owner), observer, injection);
  registry.register_resident_plugin(wrapped.plugin, wrapped.activation_input);
}
template<class Input>
void add(mirage::KernelRegistry& registry, const mirage::ResidentKernelPluginV1& plugin,
         const std::shared_ptr<Context>& context, const std::shared_ptr<probe::Probe>& observer,
         const std::shared_ptr<negative::Injection>& injection) {
  register_observed(registry, plugin, std::make_shared<const Input>(Input{context->context, context}), observer, injection);
}
Json endpoint(const probe::Endpoint& value) {
  return {{"pointer", value.pointer}, {"bytes", value.bytes}, {"order", value.order},
      {"stream", value.stream}, {"epoch", value.epoch}, {"position", value.position},
      {"session_id", value.session_id}, {"buffer_id", value.buffer_id}};
}
Json observation(const probe::Evidence& value) {
  return {{"lifecycle", 0}, {"replay", 0}, {"position", value.position}, {"epoch", value.epoch},
      {"session_id", value.session_id}, {"stream", value.stream}, {"launches", value.total_launches},
      {"resident_launches", value.resident_launches}, {"routed_launches", value.routed_launches},
      {"copies", value.copies}, {"shared_captures", value.shared_captures},
      {"producer", endpoint(value.producer)}, {"consumer", endpoint(value.consumer)},
      {"producer_recorded", value.producer_recorded}, {"consumer_recorded", value.consumer_recorded},
      {"failed", value.failed}};
}
Json injection_evidence(const negative::Evidence& e) {
  Json captures = Json::array();
  for (const auto& c : e.captures) captures.push_back(endpoint(c));
  return {{"captures", captures}, {"completed_positions", e.completed_positions},
      {"audit_mask", e.audit_mask}, {"injections", e.injections}, {"stream", e.stream},
      {"p63_layer2", e.p63_layer2}, {"p64_layer1", e.p64_layer1}, {"p64_layer2", e.p64_layer2},
      {"submitted", e.submitted}, {"session_id", e.session_id}, {"epoch", e.epoch},
      {"delegate_status", e.delegate_status}, {"submitted_to_probe", e.submitted_to_probe},
      {"probe_rejected", e.probe_rejected}, {"stale_copied", e.stale_copied},
      {"callback_failed", e.callback_failed}, {"failed", e.failed}, {"finished", e.finished},
      {"audit_ready", e.audit_ready}};
}
void publish(std::span<const std::byte> bytes) {
  std::cout.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  std::cout.flush(); require(std::cout.good(), "cannot preserve negative raw evidence");
}
} // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 6 && std::endian::native == std::endian::little,
        "usage: prefix3_negative ACTIVATION ROUTED_ROOT W13_ROOT W2_ROOT control|wrong_predecessor|stale_buffer");
    const std::string_view selected(argv[5]);
    require(selected == "control" || selected == "wrong_predecessor" || selected == "stale_buffer", "unknown case");
    const auto kind = selected == "control" ? negative::Case::control :
        selected == "wrong_predecessor" ? negative::Case::wrong_predecessor : negative::Case::stale_buffer;
    const unsigned positions = kind == negative::Case::control ? 65 : 64;
    Json result;
    {
      auto context = std::make_shared<Context>();
      Frame frame(context, probe::frame_bytes);
      auto storage = std::make_shared<Storage>(context);
      const auto separate = [&](const void* pointer, std::size_t bytes) {
        return negative::detail::range(pointer, bytes) &&
            !negative::detail::overlaps(frame.data, probe::frame_bytes, pointer, bytes);
      };
      require(negative::detail::range(frame.data, probe::frame_bytes) &&
          separate(storage->audit.data, negative::audit_bytes) &&
          separate(reinterpret_cast<void*>(storage->stale), negative::ids_bytes), "Probe/audit/stale storage overlap");
      auto observer = std::make_shared<probe::Probe>(
          std::span(static_cast<std::byte*>(frame.data), probe::frame_bytes), &copy_host);
      auto injection = std::make_shared<negative::Injection>(kind,
          negative::Storage{reinterpret_cast<void*>(storage->stale),
              {static_cast<std::byte*>(storage->audit.data), negative::audit_bytes}, storage},
          negative::DeviceOps{&copy_device, &copy_host});
      auto calls = std::make_shared<SparseCalls>();
      mirage::KernelRegistry registry;
      add<native::TokenIoActivationInput>(registry, native::token_io_plugin(), context, observer, injection);
      add<native::NormActivationInput>(registry, native::norm_plugin(), context, observer, injection);
      add<native::QkvAActivationInput>(registry, native::qkv_a_plugin(), context, observer, injection);
      add<native::KwActivationInput>(registry, native::kw_plugin(), context, observer, injection);
      add<native::NormRopeActivationInput>(registry, native::norm_rope_plugin(), context, observer, injection);
      add<native::QbActivationInput>(registry, native::q_b_plugin(), context, observer, injection);
      add<native::LatentBmmActivationInput>(registry, native::latent_bmm_plugin(), context, observer, injection);
      add<native::QueryRopeActivationInput>(registry, native::query_rope_plugin(), context, observer, injection);
      add<native::IndexerSelectActivationInput>(registry, native::indexer_select_plugin(), context, observer, injection);
      auto sparse = native::sparse_mla_plugin();
      sparse.create = &sparse_create; sparse.destroy = &sparse_destroy; sparse.launch = &sparse_launch;
      register_observed(registry, sparse, std::make_shared<const SparseActivation>(SparseActivation{
          native::sparse_mla_plugin(), std::make_shared<const native::SparseMlaActivationInput>(
              native::SparseMlaActivationInput{context->context, context}), calls}), observer, injection);
      add<native::AttentionOutputActivationInput>(registry, native::attention_output_plugin(), context, observer, injection);
      add<native::DenseFfnActivationInput>(registry, native::dense_ffn_plugin(), context, observer, injection);
      add<native::LmHeadActivationInput>(registry, native::lm_head_plugin(), context, observer, injection);
      add<native::RouterActivationInput>(registry, native::resident_plugin(), context, observer, injection);
      register_observed(registry, native::shared_expert_plugin(),
          std::make_shared<const native::SharedExpertActivationInput>(native::SharedExpertActivationInput{
              {argv[3], argv[4]}, context->context, context, &probe::shared_callback, observer}), observer, injection);
      auto expert = probe::observe_routed(routed::routed_m1_plugin(),
          std::make_shared<const routed::RoutedM1ActivationInput>(routed::RoutedM1ActivationInput{
              argv[2], context->context, context}), observer);
      registry.register_routed_expert_plugin(expert.plugin, expert.activation_input);
      auto platform = std::make_shared<gpu::CudaExecutionPlatform>(gpu::make_cuda_runtime_api());
      auto runtime = model::activate_model_package(argv[1], registry, platform);
      DrainOnExit drain{context};
      const auto reserved = runtime->snapshot().reserved_session_bytes;
      bool expected_rejection = false;
      {
        auto session = runtime->open_session();
        require(session.input_count() == 2 && session.output_count() == 3 && session.snapshot().position == 0,
            "negative requires actual empty-KV Session and unchanged public ports");
        for (unsigned position = 0; position < 65; ++position) {
          require(session.snapshot().position == position, "negative history is not sequential");
          const std::array<std::int64_t, 2> inputs{42 + static_cast<std::int64_t>(position), position};
          for (std::size_t i = 0; i < inputs.size(); ++i) {
            auto view = session.input(i);
            require(view.device && view.bytes == 8 && view.dtype == mirage::ScalarType::int64 &&
                view.rank == 1 && view.shape[0] == 1 && view.element_strides[0] == 1, "input port differs");
            check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(view.device), &inputs[i], 8), "upload token/position only");
          }
          check(cuCtxSynchronize(), "finish uploads before Session stream");
          require(observer->begin(position), "negative observation begin failed");
          try {
            session.run(1);
          } catch (const model::ModelRuntimeError& error) {
            // invalid_launch is translated to unsupported_plugin by the actual
            // Runtime. A launch_failure/I/O/CUDA error is NOT this expected edge.
            require(kind != negative::Case::control && position == 64 &&
                error.code() == model::ModelRuntimeErrorCode::unsupported_plugin &&
                injection->evidence().probe_rejected && session.snapshot().poisoned &&
                session.snapshot().position == 64 && calls->layer3[64] == 0,
                "unexpected negative execution failure");
            expected_rejection = true;
            break;
          }
          require(session.snapshot().position == position + 1 && !session.snapshot().poisoned && observer->finish(),
              "negative history did not execute the complete Plan");
          publish({static_cast<const std::byte*>(frame.data), probe::frame_bytes});
          std::cerr << "prefix3_negative_step=" << observation(observer->evidence()).dump() << '\n' << std::flush;
        }
        // Independently drain CUDA before attesting the injection's metadata or
        // reading its async copies; finish_after_drain itself is not a drain.
        check(cuCtxSynchronize(), "negative final actual CUDA drain");
        require(injection->finish_after_drain(true), "injection metadata incomplete after drain");
        require(expected_rejection == (kind != negative::Case::control), "missing expected Probe rejection");
        for (unsigned p = 0; p < 65; ++p)
          require(calls->layer3[p] == (p < positions ? 1U : 0U), "actual native sparse callback count differs");
        publish({static_cast<const std::byte*>(storage->audit.data), negative::audit_bytes});
        result = {{"schema_version", 1}, {"kind", "prefix3-producer-negative-execution"}, {"case", selected},
            {"complete_positions", positions}, {"frame_bytes", probe::frame_bytes},
            {"audit_offset", positions * probe::frame_bytes}, {"audit_bytes", negative::audit_bytes},
            {"raw_bytes", positions * probe::frame_bytes + negative::audit_bytes},
            {"raw_layout", "complete-prefix-frames,then-four-index-audit-rows"},
            {"runtime_error", expected_rejection ? Json("unsupported_plugin") : Json(nullptr)},
            {"session_poisoned", session.snapshot().poisoned}, {"session_position", session.snapshot().position},
            {"injection", injection_evidence(injection->evidence())},
            {"last_probe", observation(observer->evidence())}, {"native_sparse_calls", calls->layer3},
            {"actual_cuda_drained", true}, {"supplied_tokens_only", true},
            {"complete_C4", false}, {"numerical_gate_passed", false},
            {"production_content_guard", false}};
      }
      const auto final = runtime->snapshot();
      require(final.successful_steps == positions && final.failed_steps == (expected_rejection ? 1U : 0U) &&
          final.active_sessions == 0 && final.reserved_session_bytes == reserved, "negative lifecycle counters differ");
      result["successful_steps"] = final.successful_steps;
      result["failed_steps"] = final.failed_steps;
      runtime.reset();
      const auto remaining = platform->snapshot();
      require(remaining.active_device_allocations == 0 && remaining.active_host_allocations == 0 &&
          remaining.active_device_bytes == 0 && remaining.active_host_bytes == 0 &&
          remaining.active_streams == 0 && remaining.active_events == 0, "negative platform resources did not retire");
      result["platform_resources_retired"] = true;
    }
    // Only published after all owned CUDA/Plugin/observation resources retire.
    std::cerr << "prefix3_producer_negative_execution=" << result.dump() << '\n' << std::flush;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "prefix3_producer_negative_failed=" << error.what() << '\n' << std::flush;
    return 1;
  }
}
