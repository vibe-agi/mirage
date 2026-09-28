// Private GLM-family bring-up entry. The loaded Package defines the whole Plan;
// There is no supplied hidden state or checkpoint reader. Optional private
// readback observes the same native launches without changing the Runtime.
#if defined(MIRAGE_FULL_TARGET_LM_HEAD_TP) && \
    !defined(MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP)
#error "The bounded LM-head TP gate is measured only on top of O-projection TP"
#endif
#if defined(MIRAGE_FULL_TARGET_REMOTE_SHARED) && \
    (!defined(MIRAGE_FULL_TARGET_OWNER_DISPATCH) || \
     !defined(MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP) || \
     !defined(MIRAGE_FULL_TARGET_LM_HEAD_TP))
#error "Remote shared is measured only on the accepted Owner+O+LM baseline"
#endif
#if defined(MIRAGE_FULL_TARGET_SHARED_TAIL) && \
    (!defined(MIRAGE_FULL_TARGET_OWNER_DISPATCH) || \
     !defined(MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP) || \
     !defined(MIRAGE_FULL_TARGET_LM_HEAD_TP))
#error "Shared tail is measured only on the accepted Owner+O+LM baseline"
#endif
#if defined(MIRAGE_FULL_TARGET_SHARED_TAIL) && \
    defined(MIRAGE_FULL_TARGET_REMOTE_SHARED)
#error "Shared tail and remote shared are separate experiments"
#endif
#include "generation.hpp"
#include "options.hpp"
#include "descriptor_preflight.hpp"
#include "observation.hpp"
#include "capture_files.hpp"
#include "sha256.hpp"
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
#include "cluster_store.hpp"
#if defined(MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP) || \
    defined(MIRAGE_FULL_TARGET_LM_HEAD_TP)
#include "peer_connection.hpp"
#endif
#ifdef MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP
#include "attention_output_tp_runtime.hpp"
#endif
#ifdef MIRAGE_FULL_TARGET_LM_HEAD_TP
#include "lm_head_tp_runtime.hpp"
#endif
#ifdef MIRAGE_FULL_TARGET_REMOTE_SHARED
#include "remote_shared_runtime.hpp"
#endif
#ifdef MIRAGE_FULL_TARGET_SHARED_TAIL
#include "shared_overlap_runtime.hpp"
#endif
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
#error "Local-lease resource tracing is not an owner-local cluster ledger"
#endif
#endif
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
#include "resource_audit.hpp"
#include <nvtx3/nvToolsExt.h>
#endif
#ifdef MIRAGE_FULL_TARGET_TEXT_FRONTEND
#include "text_input.hpp"
#endif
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
#include "mirage/backends/glm_moe_dsa_resident/plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/shared_plugin.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"
#include <cuda.h>
#include <nlohmann/json.hpp>

#include <bit>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace gen = mirage::experiments::full_target_runtime;
namespace model = mirage::model_runtime_candidate;
namespace native = mirage::backends::glm_moe_dsa_resident;
namespace routed = mirage::backends::deepgemm_aot::routed;
namespace gpu = model::cuda;
namespace obs = gen::observation;
using Json = nlohmann::json;
namespace {
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
namespace dual = mirage::experiments::glm_moe_dsa::dual_node;
#ifdef MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP
struct AttentionTpInputs final {
  std::string local_ip, peer_ip;
  std::uint16_t port{};
  std::filesystem::path half_cubin, quant_cubin, key;
  mirage::expert_transport::Digest half_cubin_sha256{}, quant_cubin_sha256{};
  mirage::expert_transport::Digest deployment{}, connection{};
  std::uint32_t first_layer{}, layer_count{};
};
#endif
#ifdef MIRAGE_FULL_TARGET_LM_HEAD_TP
struct LmHeadTpInputs final {
  std::string local_ip, peer_ip;
  std::uint16_t port{};
  std::filesystem::path key;
  mirage::expert_transport::Digest deployment{}, connection{};
};
#endif
struct ClusterInputs {
  std::filesystem::path deployment, key;
#ifdef MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP
  AttentionTpInputs attention_tp;
#endif
#ifdef MIRAGE_FULL_TARGET_LM_HEAD_TP
  LmHeadTpInputs lm_head_tp;
#endif
};
constexpr auto observation_mode = obs::RoutedObservation::owner_dispatch;
// Observe the real logical Store call. Owner addresses remain in each owner's
// separate ledger; the ordinary Plugin binding is only used for admission.
class ObservedCluster final : public model::ExpertStorePort {
 public:
  ObservedCluster(std::shared_ptr<dual::ClusterStore> store, std::shared_ptr<obs::Probe> probe)
      : store_(std::move(store)), probe_(std::move(probe)) {}
  model::ExpertStoreContract contract() const noexcept override { return store_->contract(); }
  void validate_routed_node(const mirage::ResidentNodeDescriptorV1& node,
                           const mirage::RoutedDomainDescriptorV1& domain) const override {
    store_->validate_routed_node(node, domain);
  }
  void dispatch_routed(std::size_t slot, const model::RoutedDispatch& r,
                       const std::atomic_bool& cancel) override {
    if (probe_ && !probe_->before_dispatch(&r.launch, r.domain, r.route_ids, r.workspace_bytes))
      throw std::runtime_error("full-Target logical dispatch observation rejected");
    try {
      store_->dispatch_routed(slot, r, cancel);
      if (probe_ && !probe_->after_dispatch(&r.launch, r.domain, r.route_ids, r.workspace_bytes))
        throw std::runtime_error("full-Target logical dispatch completion rejected");
    } catch (...) { if (probe_) probe_->poison(); throw; }
  }
  void release(std::size_t slot) noexcept override { store_->release(slot); }
  void shutdown() noexcept override { store_->shutdown(); }
 private:
  std::shared_ptr<dual::ClusterStore> store_;
  std::shared_ptr<obs::Probe> probe_;
};
#else
constexpr auto observation_mode = obs::RoutedObservation::local_plugin;
#endif
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
#if defined(MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP) || \
    defined(MIRAGE_FULL_TARGET_LM_HEAD_TP)
std::uint32_t parse_u32(std::string_view text, const char* message) {
  std::uint32_t value{};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size(),
          message);
  return value;
}
std::uint16_t parse_port(std::string_view text, const char* message) {
  const auto value = parse_u32(text, message);
  require(value >= 1024 && value <= 65535, message);
  return static_cast<std::uint16_t>(value);
}
#endif
void check(CUresult result, const char* message) { require(result == CUDA_SUCCESS, message); }
Json load_activation_plan(const gen::Options& options) {
  return options.activation_sha256
      ? gen::load_capture_plan(options.activation, *options.activation_sha256)
      : gen::load_capture_plan(options.activation);
}
struct Context final {
  CUdevice device{};
  CUcontext context{};
  Context() {
    check(cuInit(0), "cuInit"); check(cuDeviceGet(&device, 0), "cuDeviceGet");
    int major{}, minor{};
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "SM major");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "SM minor");
    require(major == 12 && minor == 1, "official Target entry requires sm_121");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
    if (cuCtxPushCurrent(context) != CUDA_SUCCESS) {
      if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
      throw std::runtime_error("push primary context");
    }
  }
  ~Context() {
    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context ||
        cuCtxSynchronize() != CUDA_SUCCESS || cuCtxPopCurrent(&current) != CUDA_SUCCESS ||
        current != context || cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
volatile std::sig_atomic_t stop_requested = 0;
void request_stop(int) noexcept { stop_requested = 1; }
struct Signals final {
  using Handler = void (*)(int);
  Handler interrupt{}, terminate{};
  Signals() {
    stop_requested = 0;
    interrupt = std::signal(SIGINT, &request_stop);
    require(interrupt != SIG_ERR, "install SIGINT handler");
    terminate = std::signal(SIGTERM, &request_stop);
    if (terminate == SIG_ERR) {
      if (std::signal(SIGINT, interrupt) == SIG_ERR) std::terminate();
      throw std::runtime_error("install SIGTERM handler");
    }
  }
  ~Signals() {
    if (std::signal(SIGINT, interrupt) == SIG_ERR || std::signal(SIGTERM, terminate) == SIG_ERR)
      std::terminate();
  }
};
bool write_i64(void*, void* target, std::int64_t value) noexcept {
  return cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(target), &value, sizeof(value)) == CUDA_SUCCESS;
}
bool read_i64(void*, const void* source, std::int64_t* value) noexcept {
  return cuMemcpyDtoH(value, reinterpret_cast<CUdeviceptr>(source), sizeof(*value)) == CUDA_SUCCESS;
}
bool synchronize_inputs(void*) noexcept { return cuCtxSynchronize() == CUDA_SUCCESS; }
bool cancelled(void*) noexcept { return stop_requested != 0; }
bool copy_async(void* host, const void* device, std::size_t bytes, void* stream) noexcept {
  return cuMemcpyDtoHAsync(host, reinterpret_cast<CUdeviceptr>(device), bytes,
                           static_cast<CUstream>(stream)) == CUDA_SUCCESS;
}
struct Frame final {
  std::shared_ptr<Context> context;
  void* data{};
  std::size_t bytes;
  Frame(std::shared_ptr<Context> owner, std::size_t count) : context(std::move(owner)), bytes(count) {
    require(bytes && bytes <= 16 * 1024 * 1024, "capture frame exceeds the private host bound");
    check(cuMemHostAlloc(&data, bytes, 0), "preallocate pinned full-Target observation frame");
  }
  ~Frame() { if (data && cuMemFreeHost(data) != CUDA_SUCCESS) std::terminate(); }
  Frame(const Frame&) = delete;
  Frame& operator=(const Frame&) = delete;
};
const char* dtype_name(mirage::ScalarType type) {
  switch (type) {
    case mirage::ScalarType::bf16: return "BF16";
    case mirage::ScalarType::uint8: return "U8";
    case mirage::ScalarType::int32: return "I32";
    case mirage::ScalarType::int64: return "I64";
    case mirage::ScalarType::fp32: return "F32";
    default: throw std::runtime_error("unmapped private observation dtype");
  }
}
Json capture_layout(const obs::ObservationSpec& spec) {
  Json roles = Json::array();
  for (const auto& role : spec.roles()) {
    require(role.rank && role.rank <= 4, "invalid observation rank");
    roles.push_back({{"layer", role.layer}, {"role", role.name}, {"buffer_id", role.buffer_id},
        {"offset", role.offset}, {"bytes", role.bytes}, {"dtype", dtype_name(role.dtype)},
        {"shape", std::vector<std::int64_t>(role.shape.begin(), role.shape.begin() + role.rank)},
        {"element_strides", std::vector<std::int64_t>(role.element_strides.begin(), role.element_strides.begin() + role.rank)}});
  }
  return {{"plan_sha256", "f045aa815ddbaeaec2570ae59371eb140808f9738d0107f7a6cc8d4193ffd9d7"},
          {"node_count", spec.node_count()}, {"roles", roles},
          {"excluded_reference_roles", {"tail.final_residual"}},
          {"scope", "actual native ports; complete layer states, Router IDs, caches and tail; no reference inputs"}};
}
std::size_t capture_budget(const gen::Options& options) {
  // One fixed host/disk budget for this diagnostic, not a model capacity limit.
  require(!options.prompt_ids.empty() && options.prompt_ids.size() <= 128 &&
          options.max_new_tokens && options.max_new_tokens <= 128 && options.reset_replays <= 32,
          "invalid private capture generation budget");
  const auto one = options.prompt_ids.size() + options.max_new_tokens - 1;
  require(one <= 128 && options.reset_replays + 1 <= 128 / one,
          "private capture exceeds 128 complete forwards including reset replays");
  return one * (options.reset_replays + 1);
}
Json capture_endpoint(const obs::Endpoint& endpoint) {
  return {{"pointer", endpoint.pointer}, {"stream", endpoint.stream}, {"bytes", endpoint.bytes},
          {"node", endpoint.node}, {"epoch", endpoint.epoch}, {"position", endpoint.position},
          {"session_id", endpoint.session_id}};
}
// Only the existing DeviceIo completion seam writes evidence. Plugin callbacks
// enqueue copies on the actual launch stream; they never write files or allocate.
// All members outlive Registry/Runtime/Session drains, including failed forwards.
struct Capture final {
  obs::ObservationSpec spec;
  Frame frame;
  std::shared_ptr<obs::Probe> observer;
  gen::CaptureFiles files;
  const gen::Progress& current;
  std::size_t replay{};
  std::exception_ptr failure;
  Capture(const gen::Options& options, const std::shared_ptr<Context>& context, const gen::Progress& progress)
      : spec(obs::make_observation_spec(load_activation_plan(options))),
        frame(context, spec.frame_bytes()),
        observer(std::make_shared<obs::Probe>(spec, std::span(static_cast<std::byte*>(frame.data), frame.bytes), &copy_async,
                                             observation_mode)),
        files(*options.capture_dir, frame.bytes, capture_budget(options), capture_layout(spec)), current(progress) {}
  static bool sync(void* opaque) noexcept {
    auto& self = *static_cast<Capture*>(opaque);
    if (!synchronize_inputs(nullptr) || self.failure) return false;
    return self.observer->begin(self.current.next_position);
  }
  static bool read(void* opaque, const void* source, std::int64_t* value) noexcept {
    auto& self = *static_cast<Capture*>(opaque);
    if (!read_i64(nullptr, source, value)) { self.observer->poison(); return false; }
    try {
      // generate() reaches this callback only after session.run(1) completed,
      // including every observation copy on the original completion stream.
      require(self.observer->finish() && !self.current.steps.empty(), "incomplete full-Target observation");
      const auto& step = self.current.steps.back();
      const auto& evidence = self.observer->evidence();
      require(evidence.complete && !evidence.failed && evidence.position == step.position &&
              self.current.next_position == step.position + 1, "capture is not the completed actual forward");
      Json routes = Json::array(), edges = Json::array();
      require(evidence.consumed_routes == evidence.routed.size(), "incomplete consumed-route trace");
      for (const auto& use : evidence.routed) {
        routes.push_back({{"node", use.node}, {"route_index", use.route_index}, {"layer_id", use.layer_id},
            {"expert_id", use.expert_id}, {"page_index", use.page_index}, {"generation", use.expected_generation},
            {"device_block", use.device_block}, {"block_bytes", use.block_bytes}});
      }
      for (const auto& edge : evidence.indexer_edges) {
        require(edge.observed, "missing actual indexer producer/consumer edge");
        edges.push_back({{"producer_node", edge.producer_node}, {"consumer_node", edge.consumer_node},
            {"producer", capture_endpoint(edge.producer)}, {"consumer", capture_endpoint(edge.consumer)}});
      }
      bool saw_greedy = false;
      for (const auto& role : self.observer->roles()) if (role.layer == -1 && role.name == "greedy") {
        require(!saw_greedy && role.bytes == sizeof(*value) && role.offset <= self.frame.bytes - sizeof(*value),
                "invalid captured greedy role");
        std::int64_t copied{};
        std::memcpy(&copied, static_cast<const std::byte*>(self.frame.data) + role.offset, sizeof(copied));
        require(copied == *value, "captured greedy differs from the actual feedback port");
        saw_greedy = true;
      }
      require(saw_greedy, "captured greedy is absent");
      Json metadata{{"replay", self.replay}, {"position", step.position}, {"input_token", step.input_token},
           {"phase", step.phase == gen::Phase::prefill ? "prefill" : "decode"}, {"greedy", *value},
           {"epoch", evidence.epoch}, {"session_id", evidence.session_id}, {"stream", evidence.stream},
           {"total_launches", evidence.total_launches}, {"resident_launches", evidence.resident_launches},
           {"routed_launches", evidence.routed_launches}, {"copies", evidence.copies},
           {"consumed_routes", routes}, {"indexer_edges", edges}};
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
      require(evidence.routed.empty() && evidence.consumed_routes == 0 && evidence.routed_launches == 0,
              "logical dispatch must not claim Head-local Expert leases");
      metadata["logical_dispatches"] = evidence.logical_dispatches;
      metadata["logical_routes"] = Json::array();
      for (const auto& use : evidence.logical_routes)
        metadata["logical_routes"].push_back({{"node", use.node}, {"route_index", use.route_index},
            {"layer_id", use.layer_id}, {"expert_id", use.expert_id}});
#endif
      self.files.write_frame(self.files.completed_frames(),
          std::span(static_cast<const std::byte*>(self.frame.data), self.frame.bytes), metadata);
      return true;
    } catch (...) {
      self.failure = std::current_exception(); self.observer->poison(); return false;
    }
  }
  Json snapshot() const {
    const auto& evidence = observer->evidence();
    Json out{{"completed_frames", files.completed_frames()}, {"frame_bytes", frame.bytes},
             {"node_count", spec.node_count()}, {"role_count", spec.roles().size()},
             {"last_observation", {{"position", evidence.position}, {"epoch", evidence.epoch},
                {"total_launches", evidence.total_launches}, {"resident_launches", evidence.resident_launches},
                {"routed_launches", evidence.routed_launches}, {"copies", evidence.copies},
                {"consumed_routes", evidence.consumed_routes}, {"failed", evidence.failed},
                {"complete", evidence.complete}}},
             {"numerical_gate_passed", false}, {"scope", "readback after each actual completed forward; not a reference Oracle"}};
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
    out["last_observation"]["logical_dispatches"] = evidence.logical_dispatches;
    out["last_observation"]["logical_routes"] = evidence.logical_routes.size();
#endif
    if (failure) {
      try { std::rethrow_exception(failure); }
      catch (const std::exception& error) { out["error"] = error.what(); }
      catch (...) { out["error"] = "non-standard capture error"; }
    }
    return out;
  }
};
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
// Reuse the existing native NVTX range convention only in the private resource
// target. A balanced range is not proof of a completed forward: ResourceAudit
// and ModelRuntime still independently check the actual completion/lifecycle.
class NativeRange final {
 public:
  explicit NativeRange(const char* name) noexcept { nvtxRangePushA(name); }
  ~NativeRange() noexcept { close(); }
  NativeRange(const NativeRange&) = delete;
  NativeRange& operator=(const NativeRange&) = delete;
  void close() noexcept { if (open_) { nvtxRangePop(); open_ = false; } }
 private:
  bool open_{true};
};
struct ResourceIo final {
  gen::ResourceAudit& audit;
  Capture* capture;
  const gen::Progress& current;
  std::size_t replay{};
  std::optional<NativeRange> forward;
  static bool sync(void* opaque) noexcept {
    auto& self = *static_cast<ResourceIo*>(opaque);
    if (self.forward) return false;
    const auto ready = self.capture ? Capture::sync(self.capture) : synchronize_inputs(nullptr);
    if (!ready || !self.audit.begin_forward(self.replay, self.current.next_position)) return false;
    self.forward.emplace("mirage.full.forward");
    return true;
  }
  static bool read(void* opaque, const void* source, std::int64_t* value) noexcept {
    auto& self = *static_cast<ResourceIo*>(opaque);
    if (!self.forward) return false;
    // The existing readback also persists a completed frame when enabled.
    // This range includes that diagnostic publication; it is not a GPU timer.
    const auto ready = self.capture ? Capture::read(self.capture, source, value)
                                    : read_i64(nullptr, source, value);
    self.forward.reset();
    // Failed readback balances NVTX but must never count as a completed step.
    return ready && self.audit.end_forward();
  }
};
#endif
template<class Input>
void register_native(mirage::KernelRegistry& registry, const mirage::ResidentKernelPluginV1& plugin,
                     const std::shared_ptr<Context>& context, const std::shared_ptr<obs::Probe>& observer) {
  auto input = std::make_shared<const Input>(Input{context->context, context});
  if (observer) {
    auto binding = obs::observe(plugin, std::move(input), observer);
    registry.register_resident_plugin(binding.plugin, binding.activation_input);
  } else registry.register_resident_plugin(plugin, std::move(input));
}
void register_all(mirage::KernelRegistry& registry, const gen::Options& options,
                  const std::shared_ptr<Context>& context, const std::shared_ptr<obs::Probe>& observer = {}
#ifdef MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP
                  , const AttentionTpInputs* attention_tp = nullptr
#endif
#ifdef MIRAGE_FULL_TARGET_LM_HEAD_TP
                  , const LmHeadTpInputs* lm_head_tp = nullptr
#endif
#ifdef MIRAGE_FULL_TARGET_REMOTE_SHARED
                  , std::shared_ptr<dual::RemoteSharedCoordinator> remote_shared = {}
#endif
#ifdef MIRAGE_FULL_TARGET_SHARED_TAIL
                  , std::shared_ptr<dual::SharedOverlapCoordinator> shared_tail = {}
#endif
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
                  , gen::ResourceAudit* resource_audit = nullptr
#endif
                  ) {
  register_native<native::TokenIoActivationInput>(registry, native::token_io_plugin(), context, observer);
  register_native<native::NormActivationInput>(registry, native::norm_plugin(), context, observer);
  register_native<native::QkvAActivationInput>(registry, native::qkv_a_plugin(), context, observer);
  register_native<native::KwActivationInput>(registry, native::kw_plugin(), context, observer);
  register_native<native::NormRopeActivationInput>(registry, native::norm_rope_plugin(), context, observer);
  register_native<native::QbActivationInput>(registry, native::q_b_plugin(), context, observer);
  register_native<native::LatentBmmActivationInput>(registry, native::latent_bmm_plugin(), context, observer);
  register_native<native::QueryRopeActivationInput>(registry, native::query_rope_plugin(), context, observer);
  register_native<native::IndexerSelectActivationInput>(registry, native::indexer_select_plugin(), context, observer);
  register_native<native::SparseMlaActivationInput>(registry, native::sparse_mla_plugin(), context, observer);
#ifdef MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP
  if (attention_tp != nullptr) {
    auto input = std::make_shared<const dual::AttentionOutputTpActivationInput>(
        dual::AttentionOutputTpActivationInput{
            context->context, context, attention_tp->local_ip,
            attention_tp->peer_ip, attention_tp->port,
            attention_tp->half_cubin, attention_tp->quant_cubin,
            attention_tp->key, attention_tp->half_cubin_sha256,
            attention_tp->quant_cubin_sha256, attention_tp->deployment,
            attention_tp->connection, attention_tp->first_layer,
            attention_tp->layer_count});
    if (observer) {
      auto binding = obs::observe(dual::attention_output_tp_plugin(),
                                  std::move(input), observer);
      registry.register_resident_plugin(binding.plugin,
                                        binding.activation_input);
    } else {
      registry.register_resident_plugin(dual::attention_output_tp_plugin(),
                                        std::move(input));
    }
  } else {
    register_native<native::AttentionOutputActivationInput>(
        registry, native::attention_output_plugin(), context, observer);
  }
#else
  register_native<native::AttentionOutputActivationInput>(registry, native::attention_output_plugin(), context, observer);
#endif
  register_native<native::DenseFfnActivationInput>(registry, native::dense_ffn_plugin(), context, observer);
#ifdef MIRAGE_FULL_TARGET_LM_HEAD_TP
  if (lm_head_tp != nullptr) {
    auto input = std::make_shared<const dual::LmHeadTpActivationInput>(
        dual::LmHeadTpActivationInput{
            context->context, context, lm_head_tp->local_ip,
            lm_head_tp->peer_ip, lm_head_tp->port, lm_head_tp->key,
            lm_head_tp->deployment, lm_head_tp->connection});
    if (observer) {
      auto binding = obs::observe(dual::lm_head_tp_plugin(), std::move(input),
                                  observer);
      registry.register_resident_plugin(binding.plugin,
                                        binding.activation_input);
    } else {
      registry.register_resident_plugin(dual::lm_head_tp_plugin(),
                                        std::move(input));
    }
  } else {
    register_native<native::LmHeadActivationInput>(
        registry, native::lm_head_plugin(), context, observer);
  }
#else
  register_native<native::LmHeadActivationInput>(registry, native::lm_head_plugin(), context, observer);
#endif
  register_native<native::RouterActivationInput>(registry, native::resident_plugin(), context, observer);
#ifdef MIRAGE_FULL_TARGET_REMOTE_SHARED
  auto shared = std::make_shared<const dual::RemoteSharedActivationInput>(
      dual::RemoteSharedActivationInput{std::move(remote_shared), nullptr, {}});
  if (observer) {
    auto shared_binding = obs::observe(dual::remote_shared_plugin(), std::move(shared), observer);
    registry.register_resident_plugin(shared_binding.plugin, shared_binding.activation_input);
  } else {
    registry.register_resident_plugin(dual::remote_shared_plugin(), std::move(shared));
  }
#elif defined(MIRAGE_FULL_TARGET_SHARED_TAIL)
  auto shared = std::make_shared<const dual::SharedOverlapActivationInput>(
      dual::SharedOverlapActivationInput{std::move(shared_tail), nullptr, {}});
  if (observer) {
    auto shared_binding = obs::observe(dual::shared_overlap_plugin(),
                                       std::move(shared), observer);
    registry.register_resident_plugin(shared_binding.plugin,
                                      shared_binding.activation_input);
  } else {
    registry.register_resident_plugin(dual::shared_overlap_plugin(),
                                      std::move(shared));
  }
#else
  auto shared = std::make_shared<const native::SharedExpertActivationInput>(native::SharedExpertActivationInput{
      {options.shared_w13_root, options.shared_w2_root}, context->context, context, nullptr, {}});
  if (observer) {
    auto shared_binding = obs::observe(native::shared_expert_plugin(), std::move(shared), observer);
    registry.register_resident_plugin(shared_binding.plugin, shared_binding.activation_input);
  } else {
    registry.register_resident_plugin(native::shared_expert_plugin(), std::move(shared));
  }
#endif
  auto expert = std::make_shared<const routed::RoutedM1ActivationInput>(routed::RoutedM1ActivationInput{
      options.routed_root, context->context, context});
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
  auto expert_binding = mirage::RoutedExpertKernelBinding{routed::routed_m1_plugin(), std::move(expert)};
#else
  auto expert_binding = observer ? obs::observe_routed(routed::routed_m1_plugin(), std::move(expert), observer)
      : mirage::RoutedExpertKernelBinding{routed::routed_m1_plugin(), std::move(expert)};
#endif
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
  if (resource_audit) expert_binding = resource_audit->observe(std::move(expert_binding));
#endif
  registry.register_routed_expert_plugin(expert_binding.plugin, expert_binding.activation_input);
}
Json descriptor_plan_stdin() {
  // Private F4 control-plane check, not an alternate Package loader. The exact
  // compiler Plan is frozen before Build; no fake index/hash or activation.
  constexpr auto plan_sha = "f045aa815ddbaeaec2570ae59371eb140808f9738d0107f7a6cc8d4193ffd9d7";
  constexpr std::size_t bound = 32 * 1024 * 1024;
  std::string raw;
  char block[4096];
  while (std::cin.read(block, sizeof(block)) || std::cin.gcount()) {
    const auto count = static_cast<std::size_t>(std::cin.gcount());
    require(count <= bound - raw.size(), "preflight Plan exceeds 32 MiB read bound");
    raw.append(block, count);
  }
  require(std::cin.eof() && !std::cin.bad(), "preflight Plan input failed");
  require(mirage::detail::sha256_hex(raw) == plan_sha, "stdin is not the frozen full compiler Plan");
  const auto plan = Json::parse(raw);
  auto context = std::make_shared<Context>();
  mirage::KernelRegistry registry;
  // No create callback executes, so no AOT root/Resident allocation is needed.
  register_all(registry, gen::Options{}, context);
  auto result = gen::preflight_descriptors(plan, registry);
  result["kind"] = "mirage-full-target-native-descriptor-preflight";
  result["plan_sha256"] = plan_sha;
  result["native_resident_callbacks"] = true;
  result["complete_target_qualified"] = false;
  return result;
}
Json progress(const gen::Progress& value) {
  Json steps = Json::array();
  for (const auto& step : value.steps) {
    steps.push_back({{"phase", step.phase == gen::Phase::prefill ? "prefill" : "decode"},
                     {"position", step.position}, {"input_token", step.input_token},
                     {"greedy", step.greedy_available ? Json(step.greedy) : Json(nullptr)},
                     {"elapsed_ns", step.greedy_available ? Json(step.elapsed_ns) : Json(nullptr)}});
  }
  const auto reason = value.stop_reason == gen::StopReason::eos ? "eos" :
      value.stop_reason == gen::StopReason::max_new_tokens ? "max_new_tokens" : "not_finished";
  return {{"completed", value.complete}, {"generated_ids", value.generated_ids}, {"steps", steps},
          {"prefill_steps", value.prefill_steps}, {"decode_steps", value.decode_steps},
          {"next_position", value.next_position}, {"vocab_size", value.vocab_size},
          {"admitted_max_positions", value.max_positions}, {"stop_reason", reason}};
}
Json runtime_snapshot(const model::ModelRuntimeSnapshot& s) {
  return {{"max_sessions", s.max_sessions}, {"active_sessions", s.active_sessions},
          {"reserved_session_bytes", s.reserved_session_bytes}, {"successful_steps", s.successful_steps},
          {"failed_steps", s.failed_steps}, {"cancellations", s.cancellations}};
}
bool empty(const gpu::CudaExecutionPlatformSnapshot& s) noexcept {
  return s.active_device_allocations == 0 && s.active_host_allocations == 0 &&
      s.active_device_bytes == 0 && s.active_host_bytes == 0 && s.active_streams == 0 && s.active_events == 0;
}
Json platform_snapshot(const gpu::CudaExecutionPlatformSnapshot& s) {
  return {{"active_device_allocations", s.active_device_allocations},
          {"active_host_allocations", s.active_host_allocations}, {"active_device_bytes", s.active_device_bytes},
          {"active_host_bytes", s.active_host_bytes}, {"active_streams", s.active_streams},
          {"active_events", s.active_events}, {"observed_platform_resources_retired", empty(s)},
          {"scope", "CudaExecutionPlatform only; excludes direct PackageRuntime/Driver allocations"}};
}
void execute_model(const gen::Options& options, gen::Progress& current, Json& report
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
                   , const ClusterInputs& cluster_inputs
#endif
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
                   , gen::ResourceAudit& resource_audit, NativeRange& activation_range
#endif
                   ) {
  const auto startup_begin = std::chrono::steady_clock::now();
  // A supplied identity is enforced even when readback is disabled for timing.
  // Capture enforces the same identity itself before creating its observation.
  if (options.activation_sha256 && !options.capture_dir)
    static_cast<void>(load_activation_plan(options));
  auto context = std::make_shared<Context>();
  auto platform = std::make_shared<gpu::CudaExecutionPlatform>(gpu::make_cuda_runtime_api());
#ifdef MIRAGE_FULL_TARGET_REMOTE_SHARED
  auto remote_shared = dual::RemoteSharedCoordinator::activate(
      {options.shared_w13_root, options.shared_w2_root}, context->context,
      context);
#endif
#ifdef MIRAGE_FULL_TARGET_SHARED_TAIL
  auto shared_tail = dual::SharedOverlapCoordinator::activate(
      {options.shared_w13_root, options.shared_w2_root}, context->context,
      context, 78);
#endif
  std::unique_ptr<Capture> capture;
  try {
    // Runtime and Registry both retire before the retained primary Context.
    if (options.capture_dir) capture = std::make_unique<Capture>(options, context, current);
    mirage::KernelRegistry registry;
    register_all(registry, options, context, capture ? capture->observer : nullptr
#ifdef MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP
                 , &cluster_inputs.attention_tp
#endif
#ifdef MIRAGE_FULL_TARGET_LM_HEAD_TP
                 , &cluster_inputs.lm_head_tp
#endif
#ifdef MIRAGE_FULL_TARGET_REMOTE_SHARED
                 , remote_shared
#endif
#ifdef MIRAGE_FULL_TARGET_SHARED_TAIL
                 , shared_tail
#endif
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
                 , &resource_audit
#endif
                 );
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
    std::shared_ptr<dual::ClusterStore> cluster;
    model::ExpertStoreFactory factory{dual::ClusterStore::additional_allocation_reserve,
        [&](std::unique_ptr<mirage::PackageRuntime> pool, const model::PlanSpec& plan,
            std::size_t index) -> std::shared_ptr<model::ExpertStorePort> {
          require(index == 0 && !cluster, "private full-Target cluster requires the one admitted Pool");
          cluster = std::make_shared<dual::ClusterStore>(std::move(pool), plan, options.activation,
              options.routed_root, cluster_inputs.deployment, cluster_inputs.key,
#ifdef MIRAGE_FULL_TARGET_SHARED_TAIL
              shared_tail
#else
              std::shared_ptr<dual::LocalOwnerTailHook>{}
#endif
#ifdef MIRAGE_FULL_TARGET_REMOTE_SHARED
              , remote_shared
#endif
              );
          return std::make_shared<ObservedCluster>(cluster, capture ? capture->observer : nullptr);
        }};
    auto runtime = model::activate_model_package(options.activation, registry, platform, &factory);
#else
    auto runtime = model::activate_model_package(options.activation, registry, platform);
#endif
#ifdef MIRAGE_FULL_TARGET_REMOTE_SHARED
    // The coordinator borrows ModelRuntime's stream. Retire its CUDA resources
    // before Runtime destroys that stream, including during exception unwind.
    struct RetireRemoteShared final {
      std::shared_ptr<dual::RemoteSharedCoordinator> coordinator;
      ~RetireRemoteShared() { coordinator->finish(); }
    } retire_remote_shared{remote_shared};
#endif
#ifdef MIRAGE_FULL_TARGET_SHARED_TAIL
    // The coordinator borrows Runtime's Resident pointers and stream. Retire
    // it before ModelRuntime destroys either, including exception unwind.
    struct RetireSharedTail final {
      std::shared_ptr<dual::SharedOverlapCoordinator> coordinator;
      ~RetireSharedTail() { coordinator->finish(); }
    } retire_shared_tail{shared_tail};
#endif
    std::size_t actual_forwards{};
    std::vector<std::int64_t> first_ids;
    try {
      auto session = runtime->open_session();
      report["model_startup_ns"] = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - startup_begin).count();
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
      ResourceIo resource_io{resource_audit, capture.get(), current, 0, {}};
      activation_range.close();
#endif
      for (std::size_t replay = 0; replay <= options.reset_replays; ++replay) {
        report["current_replay"] = replay;
        current = {};
        if (replay) { session.reset(); report["resets_completed"] = replay; }
        if (capture) capture->replay = replay;
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
        resource_io.replay = replay;
        gen::generate(session, {options.prompt_ids, options.eos_ids, options.max_new_tokens},
                      {&resource_io, &write_i64, &ResourceIo::read, &ResourceIo::sync, &cancelled}, current);
#else
        gen::generate(session, {options.prompt_ids, options.eos_ids, options.max_new_tokens},
                      {capture.get(), &write_i64, capture ? &Capture::read : &read_i64,
                       capture ? &Capture::sync : &synchronize_inputs, &cancelled}, current);
#endif
        actual_forwards += current.steps.size();
        report["executions"].push_back(progress(current));
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
        // Outside generation's timed forwards. Full-run counters are not
        // inferred from the bounded diagnostic tail, including after reset.
        report["owner_counters"].push_back(Json::parse(cluster->counters()));
#endif
        if (replay == 0) first_ids = current.generated_ids;
        else require(current.generated_ids == first_ids, "reset replay generated different IDs (not a reference Oracle)");
      }
    } catch (...) {
      // The local Session has already drained and released before this catch.
      report["runtime_after_session"] = runtime_snapshot(runtime->snapshot());
      throw;
    }
    const auto final = runtime->snapshot();
    report["runtime_after_session"] = runtime_snapshot(final);
    require(final.active_sessions == 0 && final.successful_steps == actual_forwards && final.failed_steps == 0,
            "actual ModelRuntime forward/lifecycle accounting differs");
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
    require(cluster != nullptr, "missing admitted full-Target cluster");
    cluster->finish();
    report["owner_dispatch"] = Json::parse(cluster->report());
    report["owner_counters_final"] = Json::parse(cluster->counters());
#endif
  } catch (...) {
    if (capture) report["capture"] = capture->snapshot();
    report["platform_after_runtime"] = platform_snapshot(platform->snapshot());
    throw;
  }
  if (capture) {
    report["capture"] = capture->snapshot();
    capture.reset();
    report["capture"]["pinned_frame_retired"] = true;
  }
  report["platform_after_runtime"] = platform_snapshot(platform->snapshot());
  require(empty(platform->snapshot()), "observed ExecutionPlatform resources did not retire");
}
void execute(const gen::Options& options, gen::Progress& current, Json& report
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
             , const ClusterInputs& cluster_inputs
#endif
             ) {
#ifdef MIRAGE_FULL_TARGET_RESOURCE_AUDIT
  NativeRange activation_range("mirage.full.activation");
  gen::ResourceAudit resource_audit(load_activation_plan(options), capture_budget(options));
  try {
    execute_model(options, current, report, resource_audit, activation_range);
  } catch (...) {
    // All Model/Plugin/Capture/Platform/Context owners are already unwound.
    // Only balance a failed activation range; do not manufacture completion.
    activation_range.close();
    report["resource_audit"] = resource_audit.finish();
    throw;
  }
  report["resource_audit"] = resource_audit.finish();
  require(report["resource_audit"].at("bounded_trace_healthy").get<bool>() &&
          report["resource_audit"].at("observed_resources_retired").get<bool>(),
          "actual direct-resource/I/O/Lease observation failed");
#elif defined(MIRAGE_FULL_TARGET_OWNER_DISPATCH)
  execute_model(options, current, report, cluster_inputs);
#else
  execute_model(options, current, report);
#endif
}
}  // namespace

int main(int argc, char** argv) {
  gen::Progress current;
  Json report{{"kind", "mirage-full-target-token-id-bringup"}, {"execution_completed", false},
              {"executions", Json::array()}, {"resets_completed", 0},
              {"numerical_gate_passed", false}, {"complete_target_qualified", false},
              {"complete_96gib_ledger", false},
              {"cancellation_scope", "cooperative between completed forwards; signal handler never calls CUDA"}};
  try {
    require(std::endian::native == std::endian::little, "native Target entry requires little-endian storage");
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
#ifdef MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP
#ifdef MIRAGE_FULL_TARGET_LM_HEAD_TP
    require(argc >= 21 && argc <= 41,
            "cluster O/LM TP2 entry requires both private endpoints then ordinary native arguments");
    ClusterInputs cluster_inputs{
        argv[1], argv[2],
        {argv[3], argv[4], parse_port(argv[5], "invalid attention-output TP2 port"),
         argv[6], argv[7], argv[8], dual::parse_digest(argv[11]),
         dual::parse_digest(argv[12]), dual::parse_digest(argv[9]),
         dual::parse_digest(argv[10]),
         parse_u32(argv[13], "invalid attention-output TP2 first layer"),
         parse_u32(argv[14], "invalid attention-output TP2 layer count")},
        {argv[15], argv[16], parse_port(argv[17], "invalid LM-head TP2 port"),
         argv[18], dual::parse_digest(argv[19]), dual::parse_digest(argv[20])}};
    constexpr int first_argument = 21;
    report["kind"] =
#ifdef MIRAGE_FULL_TARGET_REMOTE_SHARED
        "mirage-full-target-owner-dispatch-o-lm-remote-shared-bringup";
#elif defined(MIRAGE_FULL_TARGET_SHARED_TAIL)
        "mirage-full-target-owner-dispatch-o-lm-shared-tail-bringup";
#else
        "mirage-full-target-owner-dispatch-attention-output-lm-head-tp2-bringup";
#endif
#else
    require(argc >= 15 && argc <= 35,
            "cluster TP2 entry requires owner DEPLOYMENT KEY, TP endpoint/artifacts/identity/range, then ordinary native arguments");
    ClusterInputs cluster_inputs{
        argv[1], argv[2],
        {argv[3], argv[4], parse_port(argv[5], "invalid attention-output TP2 port"), argv[6], argv[7], argv[8],
         dual::parse_digest(argv[11]), dual::parse_digest(argv[12]),
         dual::parse_digest(argv[9]), dual::parse_digest(argv[10]),
         parse_u32(argv[13], "invalid attention-output TP2 first layer"),
         parse_u32(argv[14], "invalid attention-output TP2 layer count")}};
    constexpr int first_argument = 15;
    report["kind"] = "mirage-full-target-owner-dispatch-attention-output-tp2-bringup";
#endif
#else
    require(argc >= 3 && argc <= 23,
            "cluster entry requires DEPLOYMENT KEY then the ordinary native arguments");
    ClusterInputs cluster_inputs{argv[1], argv[2]};
    constexpr int first_argument = 3;
    report["kind"] = "mirage-full-target-owner-dispatch-bringup";
#endif
    require(!cluster_inputs.deployment.empty() && !cluster_inputs.key.empty(), "cluster input path is empty");
#else
    require(argc >= 1 && argc <= 21, "argument count exceeds bounded native entry");
    constexpr int first_argument = 1;
#endif
    if (argc == 2 && std::string_view(argv[1]) == "--descriptor-plan-stdin") {
      report["kind"] = "mirage-full-target-native-descriptor-preflight";
      report = descriptor_plan_stdin();
      std::cout << report.dump() << '\n';
      return report.at("accepted").get<bool>() ? 0 : 1;
    }
    std::vector<std::string_view> args;
    args.reserve(static_cast<std::size_t>(argc - first_argument));
    for (int i = first_argument; i != argc; ++i) args.emplace_back(argv[i]);
    auto options = gen::parse_options(args);
#ifdef MIRAGE_FULL_TARGET_TEXT_FRONTEND
    std::unique_ptr<gen::TextInput> text_input;
    if (options.text) {
      text_input = std::make_unique<gen::TextInput>(options.text->assets,
          options.text->metadata_sha256, options.text->prompt);
      options.prompt_ids.assign(text_input->prompt_ids().begin(), text_input->prompt_ids().end());
      options.eos_ids.assign(text_input->eos_ids().begin(), text_input->eos_ids().end());
      report["prompt_text"] = options.text->prompt;
      report["text_metadata_sha256"] = options.text->metadata_sha256;
      report["text_mode"] = "raw-completion; add_special_tokens=false; decode_skip_special_tokens=true";
    }
#else
    require(!options.text, "this binary has no native text library; use a text-enabled build or --prompt-ids");
#endif
    report["prompt_ids"] = options.prompt_ids;
    report["eos_ids"] = options.eos_ids;
    report["max_new_tokens"] = options.max_new_tokens;
    report["requested_reset_replays"] = options.reset_replays;
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
    // Diagnostic storage cannot fail halfway through an otherwise admitted
    // workload. Text has been tokenized, but no CUDA context/peer exists yet.
    const auto maximum=std::numeric_limits<std::size_t>::max();
    require(!options.prompt_ids.empty() && options.max_new_tokens &&
            options.prompt_ids.size()<=maximum-(options.max_new_tokens-1),
            "requested forward extent overflows");
    const auto one=options.prompt_ids.size()+(options.max_new_tokens-1);
    require(options.reset_replays<maximum && one<=maximum/(options.reset_replays+1),
            "requested replay extent overflows");
    dual::ClusterStore::validate_execution_capacity(cluster_inputs.deployment,
                                                    one*(options.reset_replays+1));
#endif
    Signals signals;
    execute(options, current, report
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
            , cluster_inputs
#endif
            );
#ifdef MIRAGE_FULL_TARGET_TEXT_FRONTEND
    if (text_input) {
      for (auto& execution : report["executions"]) {
        const auto ids = execution.at("generated_ids").get<std::vector<std::int64_t>>();
        execution["generated_text"] = text_input->decode(ids);
      }
      // Retire the native tokenizer before emitting a successful report.
      text_input.reset();
    }
#endif
    report["execution_completed"] = true;
    std::cout << report.dump() << '\n';
    return 0;
  } catch (const model::ModelRuntimeError& error) {
    report["error"] = error.what(); report["runtime_error_code"] = static_cast<unsigned>(error.code());
  } catch (const std::exception& error) { report["error"] = error.what(); }
  report["current_progress"] = progress(current);
#ifdef MIRAGE_FULL_TARGET_OWNER_DISPATCH
#ifdef MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP
#ifdef MIRAGE_FULL_TARGET_LM_HEAD_TP
  std::cerr << "cluster O/LM TP2 entry: prepend owner DEPLOYMENT KEY, O-projection TP arguments, then LM LOCAL_IP PEER_IP PORT KEY DEPLOYMENT_HEX CONNECTION_HEX to "
            << gen::usage << '\n';
#else
  std::cerr << "cluster TP2 entry: prepend owner DEPLOYMENT KEY and TP LOCAL_IP PEER_IP PORT HALF_CUBIN QUANT_CUBIN KEY DEPLOYMENT_HEX CONNECTION_HEX HALF_CUBIN_SHA256 QUANT_CUBIN_SHA256 FIRST_LAYER LAYER_COUNT to "
            << gen::usage << '\n';
#endif
#else
  std::cerr << "cluster entry: prepend DEPLOYMENT KEY to " << gen::usage << '\n';
#endif
#else
  std::cerr << gen::usage << '\n';
#endif
  std::cout << report.dump() << '\n';
  return 1;
}
