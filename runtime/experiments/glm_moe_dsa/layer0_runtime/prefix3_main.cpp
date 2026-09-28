// Bounded official prefix0..3: actual Package -> unchanged ModelRuntime.
// Token/position are the only model inputs. No checkpoint or reference reader.
#include "model_package_loader.hpp"
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "prefix3_probe.hpp"
#ifdef MIRAGE_PREFIX3_OWNER_DISPATCH
#include "cluster_store.hpp"
#endif
#ifdef MIRAGE_PREFIX3_SHARED_OVERLAP
#include "shared_overlap_runtime.hpp"
#endif
#ifdef MIRAGE_PREFIX3_RESOURCE_AUDIT
#include "prefix3_resource_audit.hpp"
#endif
#if defined(MIRAGE_PREFIX3_REPEAT_STRESS) || defined(MIRAGE_PREFIX3_WORKSPACE_TRACE)
#define MIRAGE_PREFIX3_CAPTURE_WORKSPACE 1
#include "prefix3_routed_workspace_probe.hpp"
#endif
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

#include <algorithm>
#include <array>
#include <bit>
#ifdef MIRAGE_PREFIX3_TIMING
#include <chrono>
#endif
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace model = mirage::model_runtime_candidate;
namespace native = mirage::backends::glm_moe_dsa_resident;
namespace routed = mirage::backends::deepgemm_aot::routed;
namespace gpu = model::cuda;
namespace probe = mirage::experiments::prefix3_probe;
using Json = nlohmann::json;
namespace {
#if defined(MIRAGE_PREFIX3_SHARED_OVERLAP) && \
    (!defined(MIRAGE_PREFIX3_OWNER_DISPATCH) || !defined(MIRAGE_PREFIX3_SEQUENCE))
#error "shared/routed overlap is only a two-node continuous-sequence experiment"
#endif
#ifdef MIRAGE_PREFIX3_OWNER_DISPATCH
namespace dual = mirage::experiments::glm_moe_dsa::dual_node;
class ObservedCluster final : public model::ExpertStorePort {
 public:
#ifdef MIRAGE_PREFIX3_SHARED_OVERLAP
  ObservedCluster(std::shared_ptr<dual::ClusterStore> store,
                  std::shared_ptr<probe::Probe> observer,
                  std::shared_ptr<dual::SharedOverlapCoordinator> overlap)
      :store_(std::move(store)),observer_(std::move(observer)),
       overlap_(std::move(overlap)){}
#else
  ObservedCluster(std::shared_ptr<dual::ClusterStore> store,std::shared_ptr<probe::Probe> observer)
      :store_(std::move(store)),observer_(std::move(observer)){}
#endif
  model::ExpertStoreContract contract() const noexcept override { return store_->contract(); }
  void validate_routed_node(const mirage::ResidentNodeDescriptorV1& node,const mirage::RoutedDomainDescriptorV1& domain) const override {
    store_->validate_routed_node(node,domain);
  }
  void dispatch_routed(std::size_t slot,const model::RoutedDispatch& request,const std::atomic_bool& cancel) override {
    if(!observer_->before_dispatch(&request.launch,request.domain,request.route_ids))
      throw std::runtime_error("prefix3 logical dispatch observation rejected");
    try {
#ifdef MIRAGE_PREFIX3_SHARED_OVERLAP
      if (overlap_->begin(request.domain->layer_id, request.launch) !=
          mirage::KernelStatusV1::success)
        throw std::runtime_error("prefix3 shared-overlap fork failed");
#endif
      store_->dispatch_routed(slot,request,cancel);
      if(!observer_->after_dispatch(&request.launch)) throw std::runtime_error("prefix3 logical output capture failed");
    } catch(...) {
#ifdef MIRAGE_PREFIX3_SHARED_OVERLAP
      // Drain the auxiliary stream while the Runtime still owns its ResidentImage.
      overlap_->finish();
#endif
      observer_->poison();
      throw;
    }
  }
  void release(std::size_t slot) noexcept override { store_->release(slot); }
  void shutdown() noexcept override { store_->shutdown(); }
 private:
  std::shared_ptr<dual::ClusterStore> store_;
  std::shared_ptr<probe::Probe> observer_;
#ifdef MIRAGE_PREFIX3_SHARED_OVERLAP
  std::shared_ptr<dual::SharedOverlapCoordinator> overlap_;
#endif
};
#endif
#if defined(MIRAGE_PREFIX3_REPEAT_STRESS) && defined(MIRAGE_PREFIX3_SEQUENCE)
#error "p0 workspace stress and the continuous sequence are different experiments"
#endif
#if defined(MIRAGE_PREFIX3_WORKSPACE_TRACE) && !defined(MIRAGE_PREFIX3_SEQUENCE)
#error "nonzero workspace tracing requires the continuous sequence"
#endif
#if defined(MIRAGE_PREFIX3_RESOURCE_AUDIT) && (defined(MIRAGE_PREFIX3_REPEAT_STRESS) || defined(MIRAGE_PREFIX3_WORKSPACE_TRACE))
#error "resource observation and internal workspace stress are separate experiments"
#endif
#if defined(MIRAGE_PREFIX3_RESOURCE_AUDIT) && !defined(MIRAGE_PREFIX3_SEQUENCE)
constexpr unsigned kSessionLifecycles = 1;
#elif defined(MIRAGE_PREFIX3_REPEAT_STRESS)
constexpr unsigned kSessionLifecycles = 32;
#else
constexpr unsigned kSessionLifecycles = 2;
#endif
#ifdef MIRAGE_PREFIX3_SEQUENCE
constexpr unsigned kPositions = 65;
#else
constexpr unsigned kPositions = 1;
#endif
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
void check(CUresult value, const char* message) { require(value == CUDA_SUCCESS, message); }
struct Context final {
  CUdevice device{};
  CUcontext context{};
  Context() {
    check(cuInit(0), "cuInit"); check(cuDeviceGet(&device, 0), "device");
    int major{}, minor{};
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "SM major");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "SM minor");
    require(major == 12 && minor == 1, "prefix3 experiment requires sm_121");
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
struct Frame final {
  std::shared_ptr<Context> context;
  void* data{};
  explicit Frame(std::shared_ptr<Context> owner, std::size_t bytes = probe::frame_bytes)
      : context(std::move(owner)) {
    check(cuMemHostAlloc(&data, bytes, 0), "preallocate pinned experiment frame");
  }
  ~Frame() { if (data && cuMemFreeHost(data) != CUDA_SUCCESS) std::terminate(); }
};
bool copy_async(void* host, const void* device, std::size_t bytes, void* stream) noexcept {
  return cuMemcpyDtoHAsync(host, reinterpret_cast<CUdeviceptr>(device), bytes,
                           static_cast<CUstream>(stream)) == CUDA_SUCCESS;
}
#ifdef MIRAGE_PREFIX3_CAPTURE_WORKSPACE
namespace workspace_probe = mirage::experiments::prefix3_routed_workspace_probe;
constexpr std::size_t kWorkspaceSnapshotBytes = workspace_probe::snapshot_bytes + 16'640;
// The extra observer belongs only to the repeatability diagnostic. It delegates
// every original Plugin callback and copies after all 26 routed kernels, before
// the following node can reuse scratch. No internal kernel timing is changed.
struct WorkspaceActivation final {
  mirage::RoutedExpertKernelBinding binding;
  std::shared_ptr<Frame> frame;
};
struct WorkspaceInstance final {
  WorkspaceActivation activation;
  void* instance{};
  ~WorkspaceInstance() {
    if (instance) activation.binding.plugin.destroy(instance);
  }
};
void* workspace_create(const void* opaque, const mirage::PackageKernelDescriptor* package,
                       const char** reason) noexcept {
  try {
    const auto* input = static_cast<const WorkspaceActivation*>(opaque);
    if (!input || !input->frame) return nullptr;
    auto instance = std::make_unique<WorkspaceInstance>(WorkspaceInstance{*input, nullptr});
    instance->instance = input->binding.plugin.create(input->binding.activation_input.get(), package, reason);
    return instance->instance ? instance.release() : nullptr;
  } catch (...) { return nullptr; }
}
void workspace_destroy(void* opaque) noexcept { delete static_cast<WorkspaceInstance*>(opaque); }
bool workspace_validate(void* opaque, const mirage::ResidentNodeDescriptorV1* node,
                        const mirage::RoutedDomainDescriptorV1* domain, const char** reason) noexcept {
  const auto* instance = static_cast<const WorkspaceInstance*>(opaque);
  return instance && instance->activation.binding.plugin.validate_node(instance->instance, node, domain, reason);
}
std::int32_t workspace_launch(void* opaque, const mirage::RoutedExpertLaunchV1* request) noexcept {
  const auto* instance = static_cast<const WorkspaceInstance*>(opaque);
  if (!instance) return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
  const auto status = instance->activation.binding.plugin.launch(instance->instance, request);
  return workspace_probe::capture_after_launch(request, status,
      {static_cast<std::byte*>(instance->activation.frame->data), workspace_probe::snapshot_bytes}, &copy_async);
}
mirage::RoutedExpertKernelBinding observe_workspace(mirage::RoutedExpertKernelBinding binding,
                                                  std::shared_ptr<Frame> frame) {
  auto plugin = binding.plugin;
  plugin.create = &workspace_create; plugin.destroy = &workspace_destroy;
  plugin.validate_node = &workspace_validate; plugin.launch = &workspace_launch;
  return {plugin, std::make_shared<const WorkspaceActivation>(WorkspaceActivation{std::move(binding), std::move(frame)})};
}
struct SharedWorkspaceActivation final {
  mirage::ResidentKernelBinding binding;
  std::shared_ptr<Frame> frame;
};
struct SharedWorkspaceInstance final {
  SharedWorkspaceActivation activation;
  void* instance{};
  ~SharedWorkspaceInstance() { if (instance) activation.binding.plugin.destroy(instance); }
};
void* shared_workspace_create(const void* opaque, const mirage::ResidentNodeDescriptorV1* const* nodes,
                              std::size_t count, const char** reason) noexcept {
  try {
    const auto* input = static_cast<const SharedWorkspaceActivation*>(opaque);
    if (!input || !input->frame) return nullptr;
    auto instance = std::make_unique<SharedWorkspaceInstance>(SharedWorkspaceInstance{*input, nullptr});
    instance->instance = input->binding.plugin.create(input->binding.activation_input.get(), nodes, count, reason);
    return instance->instance ? instance.release() : nullptr;
  } catch (...) { return nullptr; }
}
void shared_workspace_destroy(void* opaque) noexcept { delete static_cast<SharedWorkspaceInstance*>(opaque); }
std::int32_t shared_workspace_launch(void* opaque, const mirage::ResidentLaunchV1* request) noexcept {
  const auto* instance = static_cast<const SharedWorkspaceInstance*>(opaque);
  if (!instance) return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
  const auto status = instance->activation.binding.plugin.launch(instance->instance, request);
  return workspace_probe::capture_after_shared_launch(request, status,
      {static_cast<std::byte*>(instance->activation.frame->data) + workspace_probe::snapshot_bytes, 16'640}, &copy_async);
}
mirage::ResidentKernelBinding observe_shared_workspace(mirage::ResidentKernelBinding binding,
                                                      std::shared_ptr<Frame> frame) {
  auto plugin = binding.plugin;
  plugin.create = &shared_workspace_create; plugin.destroy = &shared_workspace_destroy;
  plugin.launch = &shared_workspace_launch;
  return {plugin, std::make_shared<const SharedWorkspaceActivation>(SharedWorkspaceActivation{std::move(binding), std::move(frame)})};
}
#endif
template<class Input>
void add(mirage::KernelRegistry& registry, const mirage::ResidentKernelPluginV1& plugin,
         const std::shared_ptr<Context>& context, const std::shared_ptr<probe::Probe>& observer) {
  auto wrapped = probe::observe(plugin, std::make_shared<const Input>(Input{context->context, context}), observer);
  registry.register_resident_plugin(wrapped.plugin, wrapped.activation_input);
}
Json endpoint(const probe::Endpoint& value) {
  return {{"pointer", value.pointer}, {"bytes", value.bytes}, {"order", value.order},
          {"stream", value.stream}, {"epoch", value.epoch}, {"position", value.position},
          {"session_id", value.session_id}, {"buffer_id", value.buffer_id}};
}
void input_contract(const model::BufferView& view) {
  require(view.device && view.bytes == 8 && view.dtype == mirage::ScalarType::int64 &&
          view.rank == 1 && view.shape[0] == 1 && view.element_strides[0] == 1,
          "actual prefix3 token/position port differs");
}
} // namespace

int main(int argc, char** argv) {
#ifdef MIRAGE_PREFIX3_RESOURCE_AUDIT
  std::unique_ptr<mirage::experiments::prefix3_resources::Audit> resource_audit;
#endif
  try {
#ifdef MIRAGE_PREFIX3_OWNER_DISPATCH
    require(argc == 7 && std::endian::native == std::endian::little,
            "usage: cluster_prefix3 ACTIVATION ROUTED_AOT SHARED_W13 SHARED_W2 DEPLOYMENT KEY");
#else
    require(argc == 5 && std::endian::native == std::endian::little,
            "usage: prefix3_native ACTIVATION ROUTED_AOT_ROOT SHARED_W13_AOT_ROOT SHARED_W2_AOT_ROOT");
#endif
    // The sequence is a separately built, bounded experiment. Its only inputs
    // are the supplied tokens 42..106 and positions 0..64; no expected tensor
    // enters this process. The first run is a repeatability baseline ONLY.
    std::vector<std::byte> first(kPositions * probe::frame_bytes);
#ifdef MIRAGE_PREFIX3_CAPTURE_WORKSPACE
    std::vector<std::byte> first_workspace(kPositions * kWorkspaceSnapshotBytes);
#endif
    Json evidence = Json::array();
#ifdef MIRAGE_PREFIX3_RESOURCE_AUDIT
    resource_audit = std::make_unique<mirage::experiments::prefix3_resources::Audit>(
        mirage::experiments::prefix3_resources::TraceSchedule{kSessionLifecycles, 2, kPositions});
#endif
    {
      auto context = std::make_shared<Context>();
      // Frame outlives observers, Registry and Runtime, including error drains.
      Frame frame(context);
#ifdef MIRAGE_PREFIX3_CAPTURE_WORKSPACE
      auto workspace_frame = std::make_shared<Frame>(context, kWorkspaceSnapshotBytes);
#endif
      auto observer = std::make_shared<probe::Probe>(
          std::span(static_cast<std::byte*>(frame.data), probe::frame_bytes), &copy_async);
      mirage::KernelRegistry registry;
      add<native::TokenIoActivationInput>(registry, native::token_io_plugin(), context, observer);
      add<native::NormActivationInput>(registry, native::norm_plugin(), context, observer);
      add<native::QkvAActivationInput>(registry, native::qkv_a_plugin(), context, observer);
      add<native::KwActivationInput>(registry, native::kw_plugin(), context, observer);
      add<native::NormRopeActivationInput>(registry, native::norm_rope_plugin(), context, observer);
      add<native::QbActivationInput>(registry, native::q_b_plugin(), context, observer);
      add<native::LatentBmmActivationInput>(registry, native::latent_bmm_plugin(), context, observer);
      add<native::QueryRopeActivationInput>(registry, native::query_rope_plugin(), context, observer);
      add<native::IndexerSelectActivationInput>(registry, native::indexer_select_plugin(), context, observer);
      add<native::SparseMlaActivationInput>(registry, native::sparse_mla_plugin(), context, observer);
      add<native::AttentionOutputActivationInput>(registry, native::attention_output_plugin(), context, observer);
      add<native::DenseFfnActivationInput>(registry, native::dense_ffn_plugin(), context, observer);
      add<native::LmHeadActivationInput>(registry, native::lm_head_plugin(), context, observer);
      add<native::RouterActivationInput>(registry, native::resident_plugin(), context, observer);
#ifdef MIRAGE_PREFIX3_SHARED_OVERLAP
      auto shared_overlap = dual::SharedOverlapCoordinator::activate(
          {argv[3], argv[4]}, context->context, context, 4);
      auto shared = probe::observe(dual::shared_overlap_plugin(),
          std::make_shared<const dual::SharedOverlapActivationInput>(
              dual::SharedOverlapActivationInput{
                  shared_overlap, &probe::shared_callback, observer}), observer);
#else
      auto shared = probe::observe(native::shared_expert_plugin(),
          std::make_shared<const native::SharedExpertActivationInput>(native::SharedExpertActivationInput{
              {argv[3], argv[4]}, context->context, context, &probe::shared_callback, observer}), observer);
#endif
#ifdef MIRAGE_PREFIX3_CAPTURE_WORKSPACE
      shared = observe_shared_workspace(std::move(shared), workspace_frame);
#endif
      registry.register_resident_plugin(shared.plugin, shared.activation_input);
#ifdef MIRAGE_PREFIX3_OWNER_DISPATCH
      // The Head pool retains the real Plugin for admission. Actual routed
      // execution is observed at the logical Store seam, not a fake Binding.
      auto expert = mirage::RoutedExpertKernelBinding{routed::routed_m1_plugin(),
          std::make_shared<const routed::RoutedM1ActivationInput>(routed::RoutedM1ActivationInput{
              argv[2], context->context, context})};
#else
      auto expert = probe::observe_routed(routed::routed_m1_plugin(),
          std::make_shared<const routed::RoutedM1ActivationInput>(routed::RoutedM1ActivationInput{
              argv[2], context->context, context}), observer);
#endif
#ifdef MIRAGE_PREFIX3_RESOURCE_AUDIT
      expert = resource_audit->observe(std::move(expert));
#endif
#ifdef MIRAGE_PREFIX3_CAPTURE_WORKSPACE
      expert = observe_workspace(std::move(expert), workspace_frame);
#endif
      registry.register_routed_expert_plugin(expert.plugin, expert.activation_input);
      auto platform = std::make_shared<gpu::CudaExecutionPlatform>(gpu::make_cuda_runtime_api());
#ifdef MIRAGE_PREFIX3_OWNER_DISPATCH
      std::shared_ptr<dual::ClusterStore> cluster;
      model::ExpertStoreFactory factory{dual::ClusterStore::additional_allocation_reserve,
          [&](std::unique_ptr<mirage::PackageRuntime> pool,const model::PlanSpec& plan,std::size_t index) -> std::shared_ptr<model::ExpertStorePort> {
            require(index==0 && !cluster,"prefix3 private cluster expects the one actual pool");
            cluster=std::make_shared<dual::ClusterStore>(std::move(pool),plan,argv[1],argv[2],argv[5],argv[6]);
#ifdef MIRAGE_PREFIX3_SHARED_OVERLAP
            return std::make_shared<ObservedCluster>(cluster,observer,shared_overlap);
#else
            return std::make_shared<ObservedCluster>(cluster,observer);
#endif
          }};
      auto runtime = model::activate_model_package(argv[1], registry, platform, &factory);
#else
      auto runtime = model::activate_model_package(argv[1], registry, platform);
#endif
      const auto reserved = runtime->snapshot().reserved_session_bytes;
      require(runtime->snapshot().max_sessions == 2, "prefix3 requires actual two-Session Plan");
      for (unsigned lifecycle = 0; lifecycle < kSessionLifecycles; ++lifecycle) {
        auto session = runtime->open_session();
        require(session.input_count() == 2 && session.output_count() == 3, "prefix3 public ports differ");
        for (unsigned replay = 0; replay < 2; ++replay) {
          if (replay) session.reset();
          require(session.snapshot().position == 0, "prefix3 Session did not create/reset to p0");
          for (unsigned position = 0; position < kPositions; ++position) {
            require(session.snapshot().position == position, "prefix3 position did not advance sequentially");
            const std::array<std::int64_t, 2> inputs{42 + static_cast<std::int64_t>(position), position};
            for (std::size_t i = 0; i < inputs.size(); ++i) {
              auto view = session.input(i); input_contract(view);
              check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(view.device), &inputs[i], 8), "upload token/position only");
            }
            check(cuCtxSynchronize(), "finish uploads before Session nonblocking stream");
            require(observer->begin(position), "cannot begin prefix3 observation");
#ifdef MIRAGE_PREFIX3_RESOURCE_AUDIT
            require(resource_audit->begin_step(lifecycle, replay, position), "cannot begin resource observation");
#endif
#ifdef MIRAGE_PREFIX3_TIMING
            const auto run_started = std::chrono::steady_clock::now();
#endif
            session.run(1); // Existing Runtime drains its completion event.
#ifdef MIRAGE_PREFIX3_TIMING
            const auto run_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - run_started).count());
#endif
#ifdef MIRAGE_PREFIX3_RESOURCE_AUDIT
            require(resource_audit->end_step(), "real resource/Lease observation failed");
#endif
            require(session.snapshot().position == position + 1 && !session.snapshot().poisoned && observer->finish(),
                    "incomplete or failed whole prefix3 Plan");
            const auto bytes = std::span(static_cast<const std::byte*>(frame.data), probe::frame_bytes);
            const auto baseline = std::span(first).subspan(position * probe::frame_bytes, probe::frame_bytes);
#ifdef MIRAGE_PREFIX3_CAPTURE_WORKSPACE
            const auto workspace_bytes = std::span(static_cast<const std::byte*>(workspace_frame->data), kWorkspaceSnapshotBytes);
            const auto workspace_baseline = std::span(first_workspace).subspan(
                position * kWorkspaceSnapshotBytes, kWorkspaceSnapshotBytes);
            if (lifecycle == 0 && replay == 0)
              std::copy(workspace_bytes.begin(), workspace_bytes.end(), workspace_baseline.begin());
            const bool workspace_changed = !std::equal(workspace_bytes.begin(), workspace_bytes.end(), workspace_baseline.begin());
#else
            constexpr bool workspace_changed = false;
#endif
            for (const auto& role : probe::roles) {
              if (role.reset_diagnostic && position == 0)
                require(std::all_of(bytes.begin() + role.offset, bytes.begin() + role.offset + role.bytes,
                                   [](std::byte value) { return value == std::byte{}; }), "p0 residual was not reset");
            }
            if (lifecycle == 0 && replay == 0) std::copy(bytes.begin(), bytes.end(), baseline.begin());
            else if (workspace_changed || !std::equal(bytes.begin(), bytes.end(), baseline.begin())) {
              Json differences = Json::array();
              for (const auto& role : probe::roles) {
                const auto previous = baseline.subspan(role.offset, role.bytes);
                const auto current = bytes.subspan(role.offset, role.bytes);
                const auto changed = std::mismatch(previous.begin(), previous.end(), current.begin());
                if (changed.first == previous.end()) continue;
                const auto offset = static_cast<std::size_t>(changed.first - previous.begin());
                differences.push_back({{"role", role.name}, {"wire_offset", role.offset + offset},
                    {"role_byte_offset", offset}, {"expected", std::to_integer<unsigned>(*changed.first)},
                    {"actual", std::to_integer<unsigned>(*changed.second)}});
              }
              // Failure-only raw pair, never a successful frame. The nonzero exit
              // and explicit marker preserve both observations for independent
              // diagnosis; no tolerance or numerical admission is changed.
              Json failure{{"lifecycle", lifecycle},
                  {"replay", replay}, {"position", position}, {"differences", differences}, {"complete_C4", false},
                  {"failure_raw_layout", "first-frame,then-differing-frame"},
                  {"failure_raw_bytes", 2 * probe::frame_bytes}};
#ifdef MIRAGE_PREFIX3_SEQUENCE
              // The complete first sequence was already streamed to stdout.
              // Append this failed repeat's one frame, never call it a success.
              failure["failure_raw_layout"] = "first-sequence,then-differing-position-frame";
              failure["failure_raw_bytes"] = (kPositions + 1) * probe::frame_bytes;
              failure["baseline_frame_offset"] = position * probe::frame_bytes;
#endif
#ifdef MIRAGE_PREFIX3_CAPTURE_WORKSPACE
              failure["workspace_changed"] = workspace_changed;
              failure["failure_raw_layout"] = "first-frame,differing-frame,first-expert-workspace,differing-expert-workspace";
              failure["failure_raw_bytes"] = 2 * (probe::frame_bytes + kWorkspaceSnapshotBytes);
#ifdef MIRAGE_PREFIX3_SEQUENCE
              failure["failure_raw_layout"] = "first-sequence,differing-position-frame,baseline-position-expert-workspace,differing-expert-workspace";
              failure["failure_raw_bytes"] = first.size() + probe::frame_bytes + 2 * kWorkspaceSnapshotBytes;
#endif
              failure["workspace_layout"] = "routed source[0:16640] then source[16896:115200] then shared source[0:16640]; routed route7-only gate_up/activation, all8 routed w2 rows; complete shared gate_up/activation";
#endif
              std::cerr << "prefix3_repeat_difference=" << failure.dump() << '\n' << std::flush;
#ifndef MIRAGE_PREFIX3_SEQUENCE
              std::cout.write(reinterpret_cast<const char*>(first.data()), static_cast<std::streamsize>(first.size()));
#endif
              std::cout.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
#ifdef MIRAGE_PREFIX3_CAPTURE_WORKSPACE
              std::cout.write(reinterpret_cast<const char*>(workspace_baseline.data()), static_cast<std::streamsize>(workspace_baseline.size()));
              std::cout.write(reinterpret_cast<const char*>(workspace_bytes.data()), static_cast<std::streamsize>(workspace_bytes.size()));
#endif
              std::cout.flush();
              throw std::runtime_error("prefix3 reset/new-session frames differ");
            }
            const auto& e = observer->evidence();
#ifdef MIRAGE_PREFIX3_OWNER_DISPATCH
            require(e.total_launches==59 && e.resident_launches==59 && e.routed_launches==0 && e.logical_dispatches==1 &&
                    e.producer_recorded && e.consumer_recorded && e.shared_captures==1 && !e.failed,
                    "prefix3 logical/local observation counters differ");
#else
            require(e.total_launches == 60 && e.resident_launches == 59 && e.routed_launches == 1 &&
                    e.producer_recorded && e.consumer_recorded && e.shared_captures == 1 && !e.failed,
                    "prefix3 whole-Plan observation counters differ");
#endif
            evidence.push_back({{"lifecycle", lifecycle}, {"replay", replay}, {"position", e.position},
                {"epoch", e.epoch}, {"session_id", e.session_id}, {"stream", e.stream},
                {"launches", e.total_launches}, {"resident_launches", e.resident_launches},
                {"routed_launches", e.routed_launches}, {"copies", e.copies},
                {"shared_captures", e.shared_captures}, {"producer", endpoint(e.producer)},
                {"consumer", endpoint(e.consumer)}});
#ifdef MIRAGE_PREFIX3_TIMING
            evidence.back()["run_ns"] = run_ns;
#endif
#ifdef MIRAGE_PREFIX3_OWNER_DISPATCH
            evidence.back()["logical_dispatches"]=e.logical_dispatches;
            evidence.back()["route_ids"]=e.route_ids;
#endif
#ifdef MIRAGE_PREFIX3_SEQUENCE
            // Preserve completed first-run frames and progress even if a later
            // CUDA step fails. Only the final marker admits a complete execution.
            if (lifecycle == 0 && replay == 0) {
              std::cout.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
              std::cout.flush(); require(std::cout.good(), "cannot preserve prefix3 sequence frame");
            }
            std::cerr << "prefix3_sequence_step=" << evidence.back().dump() << '\n' << std::flush;
#endif
          }
          require(session.snapshot().position == kPositions, "prefix3 sequence ended at the wrong position");
        }
      }
      const auto final = runtime->snapshot();
      require(final.successful_steps == 2 * kSessionLifecycles * kPositions && final.failed_steps == 0 && final.active_sessions == 0 &&
              final.reserved_session_bytes == reserved, "prefix3 lifecycle counters differ");
#ifdef MIRAGE_PREFIX3_OWNER_DISPATCH
      cluster->finish();
      std::cerr<<"prefix3_owner_dispatch="<<cluster->report()<<'\n'<<std::flush;
#endif
#ifdef MIRAGE_PREFIX3_SHARED_OVERLAP
      // Retire all auxiliary CUDA work before Runtime releases Resident operands.
      shared_overlap->finish();
#endif
      runtime.reset();
#ifdef MIRAGE_PREFIX3_OWNER_DISPATCH
      cluster.reset();
#endif
      const auto remaining = platform->snapshot();
      require(remaining.active_device_allocations == 0 && remaining.active_host_allocations == 0 &&
              remaining.active_device_bytes == 0 && remaining.active_host_bytes == 0 &&
              remaining.active_streams == 0 && remaining.active_events == 0, "prefix3 owned resources did not retire");
    }
#ifdef MIRAGE_PREFIX3_RESOURCE_AUDIT
    const auto resource_report = resource_audit->finish();
    std::cerr << "prefix3_resources=" << resource_report.dump() << '\n' << std::flush;
    require(resource_report.at("bounded_trace_healthy").get<bool>(), "resource retirement did not close");
#endif
    // Do not advertise an accepted numerical gate here. Independent offline
    // comparison authenticates the Package, this binary and upstream reference.
    std::cerr << "prefix3_execution=" << Json({{"position", 0}, {"positions", kPositions},
        {"steps", 2 * kSessionLifecycles * kPositions}, {"sessions", kSessionLifecycles},
        {"resets", kSessionLifecycles}, {"frame_bytes", probe::frame_bytes}, {"platform_resources_retired", true},
        {"raw_bytes", first.size()}, {"supplied_tokens_only", true},
        {"complete_C4", false}, {"numerical_gate_passed", false}, {"observations", evidence},
#ifdef MIRAGE_PREFIX3_WORKSPACE_TRACE
        {"extra_workspace_observation", true}
#endif
        }).dump()
              << '\n' << std::flush;
#ifndef MIRAGE_PREFIX3_SEQUENCE
    std::cout.write(reinterpret_cast<const char*>(first.data()), static_cast<std::streamsize>(first.size()));
#endif
    std::cout.flush(); require(std::cout.good(), "cannot publish prefix3 output frame");
    return 0;
  } catch (const std::exception& error) {
#ifdef MIRAGE_PREFIX3_RESOURCE_AUDIT
    if (resource_audit) {
      try { std::cerr << "prefix3_resources_failed=" << resource_audit->finish().dump() << '\n' << std::flush; }
      catch (...) { std::cerr << "prefix3_resources_failed=unreportable\n"; }
    }
#endif
    std::cerr << "prefix3_failed=" << error.what() << '\n' << std::flush;
    return 1;
  }
}
