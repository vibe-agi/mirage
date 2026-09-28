// Bounded official FFN acceptance, not a complete Model Package loader.
#include "bridge_plan_loader.hpp"
#include "layer3_bridge_acceptance.hpp"
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "package_runtime_adapter.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"
#include "mirage/backends/glm_moe_dsa_resident/plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/shared_plugin.hpp"
#include "shared_fixture.hpp"
#include "sha256.hpp"

#include <cuda.h>
#include <nlohmann/json.hpp>

#include <array>
#include <cerrno>
#include <cstddef>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace bridge = mirage::experiments::glm_moe_dsa::bridge_runtime;
namespace acceptance = bridge::acceptance;
namespace candidate = mirage::model_runtime_candidate;
namespace resident = mirage::backends::glm_moe_dsa_resident;
namespace routed = mirage::backends::deepgemm_aot::routed;
namespace cuda = candidate::cuda;
using Json = nlohmann::json;
using Path = std::filesystem::path;

namespace {

void require(const bool value, const char* reason) {
  if (!value) throw std::runtime_error(reason);
}

void check(const CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  cuGetErrorName(result, &name);
  throw std::runtime_error(std::string(operation) + ": " +
                           (name == nullptr ? "CUDA error" : name));
}

void cleanup(const CUresult result) noexcept {
  if (result != CUDA_SUCCESS) std::terminate();
}

struct PrimaryContext final {
  CUdevice device{};
  CUcontext context{};

  PrimaryContext() {
    check(cuInit(0), "cuInit");
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    int major = 0, minor = 0;
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                               device), "device capability");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                               device), "device capability");
    require(major == 12 && minor == 1, "Bridge requires GB10/sm_121");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
    const auto pushed = cuCtxPushCurrent(context);
    if (pushed != CUDA_SUCCESS) {
      cleanup(cuDevicePrimaryCtxRelease(device));
      check(pushed, "push primary context");
    }
  }

  ~PrimaryContext() {
    CUcontext current = nullptr;
    cleanup(cuCtxGetCurrent(&current));
    if (current != context) std::terminate();
    cleanup(cuCtxSynchronize());
    cleanup(cuCtxPopCurrent(&current));
    if (current != context) std::terminate();
    cleanup(cuDevicePrimaryCtxRelease(device));
  }
};

struct DeviceImage final {
  std::shared_ptr<PrimaryContext> context;
  CUdeviceptr pointer{};
  DeviceImage(std::shared_ptr<PrimaryContext> owner, const std::size_t bytes)
      : context(std::move(owner)) {
    check(cuMemAlloc(&pointer, bytes), "allocate bounded Resident image");
  }
  ~DeviceImage() { cleanup(cuMemFree(pointer)); }
};

struct PinnedCapture final {
  std::shared_ptr<PrimaryContext> context;
  acceptance::SharedOutputCaptureV1* value{};
  explicit PinnedCapture(std::shared_ptr<PrimaryContext> owner)
      : context(std::move(owner)) {
    void* pointer = nullptr;
    check(cuMemAllocHost(&pointer, sizeof(*value)), "allocate shared capture");
    value = std::construct_at(
        static_cast<acceptance::SharedOutputCaptureV1*>(pointer));
  }
  ~PinnedCapture() {
    std::destroy_at(value);
    cleanup(cuMemFreeHost(value));
  }
};

// w2 and this diagnostic copy are ordered on the same stream before add_routed.
// ModelRuntime drains the stream before acceptance reads the pinned destination.
bool observe_shared(const void* state, const void* source,
                    const std::size_t bytes, void* stream) noexcept {
  auto* output = const_cast<acceptance::SharedOutputCaptureV1*>(
      static_cast<const acceptance::SharedOutputCaptureV1*>(state));
  if (output == nullptr || output->captures != 0 || source == nullptr ||
      stream == nullptr || bytes != sizeof(output->output)) return false;
  const auto status = cuMemcpyDtoHAsync(
      output->output.data(), reinterpret_cast<CUdeviceptr>(source), bytes,
      static_cast<CUstream>(stream));
  if (status != CUDA_SUCCESS) return false;
  ++output->captures;
  return true;
}

class FixtureTransfer final : public bridge::FixtureTransferPort {
 public:
  void upload_verified(const candidate::BufferView destination,
                       const std::span<const std::byte> source,
                       const std::string_view expected) override {
    require(destination.device != nullptr && destination.bytes == source.size(),
            "Bridge input extent differs");
    require(mirage::detail::sha256_hex(source) == expected,
            "Bridge input hash differs before upload");
    check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(destination.device),
                      source.data(), source.size()), "upload verified FFN input");
    check(cuCtxSynchronize(), "complete input upload before the Session stream reads it");
  }
  void download(const candidate::BufferView source,
                const std::span<std::byte> destination) override {
    require(source.device != nullptr && source.bytes == destination.size(),
            "Bridge observation extent differs");
    check(cuMemcpyDtoH(destination.data(),
                      reinterpret_cast<CUdeviceptr>(source.device), source.bytes),
          "download completed Bridge output");
  }
};

std::string read_text(const Path& file) {
  require(std::filesystem::is_regular_file(std::filesystem::symlink_status(file)),
          "Bridge activation input must be a regular non-symlink file");
  const auto size = std::filesystem::file_size(file);
  require(size > 0 && size <= 1024 * 1024, "Bridge activation input is unbounded");
  std::string bytes(size, '\0');
  std::ifstream stream(file, std::ios::binary);
  stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  require(stream.gcount() == static_cast<std::streamsize>(bytes.size()) &&
              stream.peek() == EOF, "Bridge activation input changed during read");
  return bytes;
}

void write_new(const Path& path, const std::span<const std::byte> bytes) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  require(fd >= 0, "Bridge output exists or cannot be opened");
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const auto count = ::write(fd, bytes.data() + offset, bytes.size() - offset);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) {
      ::close(fd);
      throw std::runtime_error("Bridge output write failed");
    }
    offset += static_cast<std::size_t>(count);
  }
  const int synced = ::fsync(fd);
  const int closed = ::close(fd);
  require(synced == 0 && closed == 0, "Bridge output durability failed");
}

Json metric(const acceptance::NumericalEvidenceV1& value) {
  return {{"cosine", value.cosine}, {"normalized_rmse", value.normalized_rmse},
          {"max_abs", value.max_abs}, {"exact_elements", value.exact_elements}};
}

Json pool_snapshot(const mirage::RuntimeSnapshot& snapshot) {
  return {{"faults", snapshot.faults}, {"acquisitions", snapshot.acquisitions},
          {"filesystem_reads", snapshot.filesystem_reads},
          {"filesystem_bytes", snapshot.filesystem_bytes},
          {"ready_pages", snapshot.ready_pages}, {"pinned_pages", snapshot.pinned_pages},
          {"loading_pages", snapshot.loading_pages}, {"io_mode", snapshot.io_mode},
          {"fixed_files", snapshot.fixed_files}, {"fixed_buffers", snapshot.fixed_buffers},
          {"arena_slots", snapshot.arena_slots}, {"arena_slot_bytes", snapshot.arena_slot_bytes}};
}

template <typename T, std::size_t N>
Json save_array(const Path& root, const std::string& name,
                const std::array<T, N>& values) {
  const auto bytes = std::as_bytes(std::span(values));
  write_new(root / name, bytes);
  return {{"file", name}, {"bytes", bytes.size()},
          {"sha256", mirage::detail::sha256_hex(bytes)}};
}

void execute(char** argv, const resident::acceptance::Fixture& shared,
             const resident::acceptance::Fixture& router,
             acceptance::DemandDiagnosticV1& diagnostic,
             acceptance::ExecutionEvidenceV1& evidence, Json& result) {
  const std::string source_plan_sha = argv[5];
  require(shared.receipt.at("target").at("model_plan_sha256") == source_plan_sha,
          "Bridge fixture and extracted Plan provenance differ");
  const auto activation_bytes = read_text(argv[6]);
  const auto activation = Json::parse(activation_bytes);
  for (const auto* key : {"model_id", "revision", "source_layout_sha256"}) {
    require(activation.at("target").at(key) == shared.receipt.at("target").at(key),
            "Bridge Expert activation and official fixture identity differ");
  }
  require(activation.at("target").at("target_sm") == "sm_121",
          "Bridge Expert activation target differs");

  auto context = std::make_shared<PrimaryContext>();
  {
    // Bounded acceptance placement only: upload the six already CUDA-ready
    // artifact ranges without altering any byte or element stride. This is not
    // a replacement for the full Resident Package Build/loader milestone.
    struct View { const char* id; const std::vector<std::byte>* payload; };
    const std::array views{
        View{"resident.layer.3.router.weight", &router.artifacts.at("weight")},
        View{"resident.layer.3.router.correction_bias", &router.artifacts.at("bias")},
        View{"resident.layer.3.shared.gate_up.weight", &shared.artifacts.at("w13")},
        View{"resident.layer.3.shared.gate_up.inverse_scale", &shared.artifacts.at("s13")},
        View{"resident.layer.3.shared.down.weight", &shared.artifacts.at("w2")},
        View{"resident.layer.3.shared.down.inverse_scale", &shared.artifacts.at("s2")}};
    std::array<bridge::ResidentBindingV1, 6> bindings;
    std::size_t image_bytes = 0;
    auto placements = Json::array();
    for (std::size_t index = 0; index < views.size(); ++index) {
      const auto& view = views[index];
      bindings[index] = {view.id, image_bytes};
      placements.push_back({{"view_id", view.id}, {"offset", image_bytes},
          {"bytes", view.payload->size()},
          {"sha256", mirage::detail::sha256_hex(*view.payload)}});
      image_bytes += (view.payload->size() + 4095) / 4096 * 4096;
    }
    auto image = std::make_shared<DeviceImage>(context, image_bytes);
    check(cuMemsetD8(image->pointer, 0, image_bytes), "initialize Resident padding");
    for (std::size_t index = 0; index < views.size(); ++index) {
      check(cuMemcpyHtoD(image->pointer + bindings[index].offset,
                        views[index].payload->data(), views[index].payload->size()),
            "upload final Resident operand");
    }
    check(cuCtxSynchronize(), "complete Resident uploads before activation");
    auto model = bridge::load_bridge_plan(
        argv[3], argv[4], source_plan_sha,
        {reinterpret_cast<void*>(image->pointer), image_bytes, image}, bindings);
    auto capture_owner = std::make_shared<PinnedCapture>(context);
    auto capture = std::shared_ptr<acceptance::SharedOutputCaptureV1>(
        capture_owner, capture_owner->value);
    mirage::KernelRegistry kernels;
    kernels.register_resident_plugin(resident::resident_plugin(),
        std::make_shared<const resident::RouterActivationInput>(
            resident::RouterActivationInput{context->context, context}));
    kernels.register_resident_plugin(resident::shared_expert_plugin(),
        std::make_shared<const resident::SharedExpertActivationInput>(
            resident::SharedExpertActivationInput{
                {argv[8], argv[9]}, context->context, context, observe_shared, capture}));
    kernels.register_routed_expert_plugin(routed::routed_m1_plugin(),
        std::make_shared<const routed::RoutedM1ActivationInput>(
            routed::RoutedM1ActivationInput{argv[7], context->context, context}));
    auto pool = mirage::PackageRuntime::activate(argv[6], kernels);
    auto* const observed_pool = pool.get();
    auto store = std::make_shared<candidate::PackageRuntimeExpertStore>(std::move(pool), 1);
    auto platform = std::make_shared<cuda::CudaExecutionPlatform>(cuda::make_cuda_runtime_api());
    FixtureTransfer transfer;
    static_cast<void>(acceptance::run(
        {std::move(model), platform, store,
         {shared.artifacts.at("ffn_input"),
          shared.receipt.at("artifacts").at("ffn_input").at("sha256").get_ref<const std::string&>()},
         capture}, kernels, transfer, [observed_pool] { return observed_pool->snapshot(); },
        &diagnostic, &evidence));
    const auto numerical = acceptance::verify_reference(evidence, {
        router.artifacts.at("route_ids"), router.artifacts.at("route_weights"),
        shared.artifacts.at("routed_output"), shared.artifacts.at("shared_output"),
        shared.artifacts.at("combined_output")});
    const auto after = platform->snapshot();
    require(after.active_device_allocations == 0 && after.active_host_allocations == 0 &&
                after.active_device_bytes == 0 && after.active_host_bytes == 0 &&
                after.active_streams == 0 && after.active_events == 0,
            "Bridge ModelRuntime retained platform resources after destruction");
    result = {{"schema_version", 1}, {"kind", "glm-moe-dsa-native-ffn-bridge-result"},
              {"target", shared.receipt.at("target")},
              {"fixture_sha256", shared.receipt_sha256}, {"bridge_plan_sha256", argv[4]},
              {"activation_sha256", mirage::detail::sha256_hex(activation_bytes)},
              {"resident_placement", placements}, {"resident_allocation_bytes", image_bytes},
              {"reserved_session_bytes", evidence.reserved_session_bytes},
              {"reset_count", evidence.reset_count},
              {"pool_before", pool_snapshot(evidence.pool_before)},
              {"steps", Json::array()}, {"platform_resources_after_runtime", 0},
              {"oracle_output_uploads", 0}, {"native_allocation_tracing", false},
              {"filesystem_syscall_tracing", false},
              {"registered_arena_memcheck_proven", false},
              {"scope", "official frozen FFN input; real Router, Expert Faults, routed/shared; not a full layer/model"}};
    for (std::size_t index = 0; index < evidence.steps.size(); ++index) {
      const auto& scores = numerical[index];
      result["steps"].push_back({{"numerical", {
                         {"route_weights", metric(scores.route_weights)},
                         {"routed", metric(scores.routed_output)},
                         {"shared", metric(scores.shared_output)},
                         {"combined", metric(scores.combined_output)}}}});
    }
  }
  require(context.use_count() == 1, "Bridge leaked CUDA context ownership");
  context.reset();
  result["native_owners_released"] = true;
  result["passed"] = true;
}

void save_observations(const Path& output,
                       const acceptance::ExecutionEvidenceV1& evidence, Json& result) {
  result["completed_steps"] = evidence.completed_steps;
  result["reset_count"] = evidence.reset_count;
  result["reserved_session_bytes"] = evidence.reserved_session_bytes;
  result["pool_before"] = pool_snapshot(evidence.pool_before);
  if (!result.contains("steps")) result["steps"] = Json::array();
  for (std::size_t index = 0; index < evidence.completed_steps; ++index) {
    const auto& step = evidence.steps[index];
    const auto prefix = "step-" + std::to_string(index) + "-";
    auto demand = Json::array();
    for (const auto& key : step.demand) demand.push_back({key.layer_id, key.expert_id});
    auto& row = result["steps"][index];
    row["demand"] = demand;
    row["route_ids"] = step.route_ids;
    row["pool_after"] = pool_snapshot(step.pool_after);
    row["artifacts"] = {
        {"route_ids", save_array(output, prefix + "ids.raw", step.route_ids)},
        {"route_weights", save_array(output, prefix + "weights.raw", step.route_weights)},
        {"routed", save_array(output, prefix + "routed.raw", step.routed_output)},
        {"shared", save_array(output, prefix + "shared.raw", step.shared_output)},
        {"combined", save_array(output, prefix + "combined.raw", step.combined_output)}};
  }
}

void sync_directory(const Path& directory) {
  const int fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
  require(fd >= 0, "Bridge output directory disappeared");
  const int synced = ::fsync(fd);
  const int closed = ::close(fd);
  require(synced == 0 && closed == 0, "Bridge receipt directory sync/close failed");
}

void publish_receipt(const Path& output, const Json& result) {
  const auto encoded = result.dump(2) + "\n";
  // canonical handles relative paths and trailing slashes: mkdir changed the
  // actual parent directory, which must be durable as well as its child.
  const auto parent = std::filesystem::canonical(output).parent_path();
  write_new(output / "receipt.json.partial", std::as_bytes(std::span(encoded)));
  bool published = false;
  try {
    std::filesystem::rename(output / "receipt.json.partial", output / "receipt.json");
    published = true;
    sync_directory(output);
    sync_directory(parent);
  } catch (...) {
    if (published) {
      // Retract only our own root, preserving all actual execution artifacts.
      require(::unlink((output / "receipt.json").c_str()) == 0,
              "Bridge receipt retraction failed; output is untrusted");
      try {
        sync_directory(output);
      } catch (...) {
        throw std::runtime_error("Bridge receipt retraction sync failed; output is untrusted");
      }
    }
    throw;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 11) {
    std::cerr << "usage: " << argv[0]
              << " FIXTURE FIXTURE_SHA PLAN PLAN_SHA SOURCE_PLAN_SHA ACTIVATION"
                 " ROUTED_BUNDLE W13_BUNDLE W2_BUNDLE NEW_OUTPUT_DIR\n";
    return 2;
  }
  acceptance::DemandDiagnosticV1 diagnostic;
  acceptance::ExecutionEvidenceV1 evidence;
  Json result{{"schema_version", 1}, {"kind", "glm-moe-dsa-native-ffn-bridge-result"},
              {"passed", false}, {"fixture_sha256", argv[2]},
              {"bridge_plan_sha256", argv[4]}, {"source_plan_sha256", argv[5]}};
  const Path output = argv[10];
  bool output_owned = false;
  try {
    const auto shared = resident::acceptance::load_fixture(argv[1], argv[2]);
    const auto router = resident::acceptance::load_router_fixture(argv[1], argv[2]);
    result["target"] = shared.receipt.at("target");
    require(std::filesystem::create_directory(output), "Bridge output directory must be fresh");
    output_owned = true;
    std::filesystem::permissions(output, std::filesystem::perms::owner_all);
    execute(argv, shared, router, diagnostic, evidence, result);
  } catch (const std::exception& error) {
    result["passed"] = false;
    result["error"] = error.what();
    result["reached_acquire"] = diagnostic.reached_acquire;
    result["step"] = diagnostic.step;
    result["demand"] = Json::array();
    for (std::size_t index = 0; index < diagnostic.demand_count; ++index) {
      result["demand"].push_back({diagnostic.demand[index].layer_id,
                                   diagnostic.demand[index].expert_id});
    }
  }
  if (output_owned) {
    try {
      // Persist completed actual observations even after an execution/numerical
      // rejection. No partially captured tensor can become acceptance evidence.
      save_observations(output, evidence, result);
      publish_receipt(output, result);
    } catch (const std::exception& error) {
      result["passed"] = false;
      result["publication_error"] = error.what();
    }
  }
  const bool passed = result.at("passed").get<bool>();
  (passed ? std::cout : std::cerr)
      << result.dump(2, ' ', false, Json::error_handler_t::replace) << '\n';
  return passed ? 0 : 1;
}
