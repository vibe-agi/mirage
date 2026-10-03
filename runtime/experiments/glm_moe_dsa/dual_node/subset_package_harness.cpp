// D2 only: real PackageRuntime leases and a previously qualified native p0
// frame. This is a decomposition Oracle, NOT a full-model input mechanism.
#include "mirage/backends/deepgemm_aot/routed/driver_routed_bundle.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"
#include "mirage/package_runtime.hpp"
#include "fixed_routed_expert_contract.hpp"
#include "prefix3_probe.hpp"
#include "sha256.hpp"

#include <cuda.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace r = mirage::backends::deepgemm_aot::routed;
namespace p = mirage::experiments::prefix3_probe;
namespace g = mirage::experiments::glm_moe_dsa;
using Json = nlohmann::json;
namespace {
constexpr auto layout = r::RoutedM1WorkspaceLayout::frozen();
constexpr std::size_t hidden_bytes = 12'288;
constexpr std::size_t sequence_bytes = 63'369'800;
static_assert(65 * p::frame_bytes == sequence_bytes);
constexpr const char* sequence_sha = "06101687cfc8acc75fd4179f158ea66b549c36cb1e36b8b2919b1033a6a21eec";
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(CUresult result, const char* operation) {
  require(result == CUDA_SUCCESS, operation);
}
void success(mirage::KernelStatusV1 status) {
  require(status == mirage::KernelStatusV1::success, "AOT launch rejected or failed");
}
struct Context {
  CUdevice device{};
  CUcontext context{};
  Context() {
    check(cuInit(0), "cuInit");
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary");
    if (cuCtxSetCurrent(context) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      throw std::runtime_error("set primary context");
    }
  }
  ~Context() {
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
struct Buffer {
  CUdeviceptr pointer{};
  std::size_t bytes;
  explicit Buffer(std::size_t count) : bytes(count) { check(cuMemAlloc(&pointer, bytes), "cuMemAlloc"); }
  ~Buffer() { if (cuMemFree(pointer) != CUDA_SUCCESS) std::terminate(); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void* data() const { return reinterpret_cast<void*>(pointer); }
};
struct Stream {
  CUstream value{};
  Stream() { check(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "create stream"); }
  ~Stream() {
    if (cuStreamSynchronize(value) != CUDA_SUCCESS ||
        cuStreamDestroy(value) != CUDA_SUCCESS) std::terminate();
  }
};
struct Lease {
  mirage::ExpertLeaseSet value;
  CUstream stream;
  Lease(mirage::PackageRuntime& runtime, std::span<const mirage::ExpertKey> keys, CUstream s)
      : value(runtime.acquire_set(keys)), stream(s) {}
  ~Lease() {
    // Even a failed primitive may have queued prior work. Do not unpin first.
    if (cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    try { value.release(); } catch (...) { std::terminate(); }
  }
};

std::vector<std::byte> read_sequence(const char* path) {
  const int fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
  require(fd >= 0, "open qualified sequence");
  struct Close { int fd; ~Close() { ::close(fd); } } closer{fd};
  struct stat before{}, after{};
  require(::fstat(fd, &before) == 0 && S_ISREG(before.st_mode) &&
          before.st_size == static_cast<off_t>(sequence_bytes), "qualified sequence is not a bounded regular file");
  std::vector<std::byte> raw(sequence_bytes);
  std::size_t offset{};
  while (offset < raw.size()) {
    const auto count = ::pread(fd, raw.data() + offset, raw.size() - offset, static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    require(count > 0, "short qualified sequence");
    offset += static_cast<std::size_t>(count);
  }
  require(::fstat(fd, &after) == 0 && before.st_dev == after.st_dev && before.st_ino == after.st_ino &&
          before.st_size == after.st_size && before.st_mtim.tv_sec == after.st_mtim.tv_sec &&
          before.st_mtim.tv_nsec == after.st_mtim.tv_nsec && before.st_ctim.tv_sec == after.st_ctim.tv_sec &&
          before.st_ctim.tv_nsec == after.st_ctim.tv_nsec, "qualified sequence changed during read");
  require(mirage::detail::sha256_hex(raw) == sequence_sha, "qualified sequence SHA differs");
  return raw;
}
std::span<const std::byte> role(const std::vector<std::byte>& raw, std::string_view name) {
  const auto it = std::find_if(p::roles.begin(), p::roles.end(), [&](const auto& v) {
    return v.layer == 3 && v.name == name;
  });
  require(it != p::roles.end() && it->offset <= p::frame_bytes && it->bytes <= p::frame_bytes - it->offset,
          "missing p0 observation role");
  return std::span(raw).subspan(it->offset, it->bytes);
}
mirage::RoutedExpertBindingV1 binding(const Lease& lease, mirage::ExpertKey key) {
  const auto entries = lease.value.experts();
  const auto it = std::find_if(entries.begin(), entries.end(), [&](const auto& v) { return v.key == key; });
  require(it != entries.end() && it->device_block && it->generation && it->block_bytes == 38'043'648,
          "actual Package Lease does not contain requested Expert");
  return {key.layer_id, key.expert_id, it->page_index, it->generation, it->device_block, it->block_bytes};
}

Json run(const char* activation, const char* bundle, const char* capture) {
  const auto raw = read_sequence(capture);
  const auto input = role(raw, "ffn_input"), ids = role(raw, "route_ids");
  const auto weights = role(raw, "route_weights"), expected = role(raw, "routed_expert_output");
  require(input.size() == hidden_bytes && expected.size() == hidden_bytes && ids.size() == 32 && weights.size() == 32,
          "frozen p0 observation shape differs");
  std::array<std::int32_t, 8> route_ids{};
  std::memcpy(route_ids.data(), ids.data(), ids.size());
  std::array<mirage::ExpertKey, 8> keys{};
  for (std::size_t i = 0; i < keys.size(); ++i) {
    require(route_ids[i] >= 0 && route_ids[i] < 256 &&
            std::find(route_ids.begin(), route_ids.begin() + i, route_ids[i]) == route_ids.begin() + i,
            "frozen actual Router IDs are invalid");
    keys[i] = {3, static_cast<std::uint32_t>(route_ids[i])};
  }
  auto context = std::make_shared<Context>();
  mirage::KernelRegistry registry;
  registry.register_routed_expert_plugin(r::routed_m1_plugin(),
      std::make_shared<const r::RoutedM1ActivationInput>(r::RoutedM1ActivationInput{bundle, context->context, context}));
  auto runtime = mirage::PackageRuntime::activate(activation, registry);
  require(runtime->snapshot().arena_slots == 8, "D2 requires the original eight-slot bounded Arena");
  auto primitives = r::DriverRoutedM1Bundle::activate(bundle);
  const g::FixedDescriptorBundle descriptor(3);
  runtime->validate_routed_node(descriptor.node(), descriptor.domain());
  Buffer hidden(hidden_bytes), ids_device(32), weights_device(32), output(hidden_bytes), workspace(descriptor.node().workspace_bytes);
  Stream stream;
  check(cuMemcpyHtoD(hidden.pointer, input.data(), input.size()), "upload actual hidden");
  check(cuMemcpyHtoD(ids_device.pointer, ids.data(), ids.size()), "upload actual IDs");
  check(cuMemcpyHtoD(weights_device.pointer, weights.data(), weights.size()), "upload actual weights");
  std::array<std::byte, 98'304> control_routes{}, observed_routes{};
  std::array<std::byte, hidden_bytes> observed{};
  std::array<std::byte, 6'144> control_quant{}, observed_quant{};
  std::array<std::byte, 192> control_scale{}, observed_scale{};
  std::array<mirage::RoutedExpertBindingV1, 8> bindings{};
  const std::array<const void*, 3> inputs{hidden.data(), ids_device.data(), weights_device.data()};
  const std::array<void*, 1> outputs{output.data()};
  const auto snapshot_before = runtime->snapshot();
  {
    Lease lease(*runtime, keys, stream.value);
    for (std::size_t i = 0; i < 8; ++i) bindings[i] = binding(lease, keys[i]);
    check(cuMemsetD8Async(workspace.pointer, 0, workspace.bytes, stream.value), "zero control scratch");
    lease.value.launch_routed({&descriptor.node(), &descriptor.domain(), bindings.data(), 8,
        inputs.data(), outputs.data(), nullptr, nullptr, workspace.data(), workspace.bytes, 1, 1, 0, stream.value});
    check(cuStreamSynchronize(stream.value), "control completion");
    check(cuMemcpyDtoH(control_routes.data(), workspace.pointer + layout.route_outputs_bf16.offset, control_routes.size()), "control route outputs");
    check(cuMemcpyDtoH(control_quant.data(), workspace.pointer + layout.input_fp8.offset, control_quant.size()), "control hidden quant");
    check(cuMemcpyDtoH(control_scale.data(), workspace.pointer + layout.input_scale_i32.offset, control_scale.size()), "control complete scale");
    check(cuMemcpyDtoH(observed.data(), output.pointer, observed.size()), "control reduced output");
    require(std::equal(observed.begin(), observed.end(), expected.begin()), "complete local Plugin differs from frozen qualified p0 bytes");
  }
  const auto cold = runtime->snapshot();
  require(cold.filesystem_reads - snapshot_before.filesystem_reads == 8 && cold.pinned_pages == 0,
          "D2 cold control Fault/Lease closure differs");
  Json cases = Json::array();
  constexpr std::array<std::array<std::uint32_t, 8>, 4> orders{{
      {0,1,2,3,4,5,6,7}, {0,1,2,3,4,5,6,7}, {7,0,5,2,6,1,4,3}, {7,6,5,4,3,2,1,0}}};
  constexpr std::array<std::size_t, 4> splits{0,1,4,8};
  for (std::size_t repetition = 0; repetition < 3; ++repetition) {
    for (std::size_t mode = 0; mode < orders.size(); ++mode) {
      const auto start = std::chrono::steady_clock::now();
      check(cuMemsetD8Async(workspace.pointer, 0xa5, workspace.bytes, stream.value), "poison candidate scratch");
      for (std::size_t owner = 0; owner < 2; ++owner) {
        const auto begin = owner == 0 ? 0 : splits[mode];
        const auto count = owner == 0 ? splits[mode] : 8 - splits[mode];
        if (!count) {
          success(r::launch_routed_m1_subset(*primitives, {&descriptor.node(), &descriptor.domain()}));
          continue;
        }
        std::array<mirage::ExpertKey, 8> demand{};
        for (std::size_t i = 0; i < count; ++i) demand[i] = keys[orders[mode][begin + i]];
        Lease lease(*runtime, std::span(demand).first(count), stream.value);
        for (std::size_t i = 0; i < count; ++i) bindings[i] = binding(lease, demand[i]);
        success(r::launch_routed_m1_subset(*primitives, {&descriptor.node(), &descriptor.domain(),
            bindings.data(), orders[mode].data() + begin, count, hidden.data(), hidden.bytes,
            workspace.data(), workspace.bytes, stream.value}));
      }
      success(primitives->weighted_reduce({workspace.pointer + layout.route_outputs_bf16.offset,
          layout.route_outputs_bf16.bytes, weights_device.pointer, weights_device.bytes,
          output.pointer, output.bytes, stream.value}));
      check(cuStreamSynchronize(stream.value), "candidate completion");
      check(cuMemcpyDtoH(observed_routes.data(), workspace.pointer + layout.route_outputs_bf16.offset, observed_routes.size()), "candidate route outputs");
      check(cuMemcpyDtoH(observed_quant.data(), workspace.pointer + layout.input_fp8.offset, observed_quant.size()), "candidate hidden quant");
      check(cuMemcpyDtoH(observed_scale.data(), workspace.pointer + layout.input_scale_i32.offset, observed_scale.size()), "candidate complete scale");
      check(cuMemcpyDtoH(observed.data(), output.pointer, observed.size()), "candidate reduced output");
      require(observed_routes == control_routes && observed_quant == control_quant && observed_scale == control_scale &&
              std::equal(observed.begin(), observed.end(), expected.begin()), "subset decomposition is not bit-exact");
      const auto snapshot = runtime->snapshot();
      require(snapshot.pinned_pages == 0 && snapshot.loading_pages == 0 && snapshot.filesystem_reads == cold.filesystem_reads,
              "warm subset Fault/Lease retirement differs");
      cases.push_back({{"repetition", repetition}, {"split", splits[mode]}, {"order", orders[mode]},
          {"bit_exact", true}, {"wall_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count()}});
    }
  }
  runtime->shutdown();
  return {{"kind", "private-real-package-subset-decomposition"}, {"schema_version", 1},
      {"source_sequence_sha256", sequence_sha}, {"layer", 3}, {"position", 0}, {"actual_route_ids", route_ids},
      {"input_sha256", mirage::detail::sha256_hex(input)}, {"weights_sha256", mirage::detail::sha256_hex(weights)},
      {"expected_output_sha256", mirage::detail::sha256_hex(expected)},
      {"control_route_outputs_sha256", mirage::detail::sha256_hex(control_routes)},
      {"cold_reads", 8}, {"warm_reads", 0}, {"cases", cases},
      {"two_physical_nodes_executed", false}, {"full_model_executed", false}};
}
}  // namespace
int main(int argc, char** argv) {
  try {
    require(argc == 4, "usage: subset_package_harness POOL_ACTIVATION AOT_ROUTED QUALIFIED_SEQUENCE");
    std::cout << run(argv[1], argv[2], argv[3]).dump(2) << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "D2 subset harness: " << error.what() << '\n';
    return 1;
  }
}
