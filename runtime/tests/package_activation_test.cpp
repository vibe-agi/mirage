#include "mirage/package_runtime.hpp"
#include "mirage/device_page_table.hpp"

#include "sha256.hpp"
#include "runtime_test_access.hpp"
#include "package_catalog.hpp"

#include <nlohmann/json.hpp>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <functional>
#include <fstream>
#include <iostream>
#include <iterator>
#include <latch>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

std::atomic_bool forbid_allocations{false};
std::atomic<std::uint64_t> banned_allocations{0};
thread_local bool allocation_ban_owner = false;

#ifdef MIRAGE_TEST_CUDA_COPY_WRAPPER
std::atomic_bool fail_device_upload{false};
std::atomic_bool corrupt_device_readback{false};
extern "C" cudaError_t __real_cudaMemcpy(void*, const void*, std::size_t, cudaMemcpyKind);
extern "C" cudaError_t __wrap_cudaMemcpy(void* target, const void* source,
                                        std::size_t bytes, cudaMemcpyKind kind) {
  if (kind == cudaMemcpyHostToDevice && fail_device_upload.exchange(false)) {
    return cudaErrorInvalidValue;
  }
  const auto status = __real_cudaMemcpy(target, source, bytes, kind);
  if (status == cudaSuccess && bytes && kind == cudaMemcpyDeviceToHost &&
      corrupt_device_readback.exchange(false)) {
    static_cast<std::byte*>(target)[0] ^= std::byte{1};
  }
  return status;
}
#endif

void* operator new(const std::size_t size) {
  if (forbid_allocations.load(std::memory_order_relaxed)) {
    banned_allocations.fetch_add(1, std::memory_order_relaxed);
    if (allocation_ban_owner) throw std::bad_alloc();
  }
  if (void* pointer = std::malloc(size); pointer != nullptr) return pointer;
  throw std::bad_alloc();
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

using Json = nlohmann::json;
struct StressEvidence {
  std::uint64_t synchronous_faults{0};
  std::uint64_t synchronous_reads{0};
  std::int64_t synchronous_rss_delta_pages{0};
  std::uint64_t ring_reads{0};
  std::int64_t ring_rss_delta_pages{0};
};

StressEvidence stress_evidence;
constexpr std::size_t slot_bytes = 4096;
constexpr std::string_view model_id = "fixture/target";
constexpr std::string_view revision = "fixture-revision";
const std::string layout_digest(64, 'a');
constexpr std::string_view kernel_id = "fixture-expert-kernel-v1";
constexpr std::string_view quantization_id = "fixture-quantization-v1";

#if defined(__SANITIZE_ADDRESS__)
constexpr bool address_sanitized = true;
#else
constexpr bool address_sanitized = false;
#endif

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// No allocation after activation (Memory Rule H2): the testing thread throws
// on an allocation; any thread's allocation (e.g. the store's I/O thread) is
// counted and fails the run at exit.
struct AllocationBan {
  AllocationBan() {
    allocation_ban_owner = true;
    forbid_allocations.store(true, std::memory_order_relaxed);
  }
  ~AllocationBan() {
    forbid_allocations.store(false, std::memory_order_relaxed);
    allocation_ban_owner = false;
  }
};

std::uint64_t timespec_ns(const timespec value) {
  return static_cast<std::uint64_t>(value.tv_sec) * 1'000'000'000ULL +
         static_cast<std::uint64_t>(value.tv_nsec);
}

std::uint64_t current_rss_pages() {
  const auto descriptor = ::open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
  if (descriptor < 0) throw std::runtime_error("cannot open /proc/self/statm");
  char buffer[128]{};
  const auto bytes = ::read(descriptor, buffer, sizeof(buffer) - 1);
  ::close(descriptor);
  if (bytes <= 0) throw std::runtime_error("cannot read /proc/self/statm");
  unsigned long total = 0;
  unsigned long resident = 0;
  if (std::sscanf(buffer, "%lu %lu", &total, &resident) != 2) {
    throw std::runtime_error("cannot parse /proc/self/statm");
  }
  static_cast<void>(total);
  return resident;
}

std::size_t open_descriptor_count() {
  return static_cast<std::size_t>(std::distance(
      std::filesystem::directory_iterator("/proc/self/fd"),
      std::filesystem::directory_iterator()));
}

void require_bounded_rss(const std::uint64_t before,
                         const std::uint64_t after,
                         const char* message) {
  const auto page_bytes = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
  const auto sanitizer_allowance =
      address_sanitized ? (64ULL * 1024ULL * 1024ULL) / page_bytes : 0ULL;
  require(after <= before + sanitizer_allowance, message);
}

void write_bytes(const std::filesystem::path& path,
                 const std::vector<std::byte>& bytes) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  if (!stream) throw std::runtime_error("fixture byte write failed");
}

void write_json(const std::filesystem::path& path, const Json& value) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream << value.dump(2) << '\n';
  if (!stream) throw std::runtime_error("fixture JSON write failed");
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>());
}

struct TemporaryDirectory {
  TemporaryDirectory() {
    auto pattern = (std::filesystem::temp_directory_path() /
                    "mirage-activation-test.XXXXXX")
                       .string();
    buffer.assign(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    const auto* created = ::mkdtemp(buffer.data());
    if (created == nullptr) {
      throw std::runtime_error("mkdtemp failed: " +
                               std::string(std::strerror(errno)));
    }
    path = created;
  }

  ~TemporaryDirectory() { std::filesystem::remove_all(path); }

  std::vector<char> buffer;
  std::filesystem::path path;
};

struct PackageFixture {
  std::filesystem::path directory;
  std::filesystem::path binding;
  std::string owner;
  std::string package_identity;
};

void mutate_index(PackageFixture& package,
                  const std::function<void(Json&)>& mutation) {
  const auto index_path = package.directory / "index.json";
  auto index = Json::parse(read_text(index_path));
  mutation(index);
  write_json(index_path, index);
  package.package_identity =
      mirage::detail::sha256_hex(read_text(index_path));
  auto binding = Json::parse(read_text(package.binding));
  binding["index_sha256"] = package.package_identity;
  write_json(package.binding, binding);
}

void mutate_binding(PackageFixture& package,
                    const std::function<void(Json&)>& mutation) {
  auto binding = Json::parse(read_text(package.binding));
  mutation(binding);
  write_json(package.binding, binding);
}

PackageFixture make_package(const std::filesystem::path& root,
                            const std::string& name,
                            const std::string& owner,
                            const std::uint32_t expert_id,
                            const std::string& selected_kernel =
                                std::string(kernel_id),
                            const std::size_t block_bytes = slot_bytes,
                            const std::string& selected_quantization =
                                std::string(quantization_id),
                            const std::string& operand_role = "fixture_weight",
                            const std::size_t pack_offset = 0) {
  const auto directory = root / "packages" / name;
  std::filesystem::create_directories(directory);
  std::vector<std::byte> payload(pack_offset + block_bytes);
  for (std::size_t index = 0; index < block_bytes; ++index) {
    payload[pack_offset + index] =
        static_cast<std::byte>((expert_id + index) % 251U);
  }
  const auto pack_path = directory / "experts.pack";
  write_bytes(pack_path, payload);
  const auto pack_digest = mirage::detail::sha256_hex(payload);
  const auto block_digest = mirage::detail::sha256_hex(
      std::span(payload).subspan(pack_offset, block_bytes));
  const Json fixture_sources = Json::array(
      {{{"name", "fixture.source"},
        {"shard", "fixture.safetensors"},
        {"offset", 0},
        {"length", block_bytes},
        {"sha256", block_digest}}});
  const Json index = {
      {"schema_version", 1},
      {"package_kind", "fixture-execution-package"},
      {"scope", "fixture"},
      {"compiler_id", "fixture-compiler"},
      {"model_id", model_id},
      {"revision", revision},
      {"source_layout_sha256", layout_digest},
      {"source_manifest_sha256", std::string(64, 'b')},
      {"config_sha256", std::string(64, 'c')},
      {"owner", owner},
      {"target_sm", "sm_fixture"},
      {"kernel_id", selected_kernel},
      {"kernel_plugin_abi", 1},
      {"quantization_id", selected_quantization},
      {"quantization", {{"method", "fixture"}}},
      {"workspace", {{"bytes_per_token", 256}, {"max_tokens", 1}}},
      {"alignment", slot_bytes},
      {"pack_gap_bytes", 0},
      {"arena_slot_bytes", block_bytes},
      {"data_bytes", block_bytes},
      {"padding_bytes", pack_offset},
      {"pack_bytes", payload.size()},
      {"pack_sha256", pack_digest},
      {"blocks",
       {{{"layer_id", 7},
         {"expert_id", expert_id},
         {"owner", owner},
         {"pack_offset", pack_offset},
         {"useful_bytes", block_bytes},
         {"stored_bytes", block_bytes},
         {"padding_bytes", 0},
         {"sha256", block_digest},
         {"tensors",
          {{{"role", operand_role},
            {"block_offset", 0},
            {"length", block_bytes},
            {"dtype", "U8"},
            {"shape", {block_bytes}},
            {"element_strides", {1}},
            {"sha256", block_digest},
            {"sources", fixture_sources}}}}}}}};
  const auto index_path = directory / "index.json";
  write_json(index_path, index);
  const auto package_identity =
      mirage::detail::sha256_hex(read_text(index_path));

  struct stat status {};
  if (::stat(pack_path.c_str(), &status) != 0) {
    throw std::runtime_error("fixture stat failed");
  }
  const auto binding = root / "bindings" / (name + ".json");
  std::filesystem::create_directories(binding.parent_path());
  write_json(
      binding,
      Json{{"schema_version", 1},
           {"package_kind", "fixture-execution-package"},
           {"index_sha256", package_identity},
           {"model_id", model_id},
           {"revision", revision},
           {"layout_sha256", layout_digest},
           {"owner", owner},
           {"pack_relative_path", "experts.pack"},
           {"pack_sha256", pack_digest},
           {"content_verified", true},
           {"reader_mode", "direct-pread"},
           {"resolved_path", pack_path.string()},
           {"file",
            {{"device", static_cast<std::uint64_t>(status.st_dev)},
             {"inode", static_cast<std::uint64_t>(status.st_ino)},
             {"size", static_cast<std::uint64_t>(status.st_size)},
             {"mtime_ns", timespec_ns(status.st_mtim)},
             {"ctime_ns", timespec_ns(status.st_ctim)}}}});
  return PackageFixture{directory, binding, owner, package_identity};
}

std::filesystem::path make_manifest(
    const std::filesystem::path& root,
    const std::vector<PackageFixture>& packages,
    const std::string& io_mode = "direct-pread",
    std::size_t arena_slots = 0,
    const std::string& fault_integrity = "retained-fd",
    const std::size_t prewarm_blocks = 0) {
  Json references = Json::array();
  for (const auto& package : packages) {
    references.push_back(
        {{"role", "routed-experts"},
         {"owner", package.owner},
         {"package_dir", std::filesystem::relative(package.directory, root).string()},
         {"binding_receipt",
          std::filesystem::relative(package.binding, root).string()},
         {"package_sha256", package.package_identity}});
  }
  const auto path = root / "activation.json";
  if (arena_slots == 0) arena_slots = packages.size();
  const auto io_uring = io_mode == "io-uring-direct";
  write_json(path,
             Json{{"schema_version", 1},
                  {"runtime_abi", "mirage-package-runtime-v1"},
                  {"target",
                   {{"model_id", model_id},
                    {"revision", revision},
                    {"source_layout_sha256", layout_digest},
                    {"target_sm", "sm_fixture"}}},
                  {"packages", references},
                  {"arena", {{"slots", arena_slots}, {"demand_slots", 2}}},
                  {"io",
                   {{"mode", io_mode},
                    {"queue_depth", arena_slots},
                    {"prewarm_blocks", prewarm_blocks},
                    {"register_files", io_uring},
                    {"register_buffers", io_uring ? "required" : "disabled"}}},
                  {"integrity",
                   {{"activation", "verified-local-binding"},
                    {"fault", fault_integrity}}}});
  return path;
}

bool validate_fixture(const mirage::PackageKernelDescriptor* descriptor,
                      const char** reason) {
  const auto valid = descriptor != nullptr && descriptor->kernel_id != nullptr &&
                     descriptor->kernel_id == kernel_id &&
                     descriptor->target_sm != nullptr &&
                     std::string_view(descriptor->target_sm) == "sm_fixture" &&
                     descriptor->quantization_id != nullptr &&
                     descriptor->quantization_id == quantization_id &&
                     descriptor->slot_bytes == slot_bytes &&
                     descriptor->workspace_bytes_per_token == 256 &&
                     descriptor->view_count == 1 &&
                     descriptor->views != nullptr &&
                     descriptor->views[0].role != nullptr &&
                     std::string_view(descriptor->views[0].role) ==
                         "fixture_weight" &&
                     descriptor->views[0].dtype == mirage::ScalarType::uint8;
  if (!valid && reason != nullptr) *reason = "fixture descriptor differs";
  return valid;
}

std::atomic<std::uint64_t> fixture_launches{0};
std::atomic<std::size_t> workspace_launches{0};
std::array<std::atomic<std::uintptr_t>, 2> observed_workspaces{};
std::atomic<std::uint64_t> routed_creates{0};
std::atomic<std::uint64_t> routed_destroys{0};
std::atomic<std::uint64_t> routed_launches{0};
std::atomic<std::uint64_t> routed_validations{0};
std::atomic<std::int32_t> routed_result{
    static_cast<std::int32_t>(mirage::KernelStatusV1::success)};

std::int32_t launch_fixture(const mirage::ExpertLaunch*) {
  fixture_launches.fetch_add(1, std::memory_order_relaxed);
  return 0;
}

std::int32_t capture_workspace(const mirage::ExpertLaunch* launch) {
  const auto index = workspace_launches.fetch_add(1, std::memory_order_relaxed);
  if (launch == nullptr || launch->workspace == nullptr ||
      index >= observed_workspaces.size()) {
    return 1;
  }
  observed_workspaces[index].store(
      reinterpret_cast<std::uintptr_t>(launch->workspace),
      std::memory_order_relaxed);
  return 0;
}

struct RoutedFixtureContext {
  std::size_t block_bytes;
};

void* create_routed_fixture(const void*,
                            const mirage::PackageKernelDescriptor* descriptor,
                            const char** reason) {
  if (!validate_fixture(descriptor, reason) ||
      descriptor->block_alignment != slot_bytes ||
      descriptor->workspace_max_tokens != 2) {
    if (reason != nullptr) *reason = "routed fixture descriptor differs";
    return nullptr;
  }
  auto* context = static_cast<RoutedFixtureContext*>(
      std::malloc(sizeof(RoutedFixtureContext)));
  if (context == nullptr) {
    if (reason != nullptr) *reason = "routed fixture allocation failed";
    return nullptr;
  }
  context->block_bytes = descriptor->slot_bytes;
  routed_creates.fetch_add(1, std::memory_order_relaxed);
  return context;
}

void destroy_routed_fixture(void* opaque) {
  std::free(opaque);
  routed_destroys.fetch_add(1, std::memory_order_relaxed);
}

bool validate_routed_fixture_node(
    void* opaque, const mirage::ResidentNodeDescriptorV1* node,
    const mirage::RoutedDomainDescriptorV1* domain, const char** reason) {
  routed_validations.fetch_add(1, std::memory_order_relaxed);
  const auto valid = opaque != nullptr && node != nullptr && domain != nullptr &&
                     node->kernel_id != nullptr &&
                     std::string_view(node->kernel_id) == kernel_id &&
                     domain->layer_id == 7 && domain->expert_id_start == 0 &&
                     domain->expert_count == 256 && domain->top_k == 2;
  if (!valid && reason != nullptr) *reason = "routed fixture node differs";
  return valid;
}

std::int32_t launch_routed_fixture(
    void* opaque, const mirage::RoutedExpertLaunchV1* launch) {
  const auto* context = static_cast<const RoutedFixtureContext*>(opaque);
  if (context == nullptr || launch == nullptr || launch->routes == nullptr ||
      launch->route_count != 4 || launch->tokens != 2) {
    return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
  }
  for (std::size_t index = 0; index < launch->route_count; ++index) {
    if (launch->routes[index].device_block == nullptr ||
        launch->routes[index].block_bytes != context->block_bytes) {
      return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
    }
  }
  routed_launches.fetch_add(1, std::memory_order_relaxed);
  return routed_result.load(std::memory_order_relaxed);
}

const mirage::KernelPluginV1 fixture_plugin{
    mirage::kernel_plugin_abi_v1,
    "fixture-plugin",
    kernel_id.data(),
    nullptr,
    validate_fixture,
    nullptr,
    launch_fixture,
    nullptr,
};

constexpr std::string_view alternate_kernel_id = "alternate-expert-kernel-v9";
constexpr std::string_view alternate_quantization_id = "alternate-q-v1";

bool validate_alternate(const mirage::PackageKernelDescriptor* descriptor,
                        const char** reason) {
  const auto valid = descriptor != nullptr && descriptor->kernel_id != nullptr &&
                     descriptor->kernel_id == alternate_kernel_id &&
                     descriptor->quantization_id != nullptr &&
                     descriptor->quantization_id == alternate_quantization_id &&
                     descriptor->slot_bytes == 8192 &&
                     descriptor->view_count == 1 &&
                     descriptor->views != nullptr &&
                     descriptor->views[0].role != nullptr &&
                     std::string_view(descriptor->views[0].role) ==
                         "alternate_operand" &&
                     descriptor->views[0].bytes == 8192;
  if (!valid && reason != nullptr) *reason = "alternate descriptor differs";
  return valid;
}

const mirage::KernelPluginV1 alternate_plugin{
    mirage::kernel_plugin_abi_v1,
    "alternate-plugin",
    alternate_kernel_id.data(),
    nullptr,
    validate_alternate,
    nullptr,
    launch_fixture,
    nullptr,
};

mirage::KernelRegistry registry() {
  mirage::KernelRegistry result;
  result.register_plugin(fixture_plugin);
  return result;
}

mirage::KernelRegistry routed_registry() {
  mirage::KernelRegistry result;
  const std::array<const char*, 1> kernel_ids{kernel_id.data()};
  const mirage::RoutedExpertKernelPluginV1 plugin{
      mirage::kernel_plugin_abi_v1,
      "fixture-routed-plugin",
      kernel_ids.data(),
      kernel_ids.size(),
      validate_fixture,
      create_routed_fixture,
      destroy_routed_fixture,
      validate_routed_fixture_node,
      launch_routed_fixture,
  };
  result.register_routed_expert_plugin(plugin);
  return result;
}

std::size_t window_created{}, window_destroyed{}, window_launched{}, window_bound_calls{};
bool window_fail_create{};
mirage::PackageRuntime* window_stop_on_create{};
struct FixtureWindow {
  std::array<mirage::RoutedExpertBindingV1, 2> bindings;
  const mirage::DevicePageEntry* pages;
};
bool validate_window_node(void* parent, const mirage::ResidentNodeDescriptorV1* node,
                          const mirage::RoutedDomainDescriptorV1* domain, const char**) {
  return parent && node && domain && domain->layer_id == 7 && domain->expert_id_start == 1 &&
      domain->expert_count == 2 && domain->top_k == 2 && node->input_count == 1;
}
std::size_t fixture_window_bound(void*, const mirage::ResidentNodeDescriptorV1*,
                                const mirage::RoutedDomainDescriptorV1*) { ++window_bound_calls; return 1024; }
void* create_fixture_window(void* parent, const mirage::ResidentRoutedWindowV1* request, const char**) {
  if (window_fail_create) return nullptr;
  if (!request || !validate_window_node(parent, request->node, request->domain, nullptr) ||
      request->binding_count != 2 || request->page_count != 2 || !request->device_page_table ||
      request->allocation_limit_bytes < 1024 || request->bindings[0].expert_id != 1 ||
      request->bindings[1].expert_id != 2) return nullptr;
  auto* result = new FixtureWindow{{request->bindings[0], request->bindings[1]},
      static_cast<const mirage::DevicePageEntry*>(request->device_page_table)};
  ++window_created;
  if (window_stop_on_create) window_stop_on_create->shutdown();
  return result;
}
void destroy_fixture_window(void* value) { delete static_cast<FixtureWindow*>(value); ++window_destroyed; }
std::int32_t launch_fixture_window(void* opaque, const mirage::ResidentRoutedLaunchV1* request) {
  const auto& window = *static_cast<const FixtureWindow*>(opaque);
  for (const auto& binding : window.bindings) {
    const auto& page = window.pages[binding.page_index];
    if (page.ready != 1 || page.generation != binding.expected_generation ||
        page.address != reinterpret_cast<std::uintptr_t>(binding.device_block)) return 3;
  }
  if (!request || !request->arguments || !request->device_status) return 1;
  ++window_launched;
  return 0;
}
mirage::KernelRegistry resident_window_registry() {
  const std::array<const char*, 1> ids{kernel_id.data()};
  mirage::RoutedExpertKernelPluginV1 plugin{mirage::kernel_plugin_abi_v1, "fixture-window", ids.data(), 1,
      validate_fixture, create_routed_fixture, destroy_routed_fixture,
      validate_window_node, launch_routed_fixture,
      {fixture_window_bound, create_fixture_window, destroy_fixture_window, launch_fixture_window}};
  mirage::KernelRegistry result;
  result.register_routed_expert_plugin(plugin);
  return result;
}

void test_resident_window_owns_complete_pinned_domain_without_io() {
  TemporaryDirectory temporary;
  auto a = make_package(temporary.path, "a", "a", 1);
  auto b = make_package(temporary.path, "b", "b", 2);
  for (auto* p : {&a, &b}) mutate_index(*p, [](Json& j) { j["workspace"]["max_tokens"] = 2; });
  auto kernels = resident_window_registry();
  auto runtime = mirage::PackageRuntime::activate(
      make_manifest(temporary.path, {a, b}, "direct-pread", 2, "sha256", 2), kernels);
  runtime->wait_prewarm();  // prewarm is asynchronous; a Window needs a resident domain
  const mirage::RuntimeTensorDescriptorV1 input{"input", 8, mirage::ScalarType::uint8, 1, {8}, {1}};
  mirage::ResidentNodeDescriptorV1 node{"window", kernel_id.data(), "sm_fixture", 0, 16,
      &input, 1, nullptr, 0, nullptr, 0, nullptr, 0};
  const mirage::RoutedDomainDescriptorV1 domain{7, 1, 2, 2};
  runtime->validate_routed_node(node, domain);
  const auto before = runtime->snapshot();
  const auto parent_destroys = routed_destroys.load();
  const auto destroyed = window_destroyed;
  {
    auto window = runtime->prepare_resident_window(node, domain, 1024 * 1024);
    require(!window.empty() && runtime->snapshot().pinned_pages == 2 &&
                runtime->snapshot().filesystem_reads == before.filesystem_reads,
            "resident Window did not pin the complete domain without I/O");
    runtime.reset();
    require(routed_destroys.load() == parent_destroys, "Window lost its parent Kernel context");
    alignas(16) std::uint32_t status = 0;
    const void* pointers[]{&status};
    mirage::ResidentLaunchV1 launch{&node, pointers, nullptr, nullptr, nullptr, nullptr, 1, 1, 0,
        reinterpret_cast<void*>(16)};
    const auto count = window_launched;
    window.launch(launch, &status);
    require(window_launched == count + 1, "Window did not use retained Plugin callback");
    node.operation_id = "mutated";
    try { window.launch(launch, &status); throw std::runtime_error("mutated Window descriptor accepted"); }
    catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::unsupported_kernel, "Window descriptor error differs");
    }
  }
  require(window_destroyed == destroyed + 1 && routed_destroys.load() == parent_destroys + 1,
          "Window did not release native state/Lease/parent exactly once");
}

void test_resident_window_rejections_preserve_pins_and_no_io() {
  TemporaryDirectory temporary;
  auto a = make_package(temporary.path, "a", "a", 1);
  auto b = make_package(temporary.path, "b", "b", 2);
  for (auto* p : {&a, &b}) mutate_index(*p, [](Json& j) { j["workspace"]["max_tokens"] = 2; });
  auto kernels = resident_window_registry();
  const mirage::RuntimeTensorDescriptorV1 input{"input", 8, mirage::ScalarType::uint8, 1, {8}, {1}};
  const mirage::ResidentNodeDescriptorV1 node{"window", kernel_id.data(), "sm_fixture", 0, 16,
      &input, 1, nullptr, 0, nullptr, 0, nullptr, 0};
  const mirage::RoutedDomainDescriptorV1 domain{7, 1, 2, 2};
  constexpr std::size_t budget = 1024 * 1024;
  const auto reject = [&](mirage::PackageRuntime& pool, std::size_t bytes, mirage::RuntimeErrorCode expected) {
    try {
      static_cast<void>(pool.prepare_resident_window(node, domain, bytes));
      throw std::runtime_error("unsafe Resident Window was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == expected, "Resident Window rejection category differs");
    }
  };
  {
    auto cold = mirage::PackageRuntime::activate(make_manifest(temporary.path,
        {a, b}, "direct-pread", 2, "sha256", 1), kernels);
    cold->wait_prewarm();
    cold->validate_routed_node(node, domain);
    reject(*cold, budget, mirage::RuntimeErrorCode::unavailable_expert);
    require(cold->snapshot().filesystem_reads == 1 && cold->snapshot().pinned_pages == 0 &&
                cold->snapshot().ready_pages == 1, "partial Window attempted I/O or leaked first pin");
  }
  auto pool = mirage::PackageRuntime::activate(make_manifest(temporary.path,
      {a, b}, "direct-pread", 2, "sha256", 2), kernels);
  pool->wait_prewarm();
  const auto bound_calls = window_bound_calls;
  reject(*pool, budget, mirage::RuntimeErrorCode::unsupported_kernel); // no node receipt
  require(window_bound_calls == bound_calls, "unadmitted descriptor reached native bound callback");
  pool->validate_routed_node(node, domain);
  const auto created = window_created;
  reject(*pool, 1024, mirage::RuntimeErrorCode::resource_exhausted);
  require(window_created == created && pool->snapshot().pinned_pages == 0,
          "budget rejection reached Plugin preparation or pinned pages");
  window_fail_create = true;
  reject(*pool, budget, mirage::RuntimeErrorCode::unsupported_kernel);
  window_fail_create = false;
  require(pool->snapshot().pinned_pages == 0 && pool->snapshot().filesystem_reads == 2,
          "failed native Window creation did not unwind its private Lease");
  {
    auto first = pool->prepare_resident_window(node, domain, budget);
    auto second = pool->prepare_resident_window(node, domain, budget);
    reject(*pool, budget, mirage::RuntimeErrorCode::resource_exhausted); // two bounded demand slots
    require(pool->snapshot().pinned_pages == 2 && pool->snapshot().filesystem_reads == 2,
            "exhausted Window demand slots disturbed existing owners");
    auto moved = std::move(first);
    require(first.empty() && !moved.empty(), "Window move duplicated private Lease ownership");
  }
  require(pool->snapshot().pinned_pages == 0 && pool->snapshot().loading_pages == 0,
          "Window retirement leaked metadata pins");
  const auto destroyed = window_destroyed;
  window_stop_on_create = pool.get();
  reject(*pool, budget, mirage::RuntimeErrorCode::shutting_down);
  window_stop_on_create = nullptr;
  require(window_destroyed == destroyed + 1 && pool->snapshot().pinned_pages == 0,
          "shutdown during create published a Window or retained its private Lease");
  reject(*pool, budget, mirage::RuntimeErrorCode::shutting_down);
}

void test_registry_rejects_partial_resident_extension() {
  const std::array<const char*, 1> ids{kernel_id.data()};
  mirage::RoutedExpertKernelPluginV1 plugin{mirage::kernel_plugin_abi_v1, "partial-window", ids.data(), 1,
      validate_fixture, create_routed_fixture, destroy_routed_fixture,
      validate_window_node, launch_routed_fixture};
  plugin.resident.create = create_fixture_window;
  mirage::KernelRegistry kernels;
  try { kernels.register_routed_expert_plugin(plugin); }
  catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("partial resident extension accepted");
}

void test_registry_owns_registered_descriptor_and_ids() {
  mirage::KernelRegistry kernels;
  const mirage::KernelPluginV1* borrowed = nullptr;
  {
    std::string plugin_id = "scoped-plugin";
    std::string expert_id = "scoped-expert-kernel";
    const mirage::KernelPluginV1 scoped_plugin{
        mirage::kernel_plugin_abi_v1,
        plugin_id.c_str(),
        expert_id.c_str(),
        nullptr,
        validate_fixture,
        nullptr,
        launch_fixture,
        nullptr,
    };
    borrowed = &scoped_plugin;
    kernels.register_plugin(scoped_plugin);
  }
  const auto* registered = kernels.find_expert("scoped-expert-kernel");
  require(registered != nullptr && registered != borrowed,
          "Kernel Registry retained a borrowed descriptor");
  require(std::string_view(registered->plugin_id) == "scoped-plugin" &&
              std::string_view(registered->expert_kernel_id) ==
                  "scoped-expert-kernel",
          "Kernel Registry retained borrowed ID storage");
}

void require_activation_error(const std::filesystem::path& manifest,
                              mirage::KernelRegistry& kernels,
                              const mirage::RuntimeErrorCode expected) {
  try {
    static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
    throw std::runtime_error("invalid Runtime Activation was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == expected, "Runtime Activation error code differs");
  }
}

void test_operand_address_span_is_checked_before_plugin_admission() {
  static bool plugin_reached = false;
  auto plugin = fixture_plugin;
  plugin.plugin_id = "fixture-physical-span-admission";
  plugin.validate_expert = [](const mirage::PackageKernelDescriptor*, const char** reason) {
    plugin_reached = true;
    if (reason != nullptr) *reason = "fixture stops before CUDA activation";
    return false;
  };
  struct Case {
    const char* name;
    const char* dtype;
    Json shape;
    Json strides;
    bool valid;
  };
  const auto large = std::numeric_limits<std::int64_t>::max();
  const Case cases[]{
      {"exact-byte", "U8", {slot_bytes}, {1}, true},
      {"padded-bf16", "BF16", {2, 3}, {4, 1}, true},
      {"odd-packed-last-byte", "I4_PACKED", {2 * slot_bytes - 1}, {1}, true},
      {"shape-overrun", "U8", {slot_bytes + 1}, {1}, false},
      {"stride-overrun", "U8", {2}, {slot_bytes}, false},
      {"odd-packed-overrun", "NVFP4_PACKED", {2 * slot_bytes + 1}, {1}, false},
      {"multiply-overflow", "I64", {large}, {large}, false},
      {"sum-overflow", "U8", {large, large, large}, {1, 1, 1}, false},
  };
  for (const auto& item : cases) {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "span", "owner", 17);
    mutate_index(package, [&](Json& index) {
      auto& view = index["blocks"][0]["tensors"][0];
      view["dtype"] = item.dtype;
      view["shape"] = item.shape;
      view["element_strides"] = item.strides;
    });
    const auto manifest = make_manifest(temporary.path, {package});
    mirage::KernelRegistry kernels;
    kernels.register_plugin(plugin);
    plugin_reached = false;
    try {
      static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
      throw std::runtime_error("physical span fixture activated CUDA");
    } catch (const mirage::RuntimeError& error) {
      const auto expected = item.valid ? mirage::RuntimeErrorCode::unsupported_kernel
                                       : mirage::RuntimeErrorCode::invalid_package;
      if (error.code() != expected) {
        throw std::runtime_error(std::string(item.name) +
                                 " physical span was not checked at admission: " + error.what());
      }
    }
    require(plugin_reached == item.valid,
            "physical span validation did not precede Kernel Plugin admission");
  }
}

void test_integer_operand_dtypes_reach_kernel_admission() {
  static mirage::ScalarType observed_dtype = mirage::ScalarType::unknown;
  auto plugin = fixture_plugin;
  plugin.plugin_id = "fixture-dtype-admission";
  plugin.validate_expert = [](const mirage::PackageKernelDescriptor* descriptor,
                              const char** reason) {
    if (descriptor != nullptr && descriptor->view_count == 1 &&
        descriptor->views != nullptr) {
      observed_dtype = descriptor->views[0].dtype;
    }
    if (reason != nullptr) *reason = "fixture stops before CUDA activation";
    return false;
  };
  struct DtypeCase {
    const char* encoded;
    mirage::ScalarType expected;
    std::size_t element_bytes;
    mirage::RuntimeErrorCode rejection;
  };
  const DtypeCase cases[]{
      {"UNKNOWN_FIXTURE_DTYPE", mirage::ScalarType::unknown, 1,
       mirage::RuntimeErrorCode::invalid_package},
      {"I32", mirage::ScalarType::int32, 4,
       mirage::RuntimeErrorCode::unsupported_kernel},
      {"I64", mirage::ScalarType::int64, 8,
       mirage::RuntimeErrorCode::unsupported_kernel},
  };
  for (const auto& dtype : cases) {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "integer", "owner", 17);
    mutate_index(package, [&](Json& index) {
      auto& operand = index["blocks"][0]["tensors"][0];
      operand["dtype"] = dtype.encoded;
      operand["shape"] = Json::array({slot_bytes / dtype.element_bytes});
    });
    const auto manifest = make_manifest(temporary.path, {package});
    mirage::KernelRegistry kernels;
    kernels.register_plugin(plugin);
    observed_dtype = mirage::ScalarType::unknown;
    try {
      static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
      throw std::runtime_error("dtype admission fixture activated CUDA");
    } catch (const mirage::RuntimeError& error) {
      if (error.code() != dtype.rejection) {
        throw std::runtime_error(std::string(dtype.encoded) +
                                 " failed before Kernel admission: " + error.what());
      }
    }
    require(observed_dtype == dtype.expected,
            "Package operand dtype reached Kernel Plugin with the wrong ScalarType");
  }
}

void test_activates_two_package_catalog() {
  TemporaryDirectory temporary;
  const auto west = make_package(temporary.path, "west", "owner-west", 41);
  auto east = make_package(temporary.path, "east", "owner-east", 3);
  mutate_index(east,
               [](Json& index) { index["scope"] = "fixture-owner-east"; });
  const auto manifest = make_manifest(temporary.path, {west, east});
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  const auto snapshot = runtime->snapshot();
  require(snapshot.packages == 2, "package count differs");
  require(snapshot.expert_pages == 2, "Expert page count differs");
  require(snapshot.open_files == 2, "retained file count differs");
  require(snapshot.arena_slots == 2, "Arena slot count differs");
  require(snapshot.arena_slot_bytes == slot_bytes, "Arena slot bytes differ");
  require(snapshot.demand_slots == 2, "Demand slot count differs");
}

void test_runtime_retains_validated_launch_entry_point() {
  TemporaryDirectory temporary;
  const auto package =
      make_package(temporary.path, "ephemeral-plugin", "owner", 19);
  const auto manifest = make_manifest(temporary.path, {package});
  std::unique_ptr<mirage::PackageRuntime> runtime;
  {
    const mirage::KernelPluginV1 ephemeral_plugin{
        mirage::kernel_plugin_abi_v1,
        "ephemeral-plugin",
        kernel_id.data(),
        nullptr,
        validate_fixture,
        nullptr,
        launch_fixture,
        nullptr,
    };
    mirage::KernelRegistry kernels;
    kernels.register_plugin(ephemeral_plugin);
    runtime = mirage::PackageRuntime::activate(manifest, kernels);
  }
  const std::array demand{mirage::ExpertKey{7, 19}};
  auto lease = runtime->acquire_set(demand);
  int input = 1;
  int output = 0;
  const auto launches_before =
      fixture_launches.load(std::memory_order_relaxed);
  lease.launch(0, &input, &output, 1, nullptr);
  require(fixture_launches.load(std::memory_order_relaxed) ==
              launches_before + 1,
          "Runtime retained a borrowed Kernel Plugin object");
}

void test_routed_activation_direct_bindings_and_repeated_routes() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "routed-a", "alpha", 1);
  auto first_mutable = first;
  mutate_index(first_mutable,
               [](Json& index) { index["workspace"]["max_tokens"] = 2; });
  auto second = make_package(temporary.path, "routed-b", "beta", 2);
  mutate_index(second,
               [](Json& index) { index["workspace"]["max_tokens"] = 2; });
  const auto manifest =
      make_manifest(temporary.path, {first_mutable, second});
  const auto creates_before = routed_creates.load(std::memory_order_relaxed);
  const auto destroys_before = routed_destroys.load(std::memory_order_relaxed);
  {
    auto kernels = routed_registry();
    auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
    const auto contract = runtime->contract();
    require(contract.kernel_id == kernel_id &&
                contract.target_sm == "sm_fixture" &&
                contract.quantization_id == quantization_id &&
                contract.block_alignment == slot_bytes &&
                contract.block_bytes == slot_bytes &&
                contract.workspace_bytes_per_token == 256 &&
                contract.workspace_max_tokens == 2 &&
                contract.supports_routed_launch,
            "PackageRuntime routed contract differs");

    const mirage::RuntimeTensorDescriptorV1 node_input{
        "fixture.hidden", 8, mirage::ScalarType::uint8, 1, {8, 0, 0, 0},
        {1, 0, 0, 0}};
    const mirage::ResidentNodeDescriptorV1 node{
        "fixture.routed", kernel_id.data(), "sm_fixture", 256, 256,
        &node_input, 1, nullptr, 0, nullptr, 0, nullptr, 0};
    const mirage::RoutedDomainDescriptorV1 domain{7, 0, 256, 2};
    const auto validations_before =
        routed_validations.load(std::memory_order_relaxed);
    runtime->validate_routed_node(node, domain);
    require(routed_validations.load(std::memory_order_relaxed) ==
                validations_before + 1,
            "activation did not validate routed node exactly once");
    runtime->validate_routed_node(node, domain);
    require(routed_validations.load(std::memory_order_relaxed) ==
                validations_before + 1,
            "identical activation validation was not deduplicated");

    const std::array demand{mirage::ExpertKey{7, 1},
                            mirage::ExpertKey{7, 2}};
    auto lease = runtime->acquire_set(demand);
    const auto experts = lease.experts();
    require(experts.size() == 2 && experts[0].device_block != nullptr &&
                experts[1].device_block != nullptr &&
                experts[0].device_block != experts[1].device_block &&
                experts[0].block_bytes == slot_bytes &&
                experts[1].block_bytes == slot_bytes,
            "acquire did not expose direct generation-safe Blocks");
    const std::array routes{
        mirage::RoutedExpertBindingV1{
            experts[0].key.layer_id, experts[0].key.expert_id,
            experts[0].page_index, experts[0].generation,
            experts[0].device_block, experts[0].block_bytes},
        mirage::RoutedExpertBindingV1{
            experts[1].key.layer_id, experts[1].key.expert_id,
            experts[1].page_index, experts[1].generation,
            experts[1].device_block, experts[1].block_bytes},
        mirage::RoutedExpertBindingV1{
            experts[0].key.layer_id, experts[0].key.expert_id,
            experts[0].page_index, experts[0].generation,
            experts[0].device_block, experts[0].block_bytes},
        mirage::RoutedExpertBindingV1{
            experts[1].key.layer_id, experts[1].key.expert_id,
            experts[1].page_index, experts[1].generation,
            experts[1].device_block, experts[1].block_bytes},
    };
    alignas(256) std::array<std::byte, 256> workspace{};
    const std::array<std::byte, 8> node_input_storage{};
    const std::array<const void*, 1> node_inputs{node_input_storage.data()};
    const mirage::RoutedExpertLaunchV1 launch{
        &node, &domain, routes.data(), routes.size(), node_inputs.data(), nullptr,
        nullptr, nullptr, workspace.data(), workspace.size(), 2, 17, 23,
        nullptr};
    const auto launches_before = routed_launches.load(std::memory_order_relaxed);
    {
      AllocationBan allocation_ban;
      lease.launch_routed(launch);
    }
    require(routed_validations.load(std::memory_order_relaxed) ==
                validations_before + 1,
            "online routed launch repeated Plugin validation");
    require(routed_launches.load(std::memory_order_relaxed) ==
                launches_before + 1,
            "route-order batch launch did not reach Plugin");

    auto mutated_input = node_input;
    mutated_input.shape[0] = 4;
    auto unvalidated_node = node;
    unvalidated_node.inputs = &mutated_input;
    auto unvalidated_launch = launch;
    unvalidated_launch.descriptor = &unvalidated_node;
    try {
      lease.launch_routed(unvalidated_launch);
      throw std::runtime_error("unvalidated routed descriptor was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::unsupported_kernel,
              "unvalidated routed descriptor error code differs");
    }
    require(routed_validations.load(std::memory_order_relaxed) ==
                validations_before + 1,
            "unvalidated online descriptor reached Plugin validator");
    runtime->validate_routed_node(node, domain);
    require(routed_validations.load(std::memory_order_relaxed) ==
                validations_before + 1,
            "sealed validation did not reuse an identical receipt");
    try {
      runtime->validate_routed_node(unvalidated_node, domain);
      throw std::runtime_error("online routed validation was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::unsupported_kernel,
              "sealed routed validation error code differs");
    }
    require(routed_validations.load(std::memory_order_relaxed) ==
                validations_before + 1,
            "sealed routed validation reached Plugin validator");

    auto duplicate_routes = routes;
    duplicate_routes[1] = duplicate_routes[0];
    auto duplicate_launch = launch;
    duplicate_launch.routes = duplicate_routes.data();
    try {
      lease.launch_routed(duplicate_launch);
      throw std::runtime_error("same-token duplicate route was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::unavailable_expert,
              "same-token duplicate route error code differs");
    }
    require(routed_launches.load(std::memory_order_relaxed) ==
                launches_before + 1,
            "same-token duplicate route reached Plugin");

    routed_result.store(
        static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure),
        std::memory_order_relaxed);
    try {
      lease.launch_routed(launch);
      throw std::runtime_error("routed CUDA launch failure was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::kernel_launch_failure,
              "routed CUDA launch failure error code differs");
    }
    routed_result.store(
        static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch),
        std::memory_order_relaxed);
    try {
      lease.launch_routed(launch);
      throw std::runtime_error("routed invalid launch was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::unsupported_kernel,
              "routed invalid-launch error code differs");
    }
    routed_result.store(919, std::memory_order_relaxed);
    try {
      lease.launch_routed(launch);
      throw std::runtime_error("unknown routed status was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::unsupported_kernel,
              "unknown routed status error code differs");
    }
    routed_result.store(
        static_cast<std::int32_t>(mirage::KernelStatusV1::success),
        std::memory_order_relaxed);

    auto stale_routes = routes;
    ++stale_routes[2].expected_generation;
    auto stale_launch = launch;
    stale_launch.routes = stale_routes.data();
    try {
      lease.launch_routed(stale_launch);
      throw std::runtime_error("stale routed generation was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::stale_completion,
              "stale routed generation error code differs");
    }
  }
  require(routed_creates.load(std::memory_order_relaxed) == creates_before + 1 &&
              routed_destroys.load(std::memory_order_relaxed) ==
                  destroys_before + 1,
          "activation-scoped routed context lifetime differs");
}

void test_demand_entries_have_non_aliasing_workspaces() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "workspace-a", "alpha", 1);
  const auto second = make_package(temporary.path, "workspace-b", "omega", 2);
  const auto manifest = make_manifest(temporary.path, {first, second});
  const mirage::KernelPluginV1 workspace_plugin{
      mirage::kernel_plugin_abi_v1,
      "workspace-plugin",
      kernel_id.data(),
      nullptr,
      validate_fixture,
      nullptr,
      capture_workspace,
      nullptr,
  };
  mirage::KernelRegistry kernels;
  kernels.register_plugin(workspace_plugin);
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  const std::array demand{mirage::ExpertKey{7, 1},
                          mirage::ExpertKey{7, 2}};
  auto lease = runtime->acquire_set(demand);
  workspace_launches.store(0, std::memory_order_relaxed);
  for (auto& workspace : observed_workspaces) {
    workspace.store(0, std::memory_order_relaxed);
  }
  int input = 1;
  int output = 0;
  lease.launch(0, &input, &output, 1, nullptr);
  lease.launch(1, &input, &output, 1, nullptr);
  require(workspace_launches.load(std::memory_order_relaxed) == 2 &&
              observed_workspaces[0].load(std::memory_order_relaxed) != 0 &&
              observed_workspaces[1].load(std::memory_order_relaxed) != 0 &&
              observed_workspaces[0].load(std::memory_order_relaxed) !=
                  observed_workspaces[1].load(std::memory_order_relaxed),
          "Demand entries alias one Kernel workspace");
}

void test_zero_workspace_kernel_contract() {
  TemporaryDirectory temporary;
  auto package = make_package(
      temporary.path, "zero-workspace", "opaque-owner", 77,
      std::string(alternate_kernel_id), 8192,
      std::string(alternate_quantization_id), "alternate_operand", 4096);
  mutate_index(package, [](Json& index) {
    index["workspace"]["bytes_per_token"] = 0;
  });
  const auto manifest = make_manifest(temporary.path, {package},
                                      "direct-pread", 1);
  mirage::KernelRegistry kernels;
  kernels.register_plugin(alternate_plugin);
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  const std::array demand{mirage::ExpertKey{7, 77}};
  auto lease = runtime->acquire_set(demand);
  int input = 1;
  int output = 0;
  const auto launches_before =
      fixture_launches.load(std::memory_order_relaxed);
  lease.launch(0, &input, &output, 1, nullptr);
  require(fixture_launches.load(std::memory_order_relaxed) ==
              launches_before + 1,
          "zero-workspace Kernel could not launch");
}

void test_large_expert_index_and_catalog_capacity_bound() {
  TemporaryDirectory temporary;
  auto package = make_package(temporary.path, "large-index", "owner", 9);
  const auto path = package.directory / "index.json";
  auto payload = read_text(path);
  payload.resize(112U * 1024U * 1024U, ' ');
  {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    require(static_cast<bool>(stream), "large fixture index write failed");
  }
  package.package_identity = mirage::detail::sha256_hex(payload);
  payload.clear();
  payload.shrink_to_fit();
  auto binding = Json::parse(read_text(package.binding));
  binding["index_sha256"] = package.package_identity;
  write_json(package.binding, binding);
  const auto manifest = make_manifest(temporary.path, {package});
  auto kernels = registry();
  {
    const auto catalog = mirage::detail::load_package_catalog(manifest, kernels);
    require(catalog.packages.size() == 1 && catalog.experts.size() == 1 &&
                catalog.experts[0].key == mirage::ExpertKey{7, 9},
            "large standalone index did not reach retained Catalog admission");
  }

  // A sparse oversized file must be rejected by its actual size, before read
  // or JSON parsing. Neither the 512 MiB cap nor the retained-input cap is removed.
  constexpr std::size_t oversized = 512U * 1024U * 1024U + 1U;
  std::filesystem::resize_file(path, oversized);
  try {
    static_cast<void>(mirage::detail::load_package_catalog(manifest, kernels));
    throw std::runtime_error("oversized standalone index was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::invalid_package &&
                std::string_view(error.what()) == "Execution Package index size is out of range",
            "standalone index did not fail at its size bound");
  }
  std::vector<mirage::detail::RetainedPackageInput> inputs;
  inputs.push_back({std::string(oversized, ' '),
                    {"owner", package.package_identity, std::string(64, 'a'),
                     package.directory / "experts.pack", slot_bytes, {}}});
  try {
    static_cast<void>(mirage::detail::admit_package_catalog(
        {std::string(model_id), std::string(revision), layout_digest, "sm_fixture"},
        {1, 1, 1, 0, mirage::detail::IoMode::direct_pread, false,
         mirage::detail::BufferRegistration::disabled, mirage::detail::FaultIntegrity::retained_fd},
        std::move(inputs), kernels));
    throw std::runtime_error("oversized retained index was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::invalid_package &&
                std::string_view(error.what()) == "retained Package index size is out of range",
            "retained index did not fail at its size bound");
  }
}

void test_rejects_duplicate_expert_key() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 9);
  const auto second = make_package(temporary.path, "second", "omega", 9);
  const auto manifest = make_manifest(temporary.path, {first, second});
  auto kernels = registry();
  try {
    static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
    throw std::runtime_error("duplicate Expert Key was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::invalid_package,
            "duplicate Expert error code differs");
  }
}

void test_metadata_files_reject_nonregular_and_duplicate_json() {
  // All three legacy metadata entrances share the actual-FD reader/parser.
  for (int entrance = 0; entrance != 3; ++entrance) {
    for (int mutation = 0; mutation != 3; ++mutation) {
      TemporaryDirectory temporary;
      auto package = make_package(temporary.path, "only", "owner", 1);
      auto manifest = make_manifest(temporary.path, {package});
      const auto path = entrance == 0 ? manifest :
                        entrance == 1 ? package.directory / "index.json" : package.binding;
      const auto before = read_text(path);
      if (mutation == 0) {
        std::filesystem::remove(path);
        require(::mkfifo(path.c_str(), 0600) == 0, "fixture FIFO creation failed");
      } else if (mutation == 1) {
        std::filesystem::remove(path);
        std::filesystem::create_directory(path);
      } else {
        const auto duplicate = std::string("{\"schema_version\":1,") + before.substr(1);
        { std::ofstream stream(path); stream << duplicate; }
        if (entrance == 1) {
          package.package_identity = mirage::detail::sha256_hex(duplicate);
          manifest = make_manifest(temporary.path, {package});
        }
      }
      auto kernels = registry();
      const auto expected = entrance == 0 ? mirage::RuntimeErrorCode::invalid_manifest :
                            entrance == 1 ? mirage::RuntimeErrorCode::invalid_package :
                                            mirage::RuntimeErrorCode::stale_binding;
      const auto fds = open_descriptor_count();
      require_activation_error(manifest, kernels, expected);
      require(open_descriptor_count() == fds, "failed metadata admission leaked an FD");
    }
  }
}

void test_rejects_replaced_bound_file() {
  TemporaryDirectory temporary;
  const auto package = make_package(temporary.path, "only", "owner", 1);
  const auto manifest = make_manifest(temporary.path, {package});
  std::vector<std::byte> replacement(slot_bytes, std::byte{0x7f});
  const auto replacement_path = temporary.path / "replacement.pack";
  write_bytes(replacement_path, replacement);
  std::filesystem::rename(replacement_path,
                          package.directory / "experts.pack");
  auto kernels = registry();
  try {
    static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
    throw std::runtime_error("replaced Local Binding was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::stale_binding,
            "stale Binding error code differs");
  }
}

void test_rejects_unregistered_kernel() {
  TemporaryDirectory temporary;
  const auto package = make_package(temporary.path, "only", "owner", 1);
  const auto manifest = make_manifest(temporary.path, {package});
  mirage::KernelRegistry kernels;
  try {
    static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
    throw std::runtime_error("unregistered Kernel was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::unsupported_kernel,
            "unsupported Kernel error code differs");
  }
}

void test_rejects_block_owner_and_overlapping_ranges() {
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "owner", "alpha", 1);
    mutate_index(package, [](Json& index) {
      index["blocks"][0]["owner"] = "another-owner";
    });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::invalid_package);
  }
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "overlap", "alpha", 1);
    mutate_index(package, [](Json& index) {
      auto duplicate = index["blocks"][0];
      duplicate["expert_id"] = 2;
      index["blocks"].push_back(std::move(duplicate));
    });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::invalid_package);
  }
}

void test_rejects_path_escape_and_oversized_integer() {
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "escape", "owner", 1);
    mutate_binding(package, [](Json& binding) {
      binding["pack_relative_path"] = "../experts.pack";
    });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::stale_binding);
  }
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "integer", "owner", 1);
    mutate_index(package, [](Json& index) {
      index["arena_slot_bytes"] =
          std::numeric_limits<std::uint64_t>::max();
    });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::invalid_package);
  }
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "alignment", "owner", 1);
    mutate_index(package, [](Json& index) { index["alignment"] = 1; });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::invalid_package);
  }
}

void test_rejects_wrong_target_and_cross_package_contract() {
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "target", "owner", 1);
    mutate_index(package,
                 [](Json& index) { index["target_sm"] = "sm_wrong"; });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::incompatible_package);
  }
  {
    TemporaryDirectory temporary;
    const auto first = make_package(temporary.path, "first", "alpha", 1);
    auto second = make_package(temporary.path, "second", "omega", 2);
    mutate_index(second, [](Json& index) {
      index["quantization_id"] = "different-quantization";
    });
    const auto manifest = make_manifest(temporary.path, {first, second});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::incompatible_package);
  }
  {
    TemporaryDirectory temporary;
    const auto first = make_package(temporary.path, "first", "alpha", 1);
    const auto second = make_package(
        temporary.path, "second", "omega", 2, std::string(kernel_id), 8192);
    const auto manifest = make_manifest(temporary.path, {first, second});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::incompatible_package);
  }
  {
    TemporaryDirectory temporary;
    const auto first = make_package(temporary.path, "first", "alpha", 1);
    auto second = make_package(temporary.path, "second", "omega", 2);
    mutate_index(second, [](Json& index) {
      index["config_sha256"] = std::string(64, 'd');
    });
    const auto manifest = make_manifest(temporary.path, {first, second});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::incompatible_package);
  }
}

void test_rejects_unknown_manifest_field() {
  TemporaryDirectory temporary;
  const auto package = make_package(temporary.path, "only", "owner", 1);
  const auto manifest = make_manifest(temporary.path, {package});
  auto value = Json::parse(read_text(manifest));
  value["surprise"] = true;
  write_json(manifest, value);
  auto kernels = registry();
  require_activation_error(manifest, kernels,
                           mirage::RuntimeErrorCode::invalid_manifest);
}

void test_rejects_unknown_or_inconsistent_package_contract() {
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "unknown-index", "owner", 1);
    mutate_index(package,
                 [](Json& index) { index["unreleased_extension"] = true; });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::invalid_package);
  }
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "unknown-binding", "owner", 1);
    mutate_binding(package,
                   [](Json& binding) { binding["unreleased_extension"] = true; });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::stale_binding);
  }
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "byte-accounting", "owner", 1);
    mutate_index(package, [](Json& index) {
      index["data_bytes"] = index["data_bytes"].get<std::uint64_t>() + 1;
    });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::invalid_package);
  }
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "missing-source", "owner", 1);
    mutate_index(package, [](Json& index) {
      index["blocks"][0]["tensors"][0]["sources"] = Json::array();
    });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::invalid_package);
  }
}

void test_rejects_pack_range_past_eof_and_wrong_manifest_owner() {
  {
    TemporaryDirectory temporary;
    auto package = make_package(temporary.path, "past-eof", "owner", 1);
    mutate_index(package, [](Json& index) {
      index["arena_slot_bytes"] = slot_bytes * 2;
      index["blocks"][0]["stored_bytes"] = slot_bytes * 2;
      index["blocks"][0]["padding_bytes"] = slot_bytes;
    });
    const auto manifest = make_manifest(temporary.path, {package});
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::invalid_package);
  }
  {
    TemporaryDirectory temporary;
    const auto package = make_package(temporary.path, "owner", "expected", 1);
    const auto manifest = make_manifest(temporary.path, {package});
    auto value = Json::parse(read_text(manifest));
    value["packages"][0]["owner"] = "wrong";
    write_json(manifest, value);
    auto kernels = registry();
    require_activation_error(manifest, kernels,
                             mirage::RuntimeErrorCode::invalid_package);
  }
}

void test_rejects_truncated_activation_json() {
  TemporaryDirectory temporary;
  const auto manifest = temporary.path / "activation.json";
  std::ofstream stream(manifest, std::ios::binary);
  stream << "{\"schema_version\":1";
  stream.close();
  auto kernels = registry();
  require_activation_error(manifest, kernels,
                           mirage::RuntimeErrorCode::invalid_manifest);
}

void test_partial_activation_closes_already_opened_packages() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  auto second = make_package(temporary.path, "second", "omega", 2);
  mutate_index(second, [](Json& index) {
    index["blocks"][0]["owner"] = "wrong";
  });
  const auto manifest = make_manifest(temporary.path, {first, second});
  auto kernels = registry();
  const auto before = open_descriptor_count();
  require_activation_error(manifest, kernels,
                           mirage::RuntimeErrorCode::invalid_package);
  const auto after = open_descriptor_count();
  require(after == before, "failed activation leaked a package descriptor");
}

void test_acquire_fault_warm_duplicate_and_rename() {
  TemporaryDirectory temporary;
  const auto west = make_package(temporary.path, "west", "owner-west", 41);
  const auto east = make_package(temporary.path, "east", "owner-east", 3);
  const auto manifest = make_manifest(temporary.path, {west, east});
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  std::filesystem::rename(west.directory / "experts.pack",
                          west.directory / "experts.moved");
  const std::array demand{mirage::ExpertKey{7, 41},
                          mirage::ExpertKey{7, 3}};
  {
    auto lease = runtime->acquire_set(demand);
    const auto entries = lease.experts();
    require(entries.size() == 2, "cold Lease Set size differs");
    require(entries[0].key == demand[0] && entries[1].key == demand[1],
            "Lease Set did not preserve caller order");
    const auto* pages = static_cast<const mirage::DevicePageEntry*>(
        lease.device_page_table());
    require(pages[entries[0].page_index].ready == 1 &&
                pages[entries[1].page_index].ready == 1,
            "device Page Table did not publish demanded Experts");
    const auto snapshot = runtime->snapshot();
    require(snapshot.filesystem_reads == 2, "cold Fault read count differs");
    require(snapshot.pinned_pages == 2, "cold Lease pins differ");
    int input = 1;
    int output = 0;
    const auto launches_before =
        fixture_launches.load(std::memory_order_relaxed);
    {
      AllocationBan allocation_ban;
      lease.launch(0, &input, &output, 1, nullptr);
    }
    require(fixture_launches.load(std::memory_order_relaxed) ==
                launches_before + 1,
            "Expert Lease did not dispatch its Kernel Plugin");
    try {
      lease.launch(0, &input, &output, 2, nullptr);
      throw std::runtime_error("oversized Kernel launch was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::unsupported_kernel,
              "oversized Kernel launch error code differs");
    }
  }
  require(runtime->snapshot().pinned_pages == 0,
          "Lease destruction leaked pins");

  const std::array duplicate{demand[0], demand[0]};
  mirage::ExpertLeaseSet warm;
  {
    AllocationBan allocation_ban;
    warm = runtime->acquire_set(duplicate);
  }
  require(warm.experts().size() == 2, "duplicate Demand result size differs");
  require(runtime->snapshot().filesystem_reads == 2,
          "warm duplicate Demand performed filesystem I/O");
  warm.release();
}

void test_io_uring_fixed_file_and_buffer_acquire() {
  TemporaryDirectory temporary;
  const auto package = make_package(temporary.path, "only", "owner", 5);
  const auto manifest = make_manifest(
      temporary.path, {package}, "io-uring-direct", 1, "sha256");
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  const auto activated = runtime->snapshot();
  require(activated.fixed_files, "io_uring did not register fixed files");
  require(activated.fixed_buffers,
          "io_uring did not register fixed Arena buffer");
  const std::array demand{mirage::ExpertKey{7, 5}};
  mirage::ExpertLeaseSet lease;
  {
    AllocationBan allocation_ban;
    lease = runtime->acquire_set(demand);
  }
  require(lease.experts().size() == 1, "io_uring Lease Set size differs");
  const auto faulted = runtime->snapshot();
  require(faulted.filesystem_reads == 1 &&
              faulted.filesystem_bytes == slot_bytes,
          "io_uring Fault accounting differs");
}

// An io-uring sibling of a 4096-slot Model Activation that kept the slots but
// set queue_depth=64 failed retained-Catalog admission with "retained Catalog
// activation settings are invalid". Both entrances require queue_depth >=
// min(Arena slots, 65536) in every I/O mode; io-uring-direct also requires
// registered files. A full-Arena queue admits the same packages. Catalog
// admission only: no CUDA context and no ring are created here.
void test_queue_depth_must_cover_one_arena_demand_wave() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto second = make_package(temporary.path, "second", "beta", 2);
  auto kernels = registry();
  const auto manifest = make_manifest(temporary.path, {first, second},
                                      "io-uring-direct", 2);
  auto value = Json::parse(read_text(manifest));
  value["io"]["queue_depth"] = 1;
  write_json(manifest, value);
  try {
    static_cast<void>(mirage::detail::load_package_catalog(manifest, kernels));
    throw std::runtime_error("manifest entrance admitted a short I/O queue");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::invalid_manifest &&
                std::string_view(error.what()) ==
                    "I/O queue depth cannot cover one Arena demand wave",
            "manifest entrance did not reject the short I/O queue");
  }

  using mirage::detail::IoMode;
  const auto retained = [&] {
    std::vector<mirage::detail::RetainedPackageInput> inputs;
    for (const auto* package : {&first, &second}) {
      auto payload = read_text(package->directory / "index.json");
      const auto index = Json::parse(payload);
      const auto pack = package->directory / "experts.pack";
      // The flags every retained Expert FD must carry (as the Loader opens it).
      const auto descriptor = ::open(
          pack.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
      require(descriptor >= 0, "fixture pack open failed");
      inputs.push_back({std::move(payload),
                        {package->owner, package->package_identity,
                         index.at("pack_sha256").get<std::string>(), pack,
                         index.at("pack_bytes").get<std::uint64_t>(),
                         mirage::detail::UniqueFd(descriptor)}});
    }
    return inputs;
  };
  const auto admit = [&](const std::size_t queue_depth, const IoMode mode,
                         const bool register_files) {
    return mirage::detail::admit_package_catalog(
        {std::string(model_id), std::string(revision), layout_digest,
         "sm_fixture"},
        {2, 1, queue_depth, 0, mode, register_files,
         mirage::detail::BufferRegistration::disabled,
         mirage::detail::FaultIntegrity::retained_fd},
        retained(), kernels);
  };
  const auto rejected = [&](const std::size_t queue_depth, const IoMode mode,
                            const bool register_files, const char* label) {
    try {
      static_cast<void>(admit(queue_depth, mode, register_files));
      throw std::runtime_error(label);
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::invalid_manifest &&
                  std::string_view(error.what()) ==
                      "retained Catalog activation settings are invalid",
              label);
    }
  };
  rejected(1, IoMode::io_uring_direct, true,
           "retained io-uring Catalog admitted a queue shorter than its Arena");
  rejected(1, IoMode::direct_pread, false,
           "retained pread Catalog admitted a queue shorter than its Arena");
  rejected(2, IoMode::io_uring_direct, false,
           "retained io-uring Catalog admitted unregistered files");
  {
    // The streaming ring counts: 1 cache + 2 ring slots need queue depth 3.
    auto settings = mirage::detail::ActivationSettings{
        1, 1, 2, 0, IoMode::io_uring_direct, true,
        mirage::detail::BufferRegistration::disabled,
        mirage::detail::FaultIntegrity::retained_fd, 2};
    try {
      static_cast<void>(mirage::detail::admit_package_catalog(
          {std::string(model_id), std::string(revision), layout_digest, "sm_fixture"},
          settings, retained(), kernels));
      throw std::runtime_error("a queue shorter than cache + ring slots was admitted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::invalid_manifest,
              "short queue with a streaming ring error differs");
    }
    settings.queue_depth = 3;
    const auto ring = mirage::detail::admit_package_catalog(
        {std::string(model_id), std::string(revision), layout_digest, "sm_fixture"},
        settings, retained(), kernels);
    require(ring.settings.stream_slots == 2 && ring.experts.size() == 2,
            "streaming ring settings were not admitted");
  }
  const auto catalog = admit(2, IoMode::io_uring_direct, true);
  require(catalog.settings.queue_depth == 2 &&
              catalog.settings.io_mode == IoMode::io_uring_direct &&
              catalog.settings.register_files && catalog.experts.size() == 2,
          "retained io-uring Catalog with a full-Arena queue differs");
}

void test_io_uring_accepts_multiple_caller_threads() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto second = make_package(temporary.path, "second", "omega", 2);
  const auto manifest = make_manifest(temporary.path, {first, second},
                                      "io-uring-direct", 2);
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  std::exception_ptr thread_error;
  const auto invoke = [&](const mirage::ExpertKey key) {
    std::thread caller([&] {
      try {
        const std::array demand{key};
        auto lease = runtime->acquire_set(demand);
      } catch (...) {
        thread_error = std::current_exception();
      }
    });
    caller.join();
    if (thread_error != nullptr) std::rethrow_exception(thread_error);
  };
  invoke(mirage::ExpertKey{7, 1});
  invoke(mirage::ExpertKey{7, 2});
  const auto snapshot = runtime->snapshot();
  require(snapshot.acquisitions == 2 && snapshot.filesystem_reads == 2,
          "cross-thread io_uring acquisition accounting differs");
}

void test_activation_prewarm_is_explicit_and_demand_stays_warm() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto second = make_package(temporary.path, "second", "omega", 2);
  const auto manifest = make_manifest(temporary.path, {first, second},
                                      "io-uring-direct", 2,
                                      "retained-fd", 2);
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  const auto idle = runtime->snapshot();
  require(idle.activation_prewarm_reads == 0 && idle.ready_pages == 0 &&
              idle.filesystem_reads == 0 && !idle.prewarm_done && idle.prewarm_planned == 2,
          "prewarm ran before start_prewarm");
  // No streaming ring: it may take the verified device copy, so the Arena stays
  // cached memory registered for the device.
  require(!idle.arena_write_combined, "a pool without a ring got a write-combined Arena");
  runtime->start_prewarm();
  runtime->wait_prewarm();
  const auto activated = runtime->snapshot();
  require(activated.prewarm_done && activated.activation_prewarm_reads == 2 &&
              activated.activation_prewarm_ns > 0 &&
              activated.filesystem_reads == 2 && activated.ready_pages == 2,
          "Activation prewarm accounting differs");
  const std::array demand{mirage::ExpertKey{7, 1},
                          mirage::ExpertKey{7, 2}};
  auto lease = runtime->acquire_set(demand);
  require(lease.metrics().filesystem_reads == 0,
          "prewarmed Demand performed another filesystem read");
}

void test_device_arena_keeps_verified_bytes_and_lease_lifetime() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto second = make_package(temporary.path, "second", "omega", 2);
  const auto manifest = make_manifest(temporary.path, {first, second},
                                      "direct-pread", 2, "sha256", 2);
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  runtime->wait_prewarm();
  const auto copy = runtime->copy_resident_arena_to_device(1024 * 1024);
  require(copy.copied_bytes == 8192 && copy.byte_verified &&
              copy.allocation_bytes >= copy.copied_bytes &&
              copy.allocation_bytes <= 1024 * 1024,
          "device Arena receipt does not cover complete verified storage");
  const std::array demand{mirage::ExpertKey{7, 2}, mirage::ExpertKey{7, 1}};
  auto lease = runtime->acquire_set(demand);
  require(lease.metrics().filesystem_reads == 0 &&
              runtime->snapshot().filesystem_reads == 2,
          "device Arena introduced another Expert Fault");
  runtime.reset(); // Lease owns both Page Table and device Arena past shutdown.
  const auto* pages = static_cast<const mirage::DevicePageEntry*>(lease.device_page_table());
  std::array<std::byte, slot_bytes> bytes{};
  for (const auto& entry : lease.experts()) {
    cudaPointerAttributes attributes{};
    require(cudaPointerGetAttributes(&attributes, entry.device_block) == cudaSuccess &&
                attributes.type == cudaMemoryTypeDevice,
            "promoted Lease still resolves host/managed storage");
    require(reinterpret_cast<std::uintptr_t>(entry.device_block) % slot_bytes == 0 &&
                pages[entry.page_index].address == reinterpret_cast<std::uintptr_t>(entry.device_block) &&
                pages[entry.page_index].generation == entry.generation && pages[entry.page_index].ready == 1,
            "device Arena changed generation or Page Table/Lease binding");
    require(cudaMemcpy(bytes.data(), entry.device_block, bytes.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
            "device Arena outlived neither Runtime nor Lease");
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      require(bytes[i] == static_cast<std::byte>((entry.key.expert_id + i) % 251U),
              "device Arena Expert payload differs from original fixture");
    }
  }
  lease.release();
}

void test_device_arena_rejects_unsafe_state_and_rolls_back_copy_failures() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto second = make_package(temporary.path, "second", "omega", 2);
  auto kernels = registry();
  const auto reject = [](mirage::PackageRuntime& pool, std::size_t budget,
                          mirage::RuntimeErrorCode expected) {
    try {
      static_cast<void>(pool.copy_resident_arena_to_device(budget));
      throw std::runtime_error("unsafe device Arena placement was accepted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == expected, "device Arena rejection category differs");
    }
  };
  constexpr std::size_t budget = 1024 * 1024;
  {
    auto cold = mirage::PackageRuntime::activate(make_manifest(temporary.path,
        {first, second}, "direct-pread", 1, "sha256", 1), kernels);
    cold->wait_prewarm();
    reject(*cold, budget, mirage::RuntimeErrorCode::incompatible_package);
    require(cold->snapshot().ready_pages == 1, "partial-cache rejection changed residency");
  }
  auto pool = mirage::PackageRuntime::activate(make_manifest(temporary.path,
      {first, second}, "direct-pread", 2, "sha256", 2), kernels);
  pool->wait_prewarm();
  reject(*pool, 8192, mirage::RuntimeErrorCode::resource_exhausted);
#ifdef MIRAGE_TEST_CUDA_COPY_WRAPPER
  fail_device_upload = true;
  reject(*pool, budget, mirage::RuntimeErrorCode::resource_exhausted);
  require(!fail_device_upload, "upload failure injection was not reached");
  corrupt_device_readback = true;
  reject(*pool, budget, mirage::RuntimeErrorCode::io_failure);
  require(!corrupt_device_readback, "readback mismatch injection was not reached");
#endif
  const auto before = pool->snapshot();
  require(before.ready_pages == 2 && before.loading_pages == 0 &&
              before.pinned_pages == 0 && before.acquisitions == 0 && before.filesystem_reads == 2,
          "failed placement changed the admitted pool");
  require(pool->copy_resident_arena_to_device(budget).byte_verified,
          "failed placement prevented a clean retry");
  reject(*pool, budget, mirage::RuntimeErrorCode::incompatible_package);
  const std::array demand{mirage::ExpertKey{7, 1}};
  auto lease = pool->acquire_set(demand);
  std::byte first_byte{};
  require(cudaMemcpy(&first_byte, lease.experts()[0].device_block, 1, cudaMemcpyDeviceToHost) == cudaSuccess &&
              first_byte == std::byte{1}, "retry did not retain the real device payload");
  reject(*pool, budget, mirage::RuntimeErrorCode::incompatible_package);
  lease.release();
  pool->shutdown();
  reject(*pool, budget, mirage::RuntimeErrorCode::shutting_down);
  auto acquired = mirage::PackageRuntime::activate(make_manifest(temporary.path,
      {first, second}, "direct-pread", 2, "sha256", 2), kernels);
  acquired->wait_prewarm();
  { auto original = acquired->acquire_set(demand); }
  reject(*acquired, budget, mirage::RuntimeErrorCode::incompatible_package);
}

void test_short_read_aborts_fault_without_publication() {
  TemporaryDirectory temporary;
  const auto package = make_package(temporary.path, "only", "owner", 7);
  const auto manifest = make_manifest(temporary.path, {package});
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  require(::truncate((package.directory / "experts.pack").c_str(), 0) == 0,
          "fixture truncate failed");
  const std::array demand{mirage::ExpertKey{7, 7}};
  try {
    static_cast<void>(runtime->acquire_set(demand));
    throw std::runtime_error("short Expert read was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::io_failure,
            "short-read error code differs");
  }
  const auto snapshot = runtime->snapshot();
  require(snapshot.loading_pages == 0 && snapshot.ready_pages == 0 &&
              snapshot.pinned_pages == 0,
          "short read leaked or published Arena state");
}

void test_fault_sha_rejects_active_same_inode_mutation() {
  TemporaryDirectory temporary;
  const auto package = make_package(temporary.path, "only", "owner", 8);
  const auto manifest = make_manifest(
      temporary.path, {package}, "io-uring-direct", 1, "sha256");
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  {
    std::fstream stream(package.directory / "experts.pack",
                        std::ios::binary | std::ios::in | std::ios::out);
    const char replacement = '\x7f';
    stream.write(&replacement, 1);
    stream.flush();
    require(static_cast<bool>(stream), "fixture mutation failed");
  }
  const std::array demand{mirage::ExpertKey{7, 8}};
  try {
    static_cast<void>(runtime->acquire_set(demand));
    throw std::runtime_error("mutated Expert block was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::io_failure,
            "Fault digest error code differs");
  }
  const auto snapshot = runtime->snapshot();
  require(snapshot.loading_pages == 0 && snapshot.ready_pages == 0 &&
              snapshot.pinned_pages == 0,
          "digest failure leaked or published Arena state");
}

void test_pinned_demand_fails_then_release_allows_eviction() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto second = make_package(temporary.path, "second", "omega", 2);
  const auto manifest = make_manifest(temporary.path, {first, second},
                                      "direct-pread", 1);
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  const std::array first_demand{mirage::ExpertKey{7, 1}};
  const std::array second_demand{mirage::ExpertKey{7, 2}};
  auto first_lease = runtime->acquire_set(first_demand);
  const auto first_entry = first_lease.experts()[0];
  const auto* pages = static_cast<const mirage::DevicePageEntry*>(
      first_lease.device_page_table());
  try {
    static_cast<void>(runtime->acquire_set(second_demand));
    throw std::runtime_error("pinned Arena allowed another Demand");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::resource_exhausted,
            "pinned Arena error code differs");
  }
  require(runtime->snapshot().loading_pages == 0,
          "failed pinned Demand leaked loading state");
  first_lease.release();
  auto second_lease = runtime->acquire_set(second_demand);
  require(pages[first_entry.page_index].ready == 0,
          "eviction left a stale device Page Table entry");
  require(pages[second_lease.experts()[0].page_index].ready == 1,
          "replacement Expert was not published");
}

void test_mixed_hit_and_miss_reads_only_absent_expert() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto second = make_package(temporary.path, "second", "omega", 2);
  const auto manifest = make_manifest(temporary.path, {first, second});
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  const std::array first_demand{mirage::ExpertKey{7, 1}};
  {
    auto lease = runtime->acquire_set(first_demand);
  }
  const std::array mixed{mirage::ExpertKey{7, 1}, mirage::ExpertKey{7, 2}};
  auto lease = runtime->acquire_set(mixed);
  require(lease.metrics().filesystem_reads == 1,
          "mixed hit/miss Demand did not read exactly one block");
  require(runtime->snapshot().filesystem_reads == 2,
          "mixed hit/miss cumulative reads differ");
}

void test_demand_pins_all_hits_before_fault_eviction() {
  TemporaryDirectory temporary;
  const auto absent = make_package(temporary.path, "absent", "alpha", 1);
  const auto unrelated =
      make_package(temporary.path, "unrelated", "beta", 2);
  const auto demanded_hit =
      make_package(temporary.path, "demanded-hit", "gamma", 3);
  const auto manifest =
      make_manifest(temporary.path, {absent, unrelated, demanded_hit},
                    "direct-pread", 2);
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  {
    const std::array first{mirage::ExpertKey{7, 3}};
    auto lease = runtime->acquire_set(first);
  }
  {
    const std::array second{mirage::ExpertKey{7, 2}};
    auto lease = runtime->acquire_set(second);
  }
  const auto reads_before = runtime->snapshot().filesystem_reads;
  const std::array mixed{mirage::ExpertKey{7, 1},
                         mirage::ExpertKey{7, 3}};
  auto lease = runtime->acquire_set(mixed);
  require(lease.metrics().filesystem_reads == 1 &&
              runtime->snapshot().filesystem_reads == reads_before + 1,
          "miss evicted a later hit before the complete Demand was pinned");
  require(lease.experts()[0].key == mixed[0] &&
              lease.experts()[1].key == mixed[1],
          "two-phase Demand reservation changed caller order");
}

void test_restart_rebinds_relocated_package_without_rebuild() {
  TemporaryDirectory temporary;
  auto package = make_package(temporary.path, "original", "owner", 6);
  const auto first_manifest = make_manifest(temporary.path, {package});
  auto kernels = registry();
  {
    auto runtime = mirage::PackageRuntime::activate(first_manifest, kernels);
    const std::array demand{mirage::ExpertKey{7, 6}};
    auto lease = runtime->acquire_set(demand);
  }
  const auto relocated = temporary.path / "packages" / "relocated";
  std::filesystem::rename(package.directory, relocated);
  package.directory = relocated;
  const auto second_manifest = make_manifest(temporary.path, {package});
  auto rebound = mirage::PackageRuntime::activate(second_manifest, kernels);
  const std::array demand{mirage::ExpertKey{7, 6}};
  auto lease = rebound->acquire_set(demand);
  require(lease.metrics().filesystem_reads == 1,
          "relocated package did not rebind through retained identity");
}

void test_unavailable_expert_fails_without_io() {
  TemporaryDirectory temporary;
  const auto package = make_package(temporary.path, "only", "owner", 1);
  const auto manifest = make_manifest(temporary.path, {package});
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  const std::array demand{mirage::ExpertKey{99, 99}};
  try {
    static_cast<void>(runtime->acquire_set(demand));
    throw std::runtime_error("unavailable Expert was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::unavailable_expert,
            "unavailable Expert error code differs");
  }
  const auto snapshot = runtime->snapshot();
  require(snapshot.filesystem_reads == 0 && snapshot.loading_pages == 0,
          "unavailable Expert changed Runtime state");
}

enum class ProgressiveFailure { callback, short_read, sha };

void test_ten_thousand_runtime_fault_eviction_cycles_are_bounded() {
  TemporaryDirectory temporary;
  std::vector<PackageFixture> packages;
  packages.reserve(17);
  for (std::uint32_t expert = 0; expert < 17; ++expert) {
    packages.push_back(make_package(temporary.path,
                                    "package-" + std::to_string(expert),
                                    "owner-" + std::to_string(expert), expert));
  }
  const auto manifest =
      make_manifest(temporary.path, packages, "direct-pread", 3);
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  for (std::size_t iteration = 0; iteration < 100; ++iteration) {
    const std::array demand{
        mirage::ExpertKey{7, static_cast<std::uint32_t>(iteration % 17)}};
    auto lease = runtime->acquire_set(demand);
  }
  const auto rss_after_warmup = current_rss_pages();
  {
    AllocationBan allocation_ban;
    for (std::size_t iteration = 0; iteration < 10'000; ++iteration) {
      const std::array demand{
          mirage::ExpertKey{7, static_cast<std::uint32_t>(iteration % 17)}};
      auto lease = runtime->acquire_set(demand);
      lease.release();
    }
  }
  const auto rss_after_stress = current_rss_pages();
  const auto snapshot = runtime->snapshot();
  require(snapshot.loading_pages == 0 && snapshot.pinned_pages == 0 &&
              snapshot.ready_pages == 3,
          "stress loop violated Arena bounds");
  require(snapshot.faults > 10'000 && snapshot.filesystem_reads > 10'000,
          "stress loop did not exercise real Expert Faults");
  require_bounded_rss(rss_after_warmup, rss_after_stress,
                      "stress loop grew resident memory after warm-up");
  stress_evidence.synchronous_faults = snapshot.faults;
  stress_evidence.synchronous_reads = snapshot.filesystem_reads;
  stress_evidence.synchronous_rss_delta_pages =
      static_cast<std::int64_t>(rss_after_stress) -
      static_cast<std::int64_t>(rss_after_warmup);
}

void test_one_thousand_real_ring_batches_reuse_fixed_resources() {
  TemporaryDirectory temporary;
  std::vector<PackageFixture> packages;
  packages.reserve(17);
  for (std::uint32_t expert = 0; expert < 17; ++expert) {
    packages.push_back(make_package(temporary.path,
                                    "ring-package-" + std::to_string(expert),
                                    "ring-owner-" + std::to_string(expert),
                                    expert));
  }
  const auto manifest =
      make_manifest(temporary.path, packages, "io-uring-direct", 3);
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  for (std::uint32_t iteration = 0; iteration < 10; ++iteration) {
    const std::array demand{
        mirage::ExpertKey{7, (iteration * 3U) % 17U},
        mirage::ExpertKey{7, (iteration * 3U + 1U) % 17U},
        mirage::ExpertKey{7, (iteration * 3U + 2U) % 17U}};
    auto lease = runtime->acquire_set(demand);
  }
  const auto rss_before = current_rss_pages();
  {
    AllocationBan allocation_ban;
    for (std::uint32_t iteration = 0; iteration < 1'000; ++iteration) {
      const std::array demand{
          mirage::ExpertKey{7, (iteration * 3U) % 17U},
          mirage::ExpertKey{7, (iteration * 3U + 1U) % 17U},
          mirage::ExpertKey{7, (iteration * 3U + 2U) % 17U}};
      auto lease = runtime->acquire_set(demand);
      lease.release();
    }
  }
  const auto rss_after = current_rss_pages();
  const auto snapshot = runtime->snapshot();
  require(snapshot.fixed_files && snapshot.fixed_buffers,
          "ring stress did not retain fixed resources");
  require(snapshot.loading_pages == 0 && snapshot.pinned_pages == 0 &&
              snapshot.ready_pages == 3,
          "ring stress violated Arena bounds");
  require(snapshot.filesystem_reads == 3'030,
          "ring stress did not complete 3,030 fixed reads");
  require_bounded_rss(rss_before, rss_after,
                      "ring stress grew resident memory after activation");
  stress_evidence.ring_reads = snapshot.filesystem_reads;
  stress_evidence.ring_rss_delta_pages =
      static_cast<std::int64_t>(rss_after) -
      static_cast<std::int64_t>(rss_before);
}

// Owner filter (the Head's full pack view): only the pool's Expert IDs get a
// page; any other key fails with unavailable_expert before any read.
void test_owner_filter_admits_only_owned_ids_before_any_read() {
  TemporaryDirectory temporary;
  const auto owned_a = make_package(temporary.path, "a", "alpha", 1);
  const auto owned_b = make_package(temporary.path, "b", "beta", 2);
  const auto foreign = make_package(temporary.path, "c", "gamma", 200);
  const auto manifest = make_manifest(temporary.path, {owned_a, owned_b, foreign},
                                      "direct-pread", 2);
  auto value = Json::parse(read_text(manifest));
  value["arena"]["expert_id_range"] = Json::array({0, 192});
  write_json(manifest, value);
  auto kernels = registry();
  {
    auto empty = value;
    empty["arena"]["expert_id_range"] = Json::array({300, 400});
    write_json(manifest, empty);
    try {
      static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
      throw std::runtime_error("an owner filter without owned Experts was admitted");
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::invalid_manifest,
              "empty owner filter error differs");
    }
    write_json(manifest, value);
  }
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  require(runtime->snapshot().expert_pages == 2 && runtime->snapshot().packages == 3,
          "owner filter admitted a foreign Expert or dropped a package");
  const std::array foreign_key{mirage::ExpertKey{7, 200}};
  try {
    auto lease = runtime->acquire_set(foreign_key);
    throw std::runtime_error("a foreign Expert was acquired");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::unavailable_expert,
            "foreign Expert error code differs");
  }
  auto hint = runtime->prefetch(foreign_key, mirage::ExpertAdmission::cache);
  require(hint.status().rejected == 1 && hint.status().done, "foreign prefetch was not rejected");
  try {
    static_cast<void>(runtime->acquire_stream(foreign_key[0]));
    throw std::runtime_error("a foreign Expert was streamed");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::unavailable_expert,
            "foreign stream error code differs");
  }
  const auto rejected = runtime->snapshot();
  require(rejected.faults == 0 && rejected.filesystem_reads == 0,
          "a foreign key reached the I/O engine");
  const std::array owned{mirage::ExpertKey{7, 1}, mirage::ExpertKey{7, 2}};
  auto lease = runtime->acquire_set(owned);
  require(lease.metrics().filesystem_reads == 2, "owned Experts were not read");
}

// Streaming ring: stream_slots must hold one layer, streamed reads never evict
// the LRU, layer pins are released explicitly, and a decode hit on a ring
// block promotes it without I/O.
void test_streaming_ring_admission_and_layer_pins() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto second = make_package(temporary.path, "second", "beta", 2);
  const auto third = make_package(temporary.path, "third", "gamma", 3);
  const auto manifest = make_manifest(temporary.path, {first, second, third},
                                      "io-uring-direct", 1);
  auto value = Json::parse(read_text(manifest));
  value["io"]["register_buffers"] = "disabled";
  auto kernels = registry();
  const auto reject = [&](const Json& candidate, const char* label) {
    write_json(manifest, candidate);
    try {
      static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
      throw std::runtime_error(label);
    } catch (const mirage::RuntimeError& error) {
      require(error.code() == mirage::RuntimeErrorCode::invalid_manifest, label);
    }
  };
  auto small = value;
  small["arena"]["stream_slots"] = 2;
  small["io"]["queue_depth"] = 3;
  reject(small, "a ring smaller than one layer was admitted");
  auto short_queue = value;
  short_queue["arena"]["stream_slots"] = 3;
  short_queue["io"]["queue_depth"] = 3;
  reject(short_queue, "a queue shorter than cache + ring was admitted");
  value["arena"]["stream_slots"] = 3;
  value["io"]["queue_depth"] = 4;
  // SHA-256 faults hash every read on the CPU: the Arena stays cached memory.
  auto hashed = value;
  hashed["integrity"]["fault"] = "sha256";
  write_json(manifest, hashed);
  {
    auto cached = mirage::PackageRuntime::activate(manifest, kernels);
    require(!cached->snapshot().arena_write_combined, "a SHA-256 pool got a write-combined Arena");
    const std::array key{mirage::ExpertKey{7, 1}};
    auto lease = cached->acquire_set(key);
    require(lease.metrics().filesystem_reads == 1, "the cached Arena did not take a read");
  }
  write_json(manifest, value);
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  // Retained-fd faults in a streaming pool: the CPU never reads the Arena.
  require(runtime->snapshot().arena_write_combined, "a retained-fd streaming pool kept a cached Arena");
  const std::array decode{mirage::ExpertKey{7, 1}};
  { auto lease = runtime->acquire_set(decode); }
  const std::array layer{mirage::ExpertKey{7, 2}, mirage::ExpertKey{7, 3}};
  auto prefetch = runtime->prefetch(layer, mirage::ExpertAdmission::stream);
  const auto status = prefetch.wait();
  require(status.done && status.issued == 2 && status.completed == 2,
          "streamed prefetch did not complete");
  for (const auto key : layer) {
    const auto leased = runtime->acquire_stream(key);
    require(leased.key == key && leased.device_block != nullptr &&
                leased.block_bytes == slot_bytes,
            "streamed Lease differs");
  }
  auto streamed = runtime->snapshot();
  require(streamed.ring_hits == 2 && streamed.cache_evictions == 0 &&
              streamed.filesystem_reads == 3 && streamed.ready_pages == 3 &&
              streamed.pinned_pages == 2 && streamed.ring_slots == 3 && streamed.cache_slots == 1,
          "streamed blocks were not ring hits, or evicted the cache");
  runtime->release_stream_layer(7);
  require(runtime->snapshot().pinned_pages == 0, "release_stream_layer kept pins");
  // Decode finds (7,2) in the ring: promotion, no read; (7,1) leaves the LRU.
  auto lease = runtime->acquire_set(std::array{mirage::ExpertKey{7, 2}});
  const auto* pages = static_cast<const mirage::DevicePageEntry*>(lease.device_page_table());
  const auto promoted = runtime->snapshot();
  require(lease.metrics().filesystem_reads == 0 && promoted.promotions == 1 &&
              promoted.cache_evictions == 1 && promoted.filesystem_reads == 3,
          "decode ring hit did not promote without I/O");
  require(pages[lease.experts()[0].page_index].ready == 1 && pages[0].ready == 0,
          "promotion did not keep the Page Table exact");
}

// Prewarm follows the Activation's popularity profile, only after start.
void test_prewarm_follows_the_popularity_profile() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto second = make_package(temporary.path, "second", "beta", 2);
  const auto third = make_package(temporary.path, "third", "gamma", 3);
  const auto manifest = make_manifest(temporary.path, {first, second, third},
                                      "direct-pread", 2, "retained-fd", 2);
  const auto profile = temporary.path / "profile.json";
  const auto write_profile = [&](const std::string& model, const Json& order) {
    write_json(profile, Json{{"schema", "mirage-expert-profile-v1"},
                             {"model_id", model},
                             {"revision", revision},
                             {"source", {{"corpus", "fixture"}}},
                             {"owners", Json::array({{{"owner", 0},
                                                      {"expert_id_begin", 0},
                                                      {"expert_id_end", 192},
                                                      {"order", order},
                                                      {"weight", {0.5, 0.3, 0.2}}}})}});
  };
  auto value = Json::parse(read_text(manifest));
  value["arena"]["expert_id_range"] = Json::array({0, 192});
  value["io"]["prewarm_profile"] = "profile.json";
  write_json(manifest, value);
  auto kernels = registry();
  write_profile("another/model", Json::array({{7, 3}, {7, 1}, {7, 2}}));
  try {
    static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
    throw std::runtime_error("another model's profile was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::incompatible_package,
            "foreign profile error differs");
  }
  write_profile(std::string(model_id), Json::array({{7, 3}, {7, 3}}));
  try {
    static_cast<void>(mirage::PackageRuntime::activate(manifest, kernels));
    throw std::runtime_error("a duplicate profile key was accepted");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::invalid_manifest,
            "duplicate profile key error differs");
  }
  write_profile(std::string(model_id), Json::array({{7, 3}, {7, 1}, {7, 2}}));
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  require(runtime->snapshot().ready_pages == 0, "prewarm started before start_prewarm");
  runtime->start_prewarm();
  runtime->wait_prewarm();
  const auto warmed = runtime->snapshot();
  require(warmed.prewarm_done && warmed.activation_prewarm_reads == 2 &&
              warmed.ready_pages == 2 && warmed.cache_evictions == 0,
          "prewarm did not fill the cache from the profile");
  auto lease = runtime->acquire_set(std::array{mirage::ExpertKey{7, 3}, mirage::ExpertKey{7, 1}});
  require(lease.metrics().filesystem_reads == 0,
          "the two most popular profile keys were not prewarmed");
}

// A streaming ring is not part of a fully resident placement.
void test_device_arena_rejects_a_streaming_ring() {
  TemporaryDirectory temporary;
  const auto first = make_package(temporary.path, "first", "alpha", 1);
  const auto manifest = make_manifest(temporary.path, {first}, "direct-pread", 1,
                                      "retained-fd", 1);
  auto value = Json::parse(read_text(manifest));
  value["arena"]["stream_slots"] = 1;
  value["io"]["queue_depth"] = 2;
  write_json(manifest, value);
  auto kernels = registry();
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  runtime->wait_prewarm();
  try {
    static_cast<void>(runtime->copy_resident_arena_to_device(1024 * 1024));
    throw std::runtime_error("device placement accepted a streaming ring");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == mirage::RuntimeErrorCode::incompatible_package,
            "device placement with a ring error differs");
  }
}

void test_alternate_package_contract_needs_no_runtime_branch() {
  TemporaryDirectory temporary;
  const auto package = make_package(
      temporary.path, "alternate", "opaque-owner-name", 203,
      std::string(alternate_kernel_id), 8192,
      std::string(alternate_quantization_id), "alternate_operand", 4096);
  const auto manifest = make_manifest(temporary.path, {package},
                                      "io-uring-direct", 1, "sha256");
  mirage::KernelRegistry kernels;
  kernels.register_plugin(alternate_plugin);
  auto runtime = mirage::PackageRuntime::activate(manifest, kernels);
  const std::array demand{mirage::ExpertKey{7, 203}};
  auto lease = runtime->acquire_set(demand);
  const auto metrics = lease.metrics();
  const auto snapshot = runtime->snapshot();
  require(snapshot.arena_slot_bytes == 8192,
          "alternate slot bytes were not package-derived");
  require(metrics.filesystem_reads == 1 && metrics.useful_bytes == 8192,
          "alternate nonzero-offset block was not acquired exactly");
  require(lease.experts()[0].key == demand[0],
          "alternate Expert Key differs");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--resident-window") {
      test_resident_window_owns_complete_pinned_domain_without_io();
      test_resident_window_rejections_preserve_pins_and_no_io();
      test_registry_rejects_partial_resident_extension();
      std::cout << "resident Window Package/Lease acceptance passed\n";
      return 0;
    }
    // Catalog-only (no CUDA, no ring): usable in a CPU-only container.
    if (argc == 2 && std::string_view(argv[1]) == "--io-admission") {
      test_queue_depth_must_cover_one_arena_demand_wave();
      std::cout << "I/O Activation admission passed\n";
      return 0;
    }
    // Real rings and CUDA Arenas; the container must allow io_uring syscalls.
    if (argc == 2 && std::string_view(argv[1]) == "--io-activation") {
      test_queue_depth_must_cover_one_arena_demand_wave();
      test_io_uring_fixed_file_and_buffer_acquire();
      test_io_uring_accepts_multiple_caller_threads();
      test_one_thousand_real_ring_batches_reuse_fixed_resources();
      test_streaming_ring_admission_and_layer_pins();
      std::cout << "io-uring Activation acceptance passed\n";
      return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--device-arena") {
      test_device_arena_keeps_verified_bytes_and_lease_lifetime();
      test_device_arena_rejects_unsafe_state_and_rolls_back_copy_failures();
      std::cout << "device Arena Package/Lease acceptance passed\n";
      return 0;
    }
    require(argc == 1, "unknown package activation test arguments");
    test_resident_window_owns_complete_pinned_domain_without_io();
    test_resident_window_rejections_preserve_pins_and_no_io();
    test_registry_rejects_partial_resident_extension();
    test_device_arena_keeps_verified_bytes_and_lease_lifetime();
    test_device_arena_rejects_unsafe_state_and_rolls_back_copy_failures();
    test_operand_address_span_is_checked_before_plugin_admission();
    test_integer_operand_dtypes_reach_kernel_admission();
    test_registry_owns_registered_descriptor_and_ids();
    test_activates_two_package_catalog();
    test_runtime_retains_validated_launch_entry_point();
    test_routed_activation_direct_bindings_and_repeated_routes();
    test_demand_entries_have_non_aliasing_workspaces();
    test_zero_workspace_kernel_contract();
    test_large_expert_index_and_catalog_capacity_bound();
    test_metadata_files_reject_nonregular_and_duplicate_json();
    test_rejects_duplicate_expert_key();
    test_rejects_replaced_bound_file();
    test_rejects_unregistered_kernel();
    test_rejects_block_owner_and_overlapping_ranges();
    test_rejects_path_escape_and_oversized_integer();
    test_rejects_wrong_target_and_cross_package_contract();
    test_rejects_unknown_manifest_field();
    test_rejects_unknown_or_inconsistent_package_contract();
    test_rejects_pack_range_past_eof_and_wrong_manifest_owner();
    test_rejects_truncated_activation_json();
    test_partial_activation_closes_already_opened_packages();
    test_acquire_fault_warm_duplicate_and_rename();
    test_queue_depth_must_cover_one_arena_demand_wave();
    test_io_uring_fixed_file_and_buffer_acquire();
    test_io_uring_accepts_multiple_caller_threads();
    test_activation_prewarm_is_explicit_and_demand_stays_warm();
    test_short_read_aborts_fault_without_publication();
    test_fault_sha_rejects_active_same_inode_mutation();
    test_pinned_demand_fails_then_release_allows_eviction();
    test_mixed_hit_and_miss_reads_only_absent_expert();
    test_demand_pins_all_hits_before_fault_eviction();
    test_restart_rebinds_relocated_package_without_rebuild();
    test_unavailable_expert_fails_without_io();
    test_owner_filter_admits_only_owned_ids_before_any_read();
    test_streaming_ring_admission_and_layer_pins();
    test_prewarm_follows_the_popularity_profile();
    test_device_arena_rejects_a_streaming_ring();
    test_ten_thousand_runtime_fault_eviction_cycles_are_bounded();
    test_one_thousand_real_ring_batches_reuse_fixed_resources();
    test_alternate_package_contract_needs_no_runtime_branch();
    require(banned_allocations.load() == 0,
            "a request path allocated inside an allocation-banned window");
    std::cout << "{\"schema_version\":1,\"result\":\"passed\","
                 "\"synchronous_stress_cycles\":10000,"
                 "\"synchronous_faults\":"
              << stress_evidence.synchronous_faults
              << ",\"synchronous_reads\":"
              << stress_evidence.synchronous_reads
              << ",\"synchronous_rss_delta_pages\":"
              << stress_evidence.synchronous_rss_delta_pages
              << ",\"ring_batches\":1000,\"ring_reads\":"
              << stress_evidence.ring_reads
              << ",\"ring_rss_delta_pages\":"
              << stress_evidence.ring_rss_delta_pages << "}\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "package activation test: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
