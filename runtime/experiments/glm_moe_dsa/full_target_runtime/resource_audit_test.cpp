// Linux host test: real PackageRuntime, adapter, catalog, retained-FD Block
// Store and O_DIRECT pread. Only external CUDA C calls are a host-memory fixture;
// this is NOT GPU execution or an official numerical reference.
#include "resource_audit.hpp"
#include "package_runtime_adapter.hpp"
#include "sha256.hpp"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

namespace f6 = mirage::experiments::full_target_runtime;
namespace model = mirage::model_runtime_candidate;
namespace fs = std::filesystem;
using Json = nlohmann::json;
extern "C" void resource_fixture_distinct_alias(bool);
extern "C" void resource_fixture_fail_next_malloc();
#if defined(__APPLE__)
// The local syntax-only CUDA header is deliberately smaller than the real
// Linux CUDA headers used to compile/run this test.
extern "C" CUresult cuMemHostAlloc(void**, std::size_t, unsigned);
extern "C" CUresult cuMemFreeHost(void*);
extern "C" cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned);
#endif
namespace {
void require(bool value, const char* reason) { if (!value) throw std::runtime_error(reason); }
constexpr auto kernel = "fixture.routed.v1";
constexpr auto quantization = "fixture.u8.v1";
constexpr std::size_t block_bytes = 4096;
const std::string layout_sha(64, 'a');
struct TemporaryDirectory final {
  fs::path path;
  TemporaryDirectory() {
    auto name = (fs::canonical(fs::temp_directory_path()) / "mirage-f6-resources-XXXXXX").string();
    require(::mkdtemp(name.data()) != nullptr, "mkdtemp failed"); path = name;
  }
  ~TemporaryDirectory() { std::error_code ignored; fs::remove_all(path, ignored); }
};
void write(const fs::path& path, const std::string& text) {
  std::ofstream file(path, std::ios::binary); file.write(text.data(), text.size());
  require(static_cast<bool>(file), "fixture write failed");
}
std::uint64_t ns(timespec time) {
  return static_cast<std::uint64_t>(time.tv_sec) * 1'000'000'000ULL + time.tv_nsec;
}
fs::path fixture_package(const fs::path& root, bool slot_reuse = false) {
  fs::create_directory(root / "package");
  const std::vector<mirage::ExpertKey> keys = slot_reuse
      ? std::vector<mirage::ExpertKey>{{7, 0}, {7, 1}, {7, 2}, {7, 3}}
      : std::vector<mirage::ExpertKey>{{7, 0}, {8, 0}};
  std::string data;
  for (std::size_t i = 0; i < keys.size(); ++i) data.append(block_bytes, static_cast<char>(17 + 12 * i));
  const auto data_sha = mirage::detail::sha256_hex(data);
  write(root / "package/experts.pack", data);
  Json blocks = Json::array();
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const auto offset = i * block_bytes;
    const auto sha = mirage::detail::sha256_hex(data.substr(offset, block_bytes));
    const Json source{{"name", "literal"}, {"shard", "unused.safetensors"},
        {"offset", offset}, {"length", block_bytes}, {"sha256", sha}};
    const Json tensor{{"role", "weight"}, {"block_offset", 0}, {"length", block_bytes},
        {"dtype", "U8"}, {"shape", {block_bytes}}, {"element_strides", {1}}, {"sha256", sha},
        {"sources", Json::array({source})}};
    blocks.push_back({{"layer_id", keys[i].layer_id}, {"expert_id", keys[i].expert_id}, {"owner", "fixture"},
        {"pack_offset", offset}, {"useful_bytes", block_bytes}, {"stored_bytes", block_bytes},
        {"padding_bytes", 0}, {"sha256", sha},
        {"tensors", Json::array({tensor})}});
  }
  const Json index{{"schema_version", 1}, {"package_kind", "fixture-execution-package"},
      {"scope", "fixture"}, {"compiler_id", "literal-host-fixture"},
      {"model_id", "fixture/target"}, {"revision", "fixture"}, {"source_layout_sha256", layout_sha},
      {"source_manifest_sha256", std::string(64, 'b')}, {"config_sha256", std::string(64, 'c')},
      {"owner", "fixture"}, {"target_sm", "sm_fixture"}, {"kernel_id", kernel},
      {"kernel_plugin_abi", 1}, {"quantization_id", quantization},
      {"quantization", {{"method", "literal-u8"}}},
      {"workspace", {{"bytes_per_token", 0}, {"max_tokens", 1}}},
      {"alignment", block_bytes}, {"pack_gap_bytes", 0}, {"arena_slot_bytes", block_bytes},
      {"data_bytes", data.size()}, {"padding_bytes", 0}, {"pack_bytes", data.size()},
      {"pack_sha256", data_sha}, {"blocks", blocks}};
  const auto index_raw = index.dump() + '\n';
  const auto index_sha = mirage::detail::sha256_hex(index_raw);
  write(root / "package/index.json", index_raw);
  struct stat stat{};
  require(::stat((root / "package/experts.pack").c_str(), &stat) == 0, "stat pack failed");
#if defined(__APPLE__)
  const auto mtime = ns(stat.st_mtimespec), ctime = ns(stat.st_ctimespec);
#else
  const auto mtime = ns(stat.st_mtim), ctime = ns(stat.st_ctim);
#endif
  const Json binding{{"schema_version", 1}, {"package_kind", "fixture-execution-package"},
      {"index_sha256", index_sha}, {"model_id", "fixture/target"}, {"revision", "fixture"},
      {"layout_sha256", layout_sha}, {"owner", "fixture"}, {"pack_relative_path", "experts.pack"},
      {"pack_sha256", data_sha}, {"content_verified", true}, {"reader_mode", "direct-pread"},
      {"resolved_path", (root / "package/experts.pack").string()},
      {"file", {{"device", stat.st_dev}, {"inode", stat.st_ino}, {"size", stat.st_size},
                {"mtime_ns", mtime}, {"ctime_ns", ctime}}}};
  write(root / "binding.json", binding.dump() + '\n');
  const Json activation{{"schema_version", 1}, {"runtime_abi", "mirage-package-runtime-v1"},
      {"target", {{"model_id", "fixture/target"}, {"revision", "fixture"},
                  {"source_layout_sha256", layout_sha}, {"target_sm", "sm_fixture"}}},
      {"packages", {{{"role", "routed-experts"}, {"owner", "fixture"}, {"package_dir", "package"},
                     {"binding_receipt", "binding.json"}, {"package_sha256", index_sha}}}},
      {"arena", {{"slots", 2}, {"demand_slots", 1}}},
      {"io", {{"mode", "direct-pread"}, {"queue_depth", 2}, {"prewarm_blocks", 0},
              {"register_files", false}, {"register_buffers", "disabled"}}},
      {"integrity", {{"activation", "verified-local-binding"}, {"fault", "sha256"}}}};
  write(root / "activation.json", activation.dump() + '\n');
  return root / "activation.json";
}
Json fixture_plan() {
  Json plan{{"schema_version", 1}, {"limits", {{"max_positions", 4}, {"max_sessions", 1}}},
            {"buffers", Json::array()}, {"nodes", Json::array()}, {"routed_domains", Json::array()}};
  for (const std::uint32_t layer : {7, 8}) {
    const auto name = "fixture." + std::to_string(layer);
    plan["nodes"].push_back({{"node_id", name}, {"operation_id", name},
        {"node_kind", "routed-expert"}, {"kernel_id", kernel}});
    plan["routed_domains"].push_back({{"domain_id", name}, {"expert_node_id", name},
        {"expert_kernel_id", kernel}, {"layer_id", layer}, {"expert_id_start", 0},
        {"expert_count", 1}, {"top_k", 1}});
  }
  return plan;
}
struct Owner { std::size_t launches{}; };
bool package_valid(const mirage::PackageKernelDescriptor* p, const char**) {
  return p && p->kernel_id && p->kernel_id == std::string_view(kernel) &&
      p->block_alignment == block_bytes && p->slot_bytes == block_bytes && p->view_count == 1;
}
void* plugin_create(const void* input, const mirage::PackageKernelDescriptor*, const char**) {
  return const_cast<void*>(input);
}
void plugin_destroy(void*) {}
bool node_valid(void*, const mirage::ResidentNodeDescriptorV1*, const mirage::RoutedDomainDescriptorV1*, const char**) {
  return true;
}
std::int32_t launch(void* owner, const mirage::RoutedExpertLaunchV1* request) {
  if (!request || !request->outputs || !request->routes || request->route_count != 1) return 1;
  auto& count = static_cast<Owner*>(owner)->launches;
  ++count;
  *static_cast<unsigned*>(request->outputs[0]) =
      *static_cast<const unsigned char*>(request->routes[0].device_block);
  return 0;
}
const std::array ids{kernel};
mirage::RoutedExpertKernelPluginV1 plugin{1, "literal-host-fixture", ids.data(), ids.size(),
    &package_valid, &plugin_create, &plugin_destroy, &node_valid, &launch};

void two_real_routed_nodes_close_cold_warm_io_and_leases() {
  TemporaryDirectory temporary;
  const auto manifest = fixture_package(temporary.path);
  f6::ResourceAudit audit(fixture_plan(), 2);
  {
    mirage::KernelRegistry registry;
    auto owner = std::make_shared<Owner>();
    auto binding = audit.observe({plugin, owner});
    registry.register_routed_expert_plugin(binding.plugin, binding.activation_input);
    model::PackageRuntimeExpertStore store(mirage::PackageRuntime::activate(manifest, registry), 1);
    const std::array domains{mirage::RoutedDomainDescriptorV1{7, 0, 1, 1},
                            mirage::RoutedDomainDescriptorV1{8, 0, 1, 1}};
    std::array<mirage::ResidentNodeDescriptorV1, 2> nodes{};
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      nodes[i].operation_id = i == 0 ? "fixture.7" : "fixture.8";
      nodes[i].kernel_id = kernel; nodes[i].target_sm = "sm_fixture";
      store.validate_routed_node(nodes[i], domains[i]);
    }
    std::atomic_bool cancelled{false};
    for (std::size_t position = 0; position != 2; ++position) {
      require(audit.begin_forward(0, position), "cannot begin host forward");
      for (std::size_t i = 0; i != 2; ++i) {
        const std::array demand{mirage::ExpertKey{domains[i].layer_id, 0}};
        store.acquire(0, demand, cancelled);
        const auto e = store.experts(0).front();
        const mirage::RoutedExpertBindingV1 route{e.key.layer_id, e.key.expert_id, e.page_index,
            e.generation, e.device_block, e.block_bytes};
        unsigned output{};
        const std::array<void*, 1> outputs{&output};
        auto stream = reinterpret_cast<void*>(0x1234);
        const mirage::RoutedExpertLaunchV1 call{&nodes[i], &domains[i], &route, 1,
            nullptr, outputs.data(), nullptr, nullptr, nullptr, 0, 1, 23, position, stream};
        store.launch_routed(0, call);
        require(cudaEventRecord(reinterpret_cast<cudaEvent_t>(0x4321),
                                 reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess, "fixture record failed");
        require(cudaEventQuery(reinterpret_cast<cudaEvent_t>(0x4321)) == cudaSuccess, "fixture query failed");
        store.release(0);
        require(output == (i == 0 ? 17U : 29U), "actual Expert Block was not consumed by the fixture Plugin");
      }
      require(audit.end_forward(), "resource/Lease forward did not close");
    }
    require(owner->launches == 4, "real Kernel Plugin did not execute four calls");
  }
  const auto report = audit.finish();
  require(report.at("bounded_trace_healthy") == true, "missing complete real resource observation");
  require(report.at("completed_forwards") == 2 && report.at("routed_launches").size() == 4 &&
          report.at("reads").size() == 2, "real two-node cold/warm trace differs");
  require(report.at("totals").at("faults") == 2 && report.at("totals").at("hits") == 2 &&
          report.at("totals").at("filesystem_bytes") == 8192 &&
          report.at("observed_resources_retired") == true, "actual resource totals differ");
}

void direct_host_and_driver_calls_are_individually_observed() {
  f6::ResourceAudit audit(fixture_plan(), 2);
  void* host{}; void* alias{}; void* pinned{}; CUdeviceptr device{};
  require(cudaHostAlloc(&host, 123, 0) == cudaSuccess, "external host allocation failed");
  resource_fixture_distinct_alias(true);
  const auto mapped = cudaHostGetDevicePointer(&alias, host, 0);
  resource_fixture_distinct_alias(false);
  require(mapped == cudaSuccess && alias != host, "actual API alias did not differ from host");
  require(cuMemAlloc(&device, 257) == CUDA_SUCCESS, "external Driver allocation failed");
  require(cuMemHostAlloc(&pinned, 511, 0) == CUDA_SUCCESS, "external Driver host allocation failed");
  require(cuMemFreeHost(pinned) == CUDA_SUCCESS && cuMemFree(device) == CUDA_SUCCESS &&
          cudaFreeHost(host) == cudaSuccess, "external API retirement failed");
  const auto out = audit.finish();
  const auto& rows = out.at("resources");
  require(rows.size() == 3, "direct Host/Driver API variants are absent from observed records");
  const std::array<const char*, 3> kinds{"cudaHostAlloc", "cuMemAlloc_v2", "cuMemHostAlloc"};
  const std::array<std::size_t, 3> sizes{123, 257, 511};
  const std::array<std::uintptr_t, 3> pointers{reinterpret_cast<std::uintptr_t>(host),
      static_cast<std::uintptr_t>(device), reinterpret_cast<std::uintptr_t>(pinned)};
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    require(r.at("kind") == kinds[i] && r.at("bytes") == sizes[i] &&
            r.at("physical_bytes") == sizes[i] && r.at("pointer") == pointers[i] &&
            r.at("allocation_status") == 0 && r.at("release_status") == 0 &&
            r.at("allocation_order") < r.at("released_order") && r.at("live") == false,
            "direct API record lost actual identity/bytes/retirement");
  }
  require(rows[0].at("device_alias") == reinterpret_cast<std::uintptr_t>(alias) &&
          rows[0].at("alias_order") > rows[0].at("allocation_order") && rows[0].at("alias_status") == 0,
          "actual distinct host/device alias was not preserved");
  require(out.at("totals").at("observed_direct_physical_peak_bytes") == 891 &&
          out.at("totals").at("observed_direct_physical_live_bytes") == 0 &&
          out.at("observed_resources_retired") == true, "direct API byte accounting differs");
  // This API-only test deliberately does not claim any completed forward.
  require(out.at("bounded_trace_healthy") == false &&
          out.at("first_error") == "incomplete bounded execution observation" &&
          out.at("completed_forwards") == 0, "API-only trace falsely accepted full execution");
}

void generation_is_per_actual_arena_slot_not_logical_expert() {
  TemporaryDirectory temporary;
  const auto manifest = fixture_package(temporary.path, true);
  auto plan = fixture_plan();
  plan["nodes"].erase(1); plan["routed_domains"].erase(1);
  plan["routed_domains"][0]["expert_count"] = 4;
  plan["limits"]["max_positions"] = 12;
  f6::ResourceAudit audit(plan, 12);
  std::array<std::uint64_t, 12> generations{};
  std::array<std::uintptr_t, 12> addresses{};
  {
    mirage::KernelRegistry registry;
    auto owner = std::make_shared<Owner>();
    auto binding = audit.observe({plugin, owner});
    registry.register_routed_expert_plugin(binding.plugin, binding.activation_input);
    model::PackageRuntimeExpertStore store(mirage::PackageRuntime::activate(manifest, registry), 1);
    const mirage::RoutedDomainDescriptorV1 domain{7, 0, 4, 1};
    mirage::ResidentNodeDescriptorV1 node{};
    node.operation_id = "fixture.7"; node.kernel_id = kernel; node.target_sm = "sm_fixture";
    store.validate_routed_node(node, domain);
    // A stays on a high-generation slot while B is repeatedly hit; finally A
    // moves to the other, lower-generation slot. The real LRU chooses every
    // slot and generation; neither is synthesized by this fixture.
    const std::array<std::uint32_t, 12> ids{0, 1, 2, 1, 0, 1, 2, 1, 0, 2, 3, 0};
    std::atomic_bool cancelled{false};
    for (std::size_t position = 0; position < ids.size(); ++position) {
      require(audit.begin_forward(0, position), "cannot begin real eviction forward");
      const std::array demand{mirage::ExpertKey{7, ids[position]}};
      try { store.acquire(0, demand, cancelled); }
      catch (const std::exception& e) {
        throw std::runtime_error("actual eviction acquire at position " + std::to_string(position) + ": " + e.what());
      }
      const auto e = store.experts(0).front();
      generations[position] = e.generation;
      addresses[position] = reinterpret_cast<std::uintptr_t>(e.device_block);
      const mirage::RoutedExpertBindingV1 route{e.key.layer_id, e.key.expert_id, e.page_index,
          e.generation, e.device_block, e.block_bytes};
      unsigned output{};
      const std::array<void*, 1> outputs{&output};
      auto stream = reinterpret_cast<void*>(0x1234);
      const mirage::RoutedExpertLaunchV1 call{&node, &domain, &route, 1,
          nullptr, outputs.data(), nullptr, nullptr, nullptr, 0, 1, 42, position, stream};
      store.launch_routed(0, call);
      require(cudaEventRecord(reinterpret_cast<cudaEvent_t>(0x4321),
                               reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess, "eviction record failed");
      require(cudaEventQuery(reinterpret_cast<cudaEvent_t>(0x4321)) == cudaSuccess, "eviction query failed");
      store.release(0);
      require(output == 17 + 12 * ids[position], "real eviction loaded the wrong Block");
      require(audit.end_forward(), "real slot-generation trace did not close");
    }
    require(owner->launches == 12, "real eviction Plugin calls differ");
  }
  const auto out = audit.finish();
  require(generations[8] == 5 && generations[11] == 3 && addresses[8] != addresses[11],
          "real Arena did not produce the lower-generation different-slot counterexample");
  require(out.at("bounded_trace_healthy") == true && out.at("completed_forwards") == 12 &&
          out.at("routed_launches").size() == 12 && out.at("reads").size() == 9 &&
          out.at("totals").at("faults") == 9 && out.at("totals").at("hits") == 3 &&
          out.at("totals").at("filesystem_bytes") == 36864 &&
          out.at("observed_resources_retired") == true, "legitimate slot reuse was rejected or miscounted");
}

void unobserved_typed_allocation_cannot_silently_retire() {
  // A genuine allocation outside this observation's ownership window. The
  // typed release MUST still delegate real cleanup, but cannot close a ledger
  // that never saw the corresponding allocation.
  void* pointer{};
  require(cudaMalloc(&pointer, 257) == cudaSuccess, "external pre-audit allocation failed");
  f6::ResourceAudit audit(fixture_plan(), 1);
  require(cudaFree(pointer) == cudaSuccess, "real unmatched CUDA release was blocked");
  const auto out = audit.finish();
  require(out.at("bounded_trace_healthy") == false &&
          out.at("first_error") == "unmatched typed release",
          "unknown successful typed release was silently ignored");
  const auto& rows = out.at("unexplained_typed_releases");
  require(rows.size() == 1 && rows[0].at("api") == "cudaFree" &&
          rows[0].at("pointer") == reinterpret_cast<std::uintptr_t>(pointer) &&
          rows[0].at("status") == 0 && rows[0].at("order").get<std::uint64_t>() > 0,
          "unmatched release lost actual API identity/result");
  require(out.at("resources").empty() && out.at("completed_forwards") == 0,
          "unmatched release fabricated an allocation or completed forward");
}

void failed_allocation_reports_requested_but_zero_physical_bytes() {
  f6::ResourceAudit audit(fixture_plan(), 1);
  void* pointer = reinterpret_cast<void*>(0x1234);
  resource_fixture_fail_next_malloc();
  const auto status = cudaMalloc(&pointer, 4096);
  require(status == static_cast<cudaError_t>(2) && pointer == reinterpret_cast<void*>(0x1234),
          "external CUDA call did not return the intended allocation failure");
  const auto out = audit.finish();
  const auto& rows = out.at("resources");
  require(rows.size() == 1 && rows[0].at("kind") == "cudaMalloc" &&
          rows[0].at("bytes") == 4096 && rows[0].at("allocation_status") == 2 &&
          rows[0].at("pointer") == 0 && rows[0].at("live") == false,
          "failed allocation lost requested size/status or consumed the undefined output");
  require(rows[0].at("physical_bytes") == 0,
          "failed allocation was presented as physical bytes");
  require(out.at("totals").at("observed_direct_physical_peak_bytes") == 0 &&
          out.at("totals").at("observed_direct_physical_live_bytes") == 0 &&
          out.at("bounded_trace_healthy") == false &&
          out.at("first_error") == "direct allocation failed or invalid" &&
          out.at("completed_forwards") == 0,
          "failed allocation fabricated physical ownership or accepted execution");
}
}  // namespace

int main() {
  try {
    two_real_routed_nodes_close_cold_warm_io_and_leases();
    direct_host_and_driver_calls_are_individually_observed();
    generation_is_per_actual_arena_slot_not_logical_expert();
    unobserved_typed_allocation_cannot_silently_retire();
    failed_allocation_reports_requested_but_zero_physical_bytes();
    std::cout << "resource_audit_test: PASS (real POSIX/PackageRuntime; external CUDA fixture only)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "resource_audit_test: FAIL: " << error.what() << '\n'; return 1;
  }
}
