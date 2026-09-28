// Host-only descriptor-marshalling fixture. Resident callbacks are external
// test providers, never a claim that the native CUDA providers accepted a Plan.
#include "descriptor_preflight.hpp"
#include "mirage/kernel_plugin.hpp"
#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"
#include "sha256.hpp"
#include <nlohmann/json.hpp>

#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace gen = mirage::experiments::full_target_runtime;
using Json = nlohmann::json;
namespace {
void require(bool value, const char* reason) { if (!value) throw std::runtime_error(reason); }
unsigned validates{}, creates{}, launches{};
unsigned routed_instance_validates{};
bool validate_fixture(const mirage::ResidentNodeDescriptorV1* d, const char** reason) {
  ++validates;
  const bool ok = d && std::string_view(d->kernel_id) == "fixture.transform.v1" &&
      std::string_view(d->operation_id) == "fixture.operation" && d->input_count == 1 &&
      d->output_count == 1 && d->mutable_state_count == 0 && d->resident_operand_count == 2 &&
      d->inputs && d->outputs && d->resident_operands && d->workspace_bytes == 64 &&
      d->workspace_alignment == 256 && d->inputs[0].dtype == mirage::ScalarType::bf16 &&
      d->inputs[0].rank == 2 && d->inputs[0].bytes == 6 && d->inputs[0].shape[1] == 3 &&
      d->inputs[0].element_strides[1] == 1 &&
      std::string_view(d->resident_operands[0].view_id) == "weight-b" &&
      d->resident_operands[0].offset == 4096 && d->resident_operands[0].bytes == 8 &&
      std::string_view(d->resident_operands[1].view_id) == "weight-a" &&
      d->resident_operands[1].offset == 0 && d->resident_operands[1].bytes == 6;
  if (reason) *reason = ok ? nullptr : "literal external Resident descriptor differs";
  return ok;
}
void* create_fixture(const void*, const mirage::ResidentNodeDescriptorV1* const*, std::size_t, const char**) {
  ++creates; return nullptr;
}
void destroy_fixture(void*) {}
std::int32_t launch_fixture(void*, const mirage::ResidentLaunchV1*) { ++launches; return 1; }
bool unused_package(const mirage::PackageKernelDescriptor*, const char**) { return false; }
void* unused_routed_create(const void*, const mirage::PackageKernelDescriptor*, const char**) {
  ++creates; return nullptr;
}
bool unused_routed_instance(void*, const mirage::ResidentNodeDescriptorV1*,
                           const mirage::RoutedDomainDescriptorV1*, const char**) {
  ++routed_instance_validates; return false;
}
std::int32_t unused_routed_launch(void*, const mirage::RoutedExpertLaunchV1*) { ++launches; return 1; }
Json tensor(const char* key, const char* id, std::size_t width) {
  return {{key, id}, {"dtype", "bf16"}, {"element_bytes", 2}, {"shape", {1, width}},
          {"element_strides", {width, 1}}, {"bytes", width * 2}};
}
Json fixture() {
  return {{"schema_version", 1}, {"plan_kind", "mirage-model-execution-plan"},
          {"identity", {{"target_sm", "sm_121"}, {"kernel_plugin_abi", 1}}},
          {"buffers", {tensor("buffer_id", "in", 3), tensor("buffer_id", "out", 3)}},
          {"resident_operands", {tensor("view_id", "weight-a", 3), tensor("view_id", "weight-b", 4)}},
          {"nodes", {{{"node_id", "fixture.node"}, {"node_kind", "resident"},
                       {"operation_id", "fixture.operation"}, {"kernel_id", "fixture.transform.v1"},
                       {"kernel_plugin_abi", 1}, {"inputs", {"in"}}, {"outputs", {"out"}},
                       {"mutable_state", Json::array()}, {"resident_views", {"weight-b", "weight-a"}},
                       {"workspace_bytes", 64}, {"workspace_alignment", 256}}}},
          {"routed_domains", Json::array()}};
}
mirage::KernelRegistry registry() {
  mirage::KernelRegistry result;
  const char* ids[]{"fixture.transform.v1"};
  result.register_resident_plugin({1, "fixture.provider", ids, 1, &validate_fixture,
                                   &create_fixture, &destroy_fixture, &launch_fixture});
  return result;
}
void real_callback_and_planned_placement() {
  auto kernels = registry();
  validates = creates = launches = 0;
  const auto result = gen::preflight_descriptors(fixture(), kernels);
  require(result.at("accepted") == true && result.at("node_count") == 1 &&
          result.at("resident_nodes") == 1 && result.at("routed_nodes") == 0 && validates == 1 &&
          creates == 0 && launches == 0, "preflight did not use only the actual validation callback");
  const auto& placement = result.at("planned_resident_layout");
  require(placement.at("view_count") == 2 && placement.at("data_bytes") == 14 &&
          placement.at("pack_bytes") == 8192 && placement.at("alignment") == 4096 &&
          result.at("create_performed") == false && result.at("launch_performed") == false &&
          result.at("actual_package_verified") == false, "planned layout scope/placement differs");
}
void register_routed(mirage::KernelRegistry& kernels) {
  const char* ids[]{mirage::plugins::glm_moe_dsa::routed_expert_kernel_id};
  kernels.register_routed_expert_plugin({1, "fixture.routed-registration-only", ids, 1,
      &unused_package, &unused_routed_create, &destroy_fixture, &unused_routed_instance, &unused_routed_launch});
}
Json routed_fixture() {
  auto plan = fixture();
  auto hidden = tensor("buffer_id", "hidden", 6144), output = tensor("buffer_id", "expert-out", 6144);
  auto ids = tensor("buffer_id", "route-ids", 8), weights = tensor("buffer_id", "route-weights", 8);
  ids["dtype"] = "int32"; ids["element_bytes"] = 4; ids["bytes"] = 32;
  weights["dtype"] = "fp32"; weights["element_bytes"] = 4; weights["bytes"] = 32;
  for (const auto& buffer : {hidden, output, ids, weights}) plan["buffers"].push_back(buffer);
  plan["nodes"].push_back({{"node_id", "fixture.routed"}, {"node_kind", "routed-expert"},
      {"operation_id", "fixture.routed"}, {"kernel_id", mirage::plugins::glm_moe_dsa::routed_expert_kernel_id},
      {"kernel_plugin_abi", 1}, {"inputs", {"hidden", "route-ids", "route-weights"}},
      {"outputs", {"expert-out"}}, {"mutable_state", Json::array()}, {"resident_views", Json::array()},
      {"workspace_bytes", 12582912}, {"workspace_alignment", 256}});
  plan["routed_domains"].push_back({{"domain_id", "fixture.domain"}, {"expert_node_id", "fixture.routed"},
      {"layer_id", 3}, {"expert_id_start", 0}, {"expert_count", 256}, {"top_k", 8},
      {"expert_kernel_id", mirage::plugins::glm_moe_dsa::routed_expert_kernel_id},
      {"expert_kernel_plugin_abi", 1}});
  return plan;
}
void production_routed_static_contract_without_fake_instance() {
  auto kernels = registry(); register_routed(kernels);
  creates = launches = routed_instance_validates = 0;
  const auto result = gen::preflight_descriptors(routed_fixture(), kernels);
  require(result.at("accepted") == true && result.at("node_count") == 2 &&
          result.at("resident_nodes") == 1 && result.at("routed_nodes") == 1 &&
          result.at("nodes")[1].at("validation") == "routed-production-static" &&
          creates == 0 && launches == 0 && routed_instance_validates == 0,
          "routed descriptor did not cross both production static contracts without fake instance");
}
void unknown_kernel_and_workspace_rejection() {
  auto kernels = registry(); register_routed(kernels);
  auto plan = routed_fixture();
  plan["nodes"][0]["kernel_id"] = "unregistered.kernel";
  auto result = gen::preflight_descriptors(plan, kernels);
  require(result.at("accepted") == false && result.at("nodes")[0].at("accepted") == false &&
          result.at("nodes")[0].at("node_id") == "fixture.node" &&
          result.at("nodes")[1].at("accepted") == true, "unknown Kernel was skipped or lost node context");
  plan = routed_fixture(); plan["nodes"][1]["workspace_bytes"] = 12582911;
  result = gen::preflight_descriptors(plan, kernels);
  require(result.at("accepted") == false && result.at("nodes")[1].at("accepted") == false &&
          result.at("nodes")[1].at("reason") == "routed node workspace differs",
          "insufficient workspace bypassed production validation");
  plan = fixture(); plan["nodes"][0]["workspace_bytes"] = 63;
  result = gen::preflight_descriptors(plan, kernels);
  require(result.at("accepted") == false && result.at("nodes")[0].at("reason") ==
          "literal external Resident descriptor differs", "Resident rejection was lost");
}
void production_shape_stride_and_m1_rejection() {
  auto kernels = registry(); register_routed(kernels);
  for (unsigned variant = 0; variant != 3; ++variant) {
    auto plan = routed_fixture();
    if (variant == 0) plan["buffers"][2]["shape"][1] = 6143;
    if (variant == 1) {
      plan["buffers"][2]["element_strides"][1] = 2;
      plan["buffers"][2]["bytes"] = 24574;
    }
    if (variant == 2) {
      for (std::size_t i = 2; i != 6; ++i) {
        plan["buffers"][i]["shape"][0] = 2;
        plan["buffers"][i]["bytes"] = plan["buffers"][i]["bytes"].get<std::size_t>() * 2;
      }
    }
    const auto result = gen::preflight_descriptors(plan, kernels);
    require(result.at("accepted") == false && result.at("nodes")[1].at("accepted") == false,
            "incorrect shape/stride or M=2 reached an accepted static AOT contract");
    if (variant == 2) require(result.at("nodes")[1].at("reason") == "fixed routed descriptor differs",
                             "only the looser model contract ran; native M=1 contract was skipped");
  }
}
void malformed_extent_and_reference_rejection() {
  auto kernels = registry();
  for (unsigned variant = 0; variant != 4; ++variant) {
    auto plan = fixture();
    if (variant == 0) plan["buffers"][0]["element_strides"] = Json::array({3});
    if (variant == 1) plan["buffers"][0]["shape"][1] = 0;
    if (variant == 2) plan["buffers"][0]["bytes"] = 5;
    if (variant == 3) plan["nodes"][0]["inputs"][0] = "absent.buffer";
    bool rejected = false;
    try { static_cast<void>(gen::preflight_descriptors(plan, kernels)); }
    catch (const std::exception&) { rejected = true; }
    require(rejected, "unsafe descriptor marshalling was accepted");
  }
}

// The full Plan fixture below checks transport of the already-authenticated
// compiler fields against the original JSON, not CUDA math or native Resident
// acceptance. Its static routed checks still link the real production sources.
std::map<std::string, const Json*> full_operations, full_buffers, full_operands;
bool same_tensor(const mirage::RuntimeTensorDescriptorV1& d, const Json& raw) {
  const std::map<std::string, mirage::ScalarType> types{{"int64", mirage::ScalarType::int64},
      {"int32", mirage::ScalarType::int32}, {"fp32", mirage::ScalarType::fp32},
      {"bf16", mirage::ScalarType::bf16}, {"fp8_e4m3", mirage::ScalarType::fp8_e4m3},
      {"uint8", mirage::ScalarType::uint8}};
  if (d.bytes != raw.at("bytes") || d.dtype != types.at(raw.at("dtype")) || d.rank != raw.at("shape").size())
    return false;
  for (std::size_t i = 0; i != 4; ++i) {
    const auto shape = i < d.rank ? raw.at("shape")[i].get<std::int64_t>() : 0;
    const auto stride = i < d.rank ? raw.at("element_strides")[i].get<std::int64_t>() : 0;
    if (d.shape[i] != shape || d.element_strides[i] != stride) return false;
  }
  return true;
}
bool validate_full_transport(const mirage::ResidentNodeDescriptorV1* d, const char** reason) {
  ++validates;
  bool ok = false;
  try {
    const auto& node = *full_operations.at(d->operation_id);
    ok = d->kernel_id == node.at("kernel_id") && std::string_view(d->target_sm) == "sm_121" &&
        d->workspace_bytes == node.at("workspace_bytes") && d->workspace_alignment == node.at("workspace_alignment");
    const auto check = [&](const char* field, const mirage::RuntimeTensorDescriptorV1* actual, std::size_t count) {
      const auto& ids = node.at(field);
      if (ids.size() != count || (count && !actual)) return false;
      for (std::size_t i = 0; i != count; ++i)
        if (actual[i].buffer_id != ids[i] || !same_tensor(actual[i], *full_buffers.at(ids[i]))) return false;
      return true;
    };
    ok = ok && check("inputs", d->inputs, d->input_count) && check("outputs", d->outputs, d->output_count) &&
        check("mutable_state", d->mutable_state, d->mutable_state_count);
    const auto& ids = node.at("resident_views");
    ok = ok && ids.size() == d->resident_operand_count;
    for (std::size_t i = 0; ok && i != ids.size(); ++i) {
      const auto& v = d->resident_operands[i];
      mirage::RuntimeTensorDescriptorV1 t{v.view_id, v.bytes, v.dtype, v.rank, {}, {}};
      std::copy(std::begin(v.shape), std::end(v.shape), t.shape);
      std::copy(std::begin(v.element_strides), std::end(v.element_strides), t.element_strides);
      ok = v.view_id == ids[i] && same_tensor(t, *full_operands.at(ids[i])) && v.offset % 4096 == 0;
    }
  } catch (...) { ok = false; }
  if (reason) *reason = ok ? nullptr : "full compiler descriptor changed while marshalling";
  return ok;
}
void frozen_full_plan_stdin() {
  std::string raw;
  char block[4096];
  while (std::cin.read(block, sizeof(block)) || std::cin.gcount()) {
    require(raw.size() + static_cast<std::size_t>(std::cin.gcount()) <= 32 * 1024 * 1024,
            "host-only Plan fixture exceeds read bound");
    raw.append(block, static_cast<std::size_t>(std::cin.gcount()));
  }
  require(std::cin.eof() && mirage::detail::sha256_hex(raw) ==
          "f045aa815ddbaeaec2570ae59371eb140808f9738d0107f7a6cc8d4193ffd9d7",
          "stdin is not the exact frozen official compiler Plan");
  const auto plan = Json::parse(raw);
  std::set<std::string> kernel_ids;
  for (const auto& row : plan.at("nodes")) {
    require(full_operations.emplace(row.at("operation_id"), &row).second, "duplicate fixture operation");
    if (row.at("node_kind") != "routed-expert") kernel_ids.insert(row.at("kernel_id"));
  }
  for (const auto& row : plan.at("buffers")) full_buffers.emplace(row.at("buffer_id"), &row);
  for (const auto& row : plan.at("resident_operands")) full_operands.emplace(row.at("view_id"), &row);
  std::vector<const char*> ids;
  for (const auto& id : kernel_ids) ids.push_back(id.c_str());
  mirage::KernelRegistry kernels;
  kernels.register_resident_plugin({1, "fixture.full-plan-marshalling-not-native", ids.data(), ids.size(),
      &validate_full_transport, &create_fixture, &destroy_fixture, &launch_fixture});
  register_routed(kernels);
  validates = creates = launches = routed_instance_validates = 0;
  const auto result = gen::preflight_descriptors(plan, kernels);
  require(result.at("accepted") == true && result.at("node_count") == 1150 &&
          result.at("resident_nodes") == 1075 && result.at("routed_nodes") == 75 &&
          validates == 1075 && creates == 0 && launches == 0 && routed_instance_validates == 0,
          "the full compiler Plan was not covered exactly once without activation");
  const auto& layout = result.at("planned_resident_layout");
  // Independently obtained from the Python Resident Builder's placement helpers
  // and the pinned f045 Plan, not this marshaller or any generated GPU value.
  require(layout.at("view_count") == 1507 && layout.at("data_bytes") == 21909778432ULL &&
          layout.at("pack_bytes") == 21910478848ULL && layout.at("layout_sha256") ==
          "370f84971f1d4220be46feef85286b386a5a580f5fca61c891d402fba27e69f9",
          "full planned layout differs from the independent Builder placement");
  full_operations.clear(); full_buffers.clear(); full_operands.clear();
  std::cout << "PASS frozen full Plan 1150 nodes/1507 views; Resident transport fixture only, 75 production static routed checks\n";
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--full-plan-stdin") { frozen_full_plan_stdin(); return 0; }
    require(argc == 1, "unknown host-test control");
    real_callback_and_planned_placement();
    std::cout << "PASS external callback and planned placement; no create/launch\n";
    production_routed_static_contract_without_fake_instance();
    std::cout << "PASS production routed static contracts without a fake activation\n";
    unknown_kernel_and_workspace_rejection();
    std::cout << "PASS unknown Kernel and production workspace rejection\n";
    production_shape_stride_and_m1_rejection();
    std::cout << "PASS production shape/stride and native-only M=1 rejection\n";
    malformed_extent_and_reference_rejection();
    std::cout << "PASS unsafe marshalling input rejection\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
