#include "model_package_plan.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace candidate = mirage::model_runtime_candidate;
using Json = nlohmann::json;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

Json identity() {
  return {{"model_id", "fixture/unrelated-target"}, {"revision", "fixture-pin"},
          {"source_layout_sha256", std::string(64, 'a')},
          {"graph_sha256", std::string(64, 'b')}, {"graph_variant", "fixture"},
          {"target_sm", "sm_90"}, {"kernel_plugin_abi", 1},
          {"checkpoint_storage_dtype", "opaque-storage"},
          {"compute_dtype", "opaque-compute"}, {"accumulation_dtype", "opaque-accum"},
          {"router_scoring_dtype", "opaque-router"},
          {"tokenizer_sha256", std::string(64, 'c')}};
}

Json tensor(const char* id_field, const char* id, const char* dtype,
            const std::size_t element_bytes, Json shape, Json strides,
            const std::size_t bytes) {
  return {{id_field, id}, {"dtype", dtype}, {"element_bytes", element_bytes},
          {"shape", std::move(shape)}, {"element_strides", std::move(strides)},
          {"bytes", bytes}};
}

Json buffer(const char* id, const char* storage, const char* dtype,
            const std::size_t element_bytes, Json shape, Json strides,
            const std::size_t bytes, const std::size_t from,
            const std::size_t through) {
  auto result = tensor("buffer_id", id, dtype, element_bytes,
                       std::move(shape), std::move(strides), bytes);
  result.update({{"storage", storage}, {"alignment", 8},
                 {"initialization", std::string(storage) == "input" ? "caller" :
                      std::string(storage) == "session-state" ? "zero" : "undefined"},
                 {"live_from", from}, {"live_through", through}});
  return result;
}

Json node(const char* id, const char* kind, const char* kernel,
          Json dependencies, Json inputs, Json outputs,
          Json state = Json::array(), Json views = Json::array()) {
  return {{"node_id", id}, {"node_kind", kind}, {"operation_id", id},
          {"kernel_id", kernel}, {"kernel_plugin_abi", 1},
          {"dependencies", std::move(dependencies)}, {"inputs", std::move(inputs)},
          {"outputs", std::move(outputs)}, {"mutable_state", std::move(state)},
          {"resident_views", std::move(views)}, {"workspace_bytes", 32},
          {"workspace_alignment", 16}};
}

struct Fixture {
  Json plan;
  Json resident;
};

Fixture dense_fixture() {
  auto gamma = tensor("view_id", "gamma", "bf16", 2, {3}, {1}, 6);
  auto weight = tensor("view_id", "weight", "bf16", 2, {1, 3}, {3, 1}, 6);
  Json plan = {
      {"schema_version", 1}, {"plan_kind", "mirage-model-execution-plan"},
      {"identity", identity()},
      {"limits", {{"max_sessions", 3}, {"max_positions", 256}, {"vocab_size", 32}}},
      {"buffers", {
          buffer("tokens", "input", "int32", 4, {1}, {1}, 4, 0, 0),
          buffer("cache", "session-state", "bf16", 2, {1, 3}, {3, 1}, 6, 0, 1),
          buffer("hidden", "scratch", "bf16", 2, {1, 3}, {3, 1}, 6, 0, 1),
          buffer("final", "output", "bf16", 2, {1, 3}, {3, 1}, 6, 1, 2),
          buffer("logits", "output", "fp32", 4, {1, 3}, {3, 1}, 12, 1, 2),
          buffer("greedy", "output", "int32", 4, {1}, {1}, 4, 1, 2)}},
      {"resident_operands", {gamma, weight}},
      {"nodes", {
          node("prepare", "resident", "fixture.resident", Json::array(),
               {"tokens"}, {"hidden"}, {"cache"}, {"weight"}),
          node("finish", "resident", "fixture.resident", {"prepare"},
               {"hidden"}, {"final", "logits", "greedy"}, {"cache"}, {"gamma"})}},
      {"routed_domains", Json::array()},
      {"outputs", {{"final_hidden_buffer", "final"}, {"logits_buffer", "logits"},
                    {"greedy_token_buffer", "greedy"}}}};
  const auto index_view = [](Json value, const std::size_t offset) {
    value["length"] = value.at("bytes");
    value.erase("bytes");
    value.update({{"offset", offset}, {"alignment", 2},
                  {"sha256", std::string(64, 'd')}, {"sources", Json::array()},
                  {"source_set_sha256", std::string(64, 'e')}});
    return value;
  };
  Json resident = {
      {"schema_version", 1}, {"package_kind", "mirage-resident-execution-package"},
      {"compiler_id", "fixture-compiler"}, {"identity", identity()},
      {"plan_sha256", std::string(64, 'f')},
      {"build_contract_sha256", std::string(64, 'a')},
      {"pack_relative_path", "resident.pack"}, {"pack_sha256", std::string(64, 'b')},
      {"alignment", 16}, {"data_bytes", 12}, {"padding_bytes", 84}, {"pack_bytes", 96},
      {"views", {index_view(weight, 16), index_view(gamma, 64)}}};
  return {std::move(plan), std::move(resident)};
}

Fixture named_output_fixture() {
  auto fixture = dense_fixture();
  fixture.plan["schema_version"] = 2;
  fixture.plan["outputs"] = {
      {{"name", "zeta"}, {"buffer_id", "greedy"}},
      {{"name", "middle"}, {"buffer_id", "final"}},
      {{"name", "alpha"}, {"buffer_id", "logits"}}};
  return fixture;
}

candidate::PlanSpec project_plan(const Fixture& fixture) {
  return candidate::project_model_plan(
      fixture.plan, fixture.resident, {}, 2, 128);
}

void test_named_outputs_preserve_list_order_and_graph() {
  const auto fixture = named_output_fixture();
  const auto result = project_plan(fixture);
  require(result.output_buffers == std::vector<std::size_t>({5, 3, 4}),
          "named outputs were sorted or mapped to fixed roles");
  require(result.buffers.size() == 6 && result.nodes.size() == 2 &&
              result.nodes[1].outputs == std::vector<std::size_t>({3, 4, 5}) &&
              result.resident_operands[0].offset == 64,
          "named outputs changed graph or Resident projection");
}

void test_named_outputs_accept_a_single_produced_output() {
  auto fixture = named_output_fixture();
  fixture.plan["outputs"] = {{{"name", "result"}, {"buffer_id", "final"}}};
  auto& buffers = fixture.plan["buffers"];
  buffers.erase(buffers.begin() + 4, buffers.end());
  fixture.plan["nodes"][1]["outputs"] = {"final"};
  const auto result = project_plan(fixture);
  require(result.output_buffers == std::vector<std::size_t>{3} &&
              result.buffers.size() == 4,
          "named outputs require extra public output buffers");
}

void test_schema_dispatch_preserves_v1_outputs() {
  const auto result = project_plan(dense_fixture());
  require(result.output_buffers == std::vector<std::size_t>({3, 4, 5}),
          "schema dispatch changed v1 output order");
}

template <class Mutation>
void reject_named(Mutation mutation, const char* message) {
  auto fixture = named_output_fixture();
  mutation(fixture);
  try {
    static_cast<void>(project_plan(fixture));
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(message);
}

void test_named_output_validation() {
  reject_named([](Fixture& f) { f.plan["outputs"][1]["name"] = "zeta"; },
               "duplicate public output name accepted");
  reject_named([](Fixture& f) { f.plan["outputs"][1]["buffer_id"] = "greedy"; },
               "duplicate public output buffer accepted");
  reject_named([](Fixture& f) { f.plan["outputs"] = Json::array(); },
               "empty public outputs accepted");
  reject_named([](Fixture& f) { f.plan["outputs"] = dense_fixture().plan["outputs"]; },
               "v1 output object accepted as schema 2");
  reject_named([](Fixture& f) { f.plan["outputs"][0]["extra"] = 1; },
               "unknown named output field discarded");
  for (const auto* field : {"name", "buffer_id"}) {
    reject_named([&](Fixture& f) { f.plan["outputs"][0].erase(field); },
                 "missing named output field accepted");
    for (const auto& value : {Json(""), Json(std::string("bad\0id", 6)),
                             Json(nullptr), Json(1), Json(true), Json::array()}) {
      reject_named([&](Fixture& f) { f.plan["outputs"][0][field] = value; },
                   "invalid named output identifier accepted");
    }
  }
  for (const auto& row : {Json("greedy"), Json::array({"result", "greedy"})}) {
    reject_named([&](Fixture& f) { f.plan["outputs"][0] = row; },
                 "non-object named output row accepted");
  }
  for (const auto* id : {"tokens", "hidden", "cache", "missing"}) {
    reject_named([&](Fixture& f) { f.plan["outputs"][0]["buffer_id"] = id; },
                 "non-output or unknown public buffer accepted");
  }
  reject_named([](Fixture& f) { f.plan["nodes"][1]["outputs"] = {"final", "logits"}; },
               "public output without a producer accepted");
  reject_named([](Fixture& f) { f.plan["outputs"].erase(0); },
               "unexported output storage accepted");
  for (const auto& schema : {Json(true), Json(1.0), Json(2.0), Json(0), Json(-1), Json(3)}) {
    reject_named([&](Fixture& f) { f.plan["schema_version"] = schema; },
                 "invalid or unsupported schema accepted");
  }
  reject_named([](Fixture& f) { f.plan["schema_version"] = 1; },
               "named output list accepted as schema 1");
}

void test_v1_wrapper_rejects_schema_2() {
  const auto fixture = named_output_fixture();
  try {
    static_cast<void>(candidate::project_model_plan_v1(
        fixture.plan, fixture.resident, {}, 2, 128));
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("v1 wrapper accepted schema 2");
}

void test_dense_projection_preserves_order_state_and_physical_offsets() {
  const auto fixture = dense_fixture();
  const auto result = candidate::project_model_plan_v1(
      fixture.plan, fixture.resident, {}, 2, 128);
  require(result.max_sessions == 2 && result.max_positions == 128 &&
              result.target_sm == "sm_90", "runtime limits or target changed");
  require(result.buffers.size() == 6 && result.nodes.size() == 2 &&
              result.buffers[1].storage == candidate::BufferStorage::session_state,
          "dense Plan lost its session-state or cardinality");
  require(result.nodes[0].node_id == "prepare" && result.nodes[1].node_id == "finish" &&
              result.nodes[1].dependencies == std::vector<std::size_t>{0} &&
              result.nodes[1].mutable_state == std::vector<std::size_t>{1},
          "node order, dependency or mutable-state binding changed");
  require(result.resident_operands[0].view_id == "gamma" &&
              result.resident_operands[0].offset == 64 &&
              result.resident_operands[1].offset == 16 &&
              result.nodes[0].resident_operands == std::vector<std::size_t>{1},
          "Resident Plan order was confused with index physical order");
  require(result.output_buffers == std::vector<std::size_t>({3, 4, 5}) &&
          result.routed_domains.empty(), "output roles or empty pool changed");
}

Fixture routed_fixture() {
  auto fixture = dense_fixture();
  auto& plan = fixture.plan;
  auto& buffers = plan["buffers"];
  buffers[1]["live_through"] = 5;
  buffers[2]["live_through"] = 2;
  for (const auto index : {3, 4, 5}) {
    buffers[index]["live_from"] = 5;
    buffers[index]["live_through"] = 6;
  }
  buffers.push_back(buffer("ids-A", "scratch", "int32", 4, {1, 2}, {2, 1}, 8, 1, 2));
  buffers.push_back(buffer("weights-A", "scratch", "fp32", 4, {1, 2}, {2, 1}, 8, 1, 2));
  buffers.push_back(buffer("middle", "scratch", "bf16", 2, {1, 3}, {3, 1}, 6, 2, 4));
  buffers.push_back(buffer("ids-B", "scratch", "int32", 4, {1, 1}, {1, 1}, 4, 3, 4));
  buffers.push_back(buffer("weights-B", "scratch", "fp32", 4, {1, 1}, {1, 1}, 4, 3, 4));
  buffers.push_back(buffer("last", "scratch", "bf16", 2, {1, 3}, {3, 1}, 6, 4, 5));
  auto prepare = plan["nodes"][0];
  auto finish = plan["nodes"][1];
  finish["dependencies"] = {"expert-B"};
  finish["inputs"] = {"last"};
  plan["nodes"] = {
      prepare,
      node("router-A", "router", "fixture.router", {"prepare"}, {"hidden"},
           {"ids-A", "weights-A"}),
      node("expert-A", "routed-expert", "fixture.expert.A", {"router-A", "prepare"},
           {"hidden", "weights-A", "ids-A"}, {"middle"}),
      node("router-B", "router", "fixture.router", {"expert-A"}, {"middle"},
           {"ids-B", "weights-B"}),
      node("expert-B", "routed-expert", "fixture.expert.B", {"router-B"},
           {"middle", "ids-B", "weights-B"}, {"last"}), finish};
  const auto domain = [](const char* id, const char* router, const char* expert,
                         const char* ids, const char* weights, const char* kernel,
                         const char* quantization, const std::size_t layer,
                         const std::size_t start, const std::size_t count,
                         const std::size_t top_k) {
    return Json{{"domain_id", id}, {"layer_id", layer}, {"router_node_id", router},
                {"expert_node_id", expert}, {"route_ids_buffer", ids},
                {"route_weights_buffer", weights}, {"expert_id_start", start},
                {"expert_count", count}, {"top_k", top_k},
                {"expert_kernel_id", kernel}, {"expert_kernel_plugin_abi", 1},
                {"quantization_id", quantization}};
  };
  plan["routed_domains"] = {
      domain("route-A", "router-A", "expert-A", "ids-A", "weights-A",
             "fixture.expert.A", "opaque.A", 7, 4, 3, 2),
      domain("route-B", "router-B", "expert-B", "ids-B", "weights-B",
             "fixture.expert.B", "opaque.B", 19, 0, 2, 1)};
  return fixture;
}

void test_routed_projection_uses_caller_pool_order_and_preserves_references() {
  const auto fixture = routed_fixture();
  const std::array<candidate::ExpertPoolKey, 2> pools{{
      {"fixture.expert.B", "opaque.B"}, {"fixture.expert.A", "opaque.A"}}};
  const auto result = candidate::project_model_plan_v1(
      fixture.plan, fixture.resident, pools, 1, 64);
  require(result.nodes.size() == 6 && result.routed_domains.size() == 2,
          "routed projection assumed a fixed Bridge cardinality");
  require(result.nodes[2].dependencies == std::vector<std::size_t>({1, 0}) &&
              result.nodes[2].inputs == std::vector<std::size_t>({2, 7, 6}),
          "routed projection sorted references instead of preserving order");
  const auto& first = result.routed_domains[0];
  const auto& second = result.routed_domains[1];
  require(first.domain_id == "route-A" && first.expert_pool == 1 &&
              first.layer_id == 7 && first.expert_id_start == 4 &&
              first.expert_count == 3 && first.top_k == 2 &&
              first.router_node == 1 && first.expert_node == 2 &&
              first.route_ids_buffer == 6 && first.route_weights_buffer == 7 &&
              second.expert_pool == 0 && second.layer_id == 19,
          "opaque pool or routed-domain bindings changed");
}

void expect_rejected(const Fixture& fixture, const char* message,
                     const std::span<const candidate::ExpertPoolKey> pools = {},
                     const std::size_t sessions = 2,
                     const std::uint64_t positions = 128) {
  try {
    static_cast<void>(candidate::project_model_plan_v1(
        fixture.plan, fixture.resident, pools, sessions, positions));
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(message);
}

template <class Mutation>
void reject_dense(Mutation mutation, const char* message) {
  auto fixture = dense_fixture();
  mutation(fixture);
  expect_rejected(fixture, message);
}

void test_projection_does_not_discard_unvalidated_identity_abi_or_limits() {
  reject_dense([](Fixture& f) { f.plan["schema_version"] = true; }, "boolean schema accepted");
  reject_dense([](Fixture& f) { f.plan["schema_version"] = 1.0; }, "float schema accepted");
  reject_dense([](Fixture& f) { f.plan["plan_kind"] = "fixture-other"; }, "wrong Plan kind accepted");
  reject_dense([](Fixture& f) { f.plan["identity"]["kernel_plugin_abi"] = 2; }, "identity ABI discarded");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["kernel_plugin_abi"] = 2; }, "node ABI discarded");
  reject_dense([](Fixture& f) { f.plan["identity"]["graph_sha256"] = "bad"; }, "identity hash discarded");
  reject_dense([](Fixture& f) { f.plan["identity"]["target_sm"] = "sm_invalid"; }, "invalid target accepted");
  reject_dense([](Fixture& f) { f.plan["identity"]["model_id"] = ""; }, "empty identity accepted");
  reject_dense([](Fixture& f) { f.resident["identity"]["revision"] = "different"; }, "Resident identity mismatch discarded");
  reject_dense([](Fixture& f) { f.plan["limits"]["vocab_size"] = 0; }, "invalid vocabulary discarded");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["initialization"] = "caller"; }, "session initialization discarded");
  reject_dense([](Fixture& f) { f.plan["buffers"][0]["initialization"] = "zero"; }, "input initialization discarded");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["operation_id"] = std::string("bad\0id", 6); }, "NUL operation accepted");
  for (const auto* path : {"", "/identity", "/limits", "/buffers/0",
                           "/resident_operands/0", "/nodes/0", "/outputs"}) {
    reject_dense([&](Fixture& f) { f.plan[Json::json_pointer(path)]["unknown"] = 1; },
                 "unknown Plan field discarded");
  }
  for (const auto* path : {"", "/identity", "/views/0"}) {
    reject_dense([&](Fixture& f) { f.resident[Json::json_pointer(path)]["unknown"] = 1; },
                 "unknown Resident field discarded");
  }
  reject_dense([](Fixture& f) { f.plan["nodes"][0].erase("inputs"); }, "missing Plan field accepted");
  const auto fixture = dense_fixture();
  expect_rejected(fixture, "zero sessions accepted", {}, 0, 128);
  expect_rejected(fixture, "sessions exceeded compiled limit", {}, 4, 128);
  expect_rejected(fixture, "zero positions accepted", {}, 1, 0);
  expect_rejected(fixture, "positions exceeded compiled limit", {}, 1, 257);
}

void test_serialized_tensor_and_resident_range_admission() {
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["element_bytes"] = 1; }, "dtype element width mismatch accepted");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["bytes"] = 8; }, "shape byte mismatch accepted");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["shape"] = {std::numeric_limits<std::int64_t>::max(), 3}; }, "tensor byte product overflow accepted");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["dtype"] = "unknown"; }, "unknown dtype accepted");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["dtype"] = "nvfp4_packed"; }, "unspecified packed element-byte encoding accepted");
  for (const auto& value : {Json::array(), Json{1, 1, 1, 1, 1}, Json{1, 0},
                            Json{1, -1}, Json{1, true}, Json{1, 3.0},
                            Json{std::uint64_t{1} << 63}}) {
    reject_dense([&](Fixture& f) { f.plan["buffers"][1]["shape"] = value; },
                 "invalid tensor shape accepted");
  }
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["element_strides"] = {1}; }, "stride rank mismatch accepted");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["element_strides"] = {3, 0}; }, "zero stride accepted");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["element_strides"] = {3, 2}; }, "strided physical span exceeded bytes");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["alignment"] = 3; }, "non-power-of-two buffer alignment accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["workspace_alignment"] = 0; }, "zero workspace alignment accepted");
  reject_dense([](Fixture& f) { f.resident["views"][0]["offset"] = 17; }, "misaligned Resident offset accepted");
  reject_dense([](Fixture& f) { f.resident["views"][1]["offset"] = 94; }, "Resident range exceeded pack");
  reject_dense([](Fixture& f) { f.resident["views"][1]["offset"] = 18; }, "Resident ranges overlap");
  reject_dense([](Fixture& f) { std::swap(f.resident["views"][0], f.resident["views"][1]); }, "Resident physical order repaired silently");
  reject_dense([](Fixture& f) { f.resident["views"][1]["offset"] = std::numeric_limits<std::uint64_t>::max(); }, "Resident range overflow accepted");
  reject_dense([](Fixture& f) { f.resident["views"][0]["alignment"] = 32; }, "view alignment exceeded pack alignment");
  reject_dense([](Fixture& f) { f.resident["alignment"] = 3; }, "invalid pack alignment accepted");
  reject_dense([](Fixture& f) { f.resident["data_bytes"] = 13; }, "pack byte accounting mismatch accepted");
  reject_dense([](Fixture& f) { f.resident["data_bytes"] = std::numeric_limits<std::uint64_t>::max(); f.resident["padding_bytes"] = 1; }, "pack total overflow accepted");
  reject_dense([](Fixture& f) { f.resident["data_bytes"] = 10; f.resident["padding_bytes"] = 86; }, "view data total mismatch accepted");
  reject_dense([](Fixture& f) { f.resident["views"].erase(0); f.resident["data_bytes"] = 6; f.resident["padding_bytes"] = 90; }, "missing Resident view accepted");
  reject_dense([](Fixture& f) { f.plan["resident_operands"].erase(0); f.plan["nodes"][1]["resident_views"] = Json::array(); }, "extra Resident view accepted");
  reject_dense([](Fixture& f) { f.resident["views"][1]["dtype"] = "fp16"; }, "Plan/Resident dtype mismatch accepted");
  reject_dense([](Fixture& f) { f.resident["views"][0]["shape"] = {3, 1}; f.resident["views"][0]["element_strides"] = {1, 1}; }, "Plan/Resident shape mismatch accepted");
  reject_dense([](Fixture& f) { f.resident["views"][0]["sha256"] = "bad"; }, "malformed view digest discarded");
  reject_dense([](Fixture& f) { f.resident["pack_relative_path"] = "../resident.pack"; }, "unsafe portable pack path accepted");
}

void test_reference_and_opaque_pool_closure() {
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["dependencies"] = {"prepare", "prepare"}; }, "duplicate dependency accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["inputs"] = {"hidden", "hidden"}; }, "duplicate input accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["outputs"] = {"final", "final"}; }, "duplicate output accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["mutable_state"] = {"cache", "cache"}; }, "duplicate state reference accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["resident_views"] = {"weight", "weight"}; }, "duplicate Resident reference accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["inputs"] = {"missing"}; }, "unknown input accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["dependencies"] = {"missing"}; }, "unknown dependency accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["resident_views"] = {"missing"}; }, "unknown Resident reference accepted");
  reject_dense([](Fixture& f) { f.plan["outputs"]["logits_buffer"] = "final"; }, "duplicate public output accepted");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["buffer_id"] = "tokens"; }, "duplicate buffer ID accepted");
  reject_dense([](Fixture& f) { f.plan["resident_operands"][1]["view_id"] = "gamma"; }, "duplicate operand ID accepted");
  reject_dense([](Fixture& f) { f.resident["views"][1]["view_id"] = "weight"; }, "duplicate index view ID accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["node_id"] = "prepare"; }, "duplicate node ID accepted");
  reject_dense([](Fixture& f) { f.plan["routed_domains"] = Json::object(); }, "non-array domains accepted");
  const std::array<candidate::ExpertPoolKey, 2> pools{{
      {"fixture.expert.A", "opaque.A"}, {"fixture.expert.B", "opaque.B"}}};
  auto fixture = routed_fixture();
  expect_rejected(fixture, "missing Expert pool accepted", std::span(pools).first(1));
  const std::array<candidate::ExpertPoolKey, 3> extra{{
      pools[0], pools[1], {"fixture.extra", "opaque.extra"}}};
  expect_rejected(fixture, "unused Expert pool accepted", extra);
  const std::array<candidate::ExpertPoolKey, 3> duplicate{{pools[0], pools[1], pools[0]}};
  expect_rejected(fixture, "duplicate Expert pool accepted", duplicate);
  fixture.plan["routed_domains"][0]["expert_kernel_plugin_abi"] = true;
  expect_rejected(fixture, "domain ABI type discarded", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][1]["domain_id"] = "route-A";
  expect_rejected(fixture, "duplicate domain ID accepted", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][0]["layer_id"] = std::uint64_t{1} << 32;
  expect_rejected(fixture, "domain integer narrowed silently", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][0]["unknown"] = 1;
  expect_rejected(fixture, "unknown domain field discarded", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][0]["quantization_id"] = "wrong-opaque-id";
  expect_rejected(fixture, "unknown opaque pair guessed", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][0]["expert_id_start"] = std::numeric_limits<std::uint32_t>::max();
  expect_rejected(fixture, "Expert domain range overflow accepted", pools);
}

// Expert-parallel ownership: optional owned subset of a domain (both fields or
// neither, inside the domain); absent means the whole domain.
void test_owned_expert_ranges() {
  const std::array<candidate::ExpertPoolKey, 2> pools{{
      {"fixture.expert.A", "opaque.A"}, {"fixture.expert.B", "opaque.B"}}};
  auto fixture = routed_fixture();
  auto result = candidate::project_model_plan_v1(fixture.plan, fixture.resident, pools, 1, 64);
  require(result.routed_domains[0].owned_expert_start == 4 &&
              result.routed_domains[0].owned_expert_count == 3 &&
              result.routed_domains[0].fixed_rows == 0,
          "an undeclared owned range differs from the whole domain");
  // Fixed routed rows (routed_domains[].rows): the route buffers' rows, or nothing.
  fixture.plan["routed_domains"][0]["rows"] = 1;
  result = candidate::project_model_plan_v1(fixture.plan, fixture.resident, pools, 1, 64);
  require(result.routed_domains[0].fixed_rows == 1 && result.routed_domains[1].fixed_rows == 0,
          "fixed routed rows were not projected");
  fixture.plan["routed_domains"][0]["rows"] = 2;
  expect_rejected(fixture, "fixed rows differing from the route buffers accepted", pools);
  fixture.plan["routed_domains"][0]["rows"] = 0;
  expect_rejected(fixture, "zero fixed rows accepted", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][0]["owned_expert_start"] = 5;
  fixture.plan["routed_domains"][0]["owned_expert_count"] = 2;
  result = candidate::project_model_plan_v1(fixture.plan, fixture.resident, pools, 1, 64);
  require(result.routed_domains[0].expert_id_start == 4 &&
              result.routed_domains[0].expert_count == 3 &&
              result.routed_domains[0].owned_expert_start == 5 &&
              result.routed_domains[0].owned_expert_count == 2,
          "declared owned range was not preserved");
  fixture = routed_fixture();
  fixture.plan["routed_domains"][0]["owned_expert_start"] = 5;
  expect_rejected(fixture, "owned start without owned count accepted", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][0]["owned_expert_start"] = 3;
  fixture.plan["routed_domains"][0]["owned_expert_count"] = 2;
  expect_rejected(fixture, "owned range below the domain accepted", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][0]["owned_expert_start"] = 5;
  fixture.plan["routed_domains"][0]["owned_expert_count"] = 3;
  expect_rejected(fixture, "owned range beyond the domain accepted", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][0]["owned_expert_start"] = 4;
  fixture.plan["routed_domains"][0]["owned_expert_count"] = 0;
  expect_rejected(fixture, "empty owned range accepted", pools);
}

void test_portable_plan_dataflow_and_exact_liveness_are_not_weakened() {
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["outputs"].push_back("final"); }, "multiple producers accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["outputs"] = Json::array(); }, "missing producer accepted");
  reject_dense([](Fixture& f) {
    std::swap(f.plan["nodes"][0], f.plan["nodes"][1]);
    f.plan["nodes"][0]["dependencies"] = Json::array();
    f.plan["buffers"][0]["live_through"] = 1;
    f.plan["buffers"][2]["live_from"] = 1;
    for (const auto index : {3, 4, 5}) f.plan["buffers"][index]["live_from"] = 0;
  }, "use before definition accepted");
  reject_dense([](Fixture& f) { f.plan["buffers"][2]["live_from"] = 1; }, "inexact live_from accepted");
  reject_dense([](Fixture& f) { f.plan["buffers"][1]["live_through"] = 0; }, "inexact live_through accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["dependencies"] = Json::array(); }, "missing producer dependency closure accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["dependencies"] = {"finish"}; }, "forward dependency or cycle accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["inputs"].push_back("cache"); }, "aliased input/state roles accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["mutable_state"] = {"final"}; }, "mutation of non-session buffer accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["outputs"].push_back("tokens"); }, "caller input overwrite accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][0]["resident_views"] = Json::array(); }, "unreferenced Resident operand accepted");
  reject_dense([](Fixture& f) {
    f.plan["buffers"].push_back(buffer("unused", "input", "int32", 4, {1}, {1}, 4, 0, 0));
  }, "unconsumed logical buffer accepted");
  reject_dense([](Fixture& f) { f.plan["outputs"]["logits_buffer"] = "hidden"; }, "non-output public view accepted");
  reject_dense([](Fixture& f) { f.plan["nodes"][1]["node_kind"] = "router"; }, "Router without domain accepted");

  const std::array<candidate::ExpertPoolKey, 2> pools{{
      {"fixture.expert.A", "opaque.A"}, {"fixture.expert.B", "opaque.B"}}};
  auto fixture = routed_fixture();
  fixture.plan["buffers"][6]["dtype"] = "fp32";
  expect_rejected(fixture, "non-int32 route IDs accepted", pools);
  fixture = routed_fixture();
  fixture.plan["buffers"][7]["dtype"] = "int32";
  expect_rejected(fixture, "non-fp32 route weights accepted", pools);
  fixture = routed_fixture();
  fixture.plan["buffers"][6]["element_strides"] = {1, 1};
  expect_rejected(fixture, "non-dense routed ABI accepted", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][1]["router_node_id"] = "router-A";
  expect_rejected(fixture, "Router reused by two domains", pools);
  fixture = routed_fixture();
  fixture.plan["nodes"][2]["dependencies"] = {"prepare"};
  expect_rejected(fixture, "routed data edge omitted", pools);
  fixture = routed_fixture();
  fixture.plan["routed_domains"][1]["layer_id"] = 7;
  fixture.plan["routed_domains"][1]["expert_id_start"] = 5;
  expect_rejected(fixture, "same-layer Expert domain overlap accepted", pools);
}
// Shared operands: a Plan operand another Package's bytes serve (the DSpark
// drafter's target embedding/head quarters). It leaves the Resident closure
// only when a binding of the same id and descriptor is given; everything else
// about the closure stays exact.
void test_shared_operands_leave_the_resident_closure() {
  static const std::array<std::byte, 6> foreign{};
  const auto owner = std::make_shared<int>(0);
  const auto binding = [&](const char* id, std::size_t bytes = 6, const char* type = "bf16",
                           std::int64_t extent = 3) {
    candidate::SharedOperandBinding value{id, foreign.data(), bytes,
                                          std::string_view(type) == "bf16" ? mirage::ScalarType::bf16
                                                                           : mirage::ScalarType::fp32,
                                          1, {extent, 0, 0, 0}, {1, 0, 0, 0}, owner};
    return value;
  };
  // The index without gamma: pack bytes unchanged, data bytes 6.
  const auto lender = [] {
    auto fixture = named_output_fixture();
    fixture.resident["views"].erase(1);
    fixture.resident["data_bytes"] = 6;
    fixture.resident["padding_bytes"] = 90;
    return fixture;
  };
  const auto project = [](const Fixture& fixture, std::span<const candidate::SharedOperandBinding> shared) {
    return candidate::project_model_plan(fixture.plan, fixture.resident, {}, 2, 128, shared);
  };
  {
    const std::array bindings{binding("gamma")};
    const auto result = project(lender(), bindings);
    require(result.resident_operands.size() == 2 && result.resident_operands[0].view_id == "gamma" &&
                result.resident_operands[0].shared && result.resident_operands[0].offset == 0 &&
                result.resident_operands[0].bytes == 6 &&
                result.resident_operands[0].dtype == mirage::ScalarType::bf16 &&
                result.resident_operands[0].shape[0] == 3 && !result.resident_operands[1].shared &&
                result.resident_operands[1].offset == 16,
            "shared operand projection differs");
  }
  const auto rejects = [&](const Fixture& fixture, std::span<const candidate::SharedOperandBinding> shared,
                           const char* message) {
    try {
      static_cast<void>(project(fixture, shared));
    } catch (const std::exception&) {
      return;
    }
    throw std::runtime_error(message);
  };
  rejects(lender(), {}, "operand without Resident view or binding accepted");
  {
    const std::array bindings{binding("gamma")};
    rejects(named_output_fixture(), bindings, "binding of a Resident view accepted");
  }
  {
    const std::array bindings{binding("gamma", 8)};
    rejects(lender(), bindings, "shared operand byte mismatch accepted");
  }
  {
    const std::array bindings{binding("gamma", 6, "fp32")};
    rejects(lender(), bindings, "shared operand dtype mismatch accepted");
  }
  {
    const std::array bindings{binding("gamma", 6, "bf16", 2)};
    rejects(lender(), bindings, "shared operand shape mismatch accepted");
  }
  {
    const std::array bindings{binding("gamma"), binding("stranger")};
    rejects(lender(), bindings, "binding unused by the Plan accepted");
  }
  {
    const std::array bindings{binding("gamma"), binding("gamma")};
    rejects(lender(), bindings, "duplicate binding accepted");
  }
  {
    auto incomplete = binding("gamma");
    incomplete.device = nullptr;
    const std::array bindings{incomplete};
    rejects(lender(), bindings, "null binding pointer accepted");
  }
  {
    auto incomplete = binding("gamma");
    incomplete.owner.reset();
    const std::array bindings{incomplete};
    rejects(lender(), bindings, "unowned binding accepted");
  }
  {
    // The node closure over shared operands is unchanged: an unused Plan operand
    // (bound or not) is still rejected.
    auto fixture = lender();
    fixture.plan["nodes"][1]["resident_views"] = Json::array();
    const std::array bindings{binding("gamma")};
    rejects(fixture, bindings, "unused shared Plan operand accepted");
  }
}
}  // namespace

int main() {
  try {
    test_shared_operands_leave_the_resident_closure();
    test_named_outputs_preserve_list_order_and_graph();
    test_named_outputs_accept_a_single_produced_output();
    test_named_output_validation();
    test_schema_dispatch_preserves_v1_outputs();
    test_v1_wrapper_rejects_schema_2();
    test_dense_projection_preserves_order_state_and_physical_offsets();
    test_routed_projection_uses_caller_pool_order_and_preserves_references();
    test_projection_does_not_discard_unvalidated_identity_abi_or_limits();
    test_serialized_tensor_and_resident_range_admission();
    test_reference_and_opaque_pool_closure();
    test_owned_expert_ranges();
    test_portable_plan_dataflow_and_exact_liveness_are_not_weakened();
    std::cout << "Model Package Plan projection tests passed (not activation)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
