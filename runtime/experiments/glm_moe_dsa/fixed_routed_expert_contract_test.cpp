#include "fixed_routed_expert_contract.hpp"

#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using Json = nlohmann::json;
using mirage::experiments::glm_moe_dsa::EvidenceGate;
using mirage::experiments::glm_moe_dsa::FixedDescriptorBundle;
using mirage::experiments::glm_moe_dsa::HarnessContractError;
using mirage::experiments::glm_moe_dsa::PackageSelection;
using mirage::experiments::glm_moe_dsa::SelectionRequest;
using mirage::experiments::glm_moe_dsa::validate_and_select_package;
using mirage::experiments::glm_moe_dsa::make_fixed_input;
using mirage::experiments::glm_moe_dsa::verify_pack_integrity;

constexpr std::uint64_t kBlockBytes = 38'043'648;
constexpr std::uint64_t kAlignment = 4'096;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Callable>
void require_contract_error(Callable&& callable, const std::string& message) {
  try {
    callable();
  } catch (const HarnessContractError&) {
    return;
  }
  throw std::runtime_error(message);
}

Json view(const char* role, const char* dtype, std::uint64_t offset,
          std::uint64_t bytes, std::array<std::int64_t, 2> shape,
          std::array<std::int64_t, 2> strides) {
  return Json{{"role", role},
              {"block_offset", offset},
              {"length", bytes},
              {"dtype", dtype},
              {"shape", shape},
              {"element_strides", strides},
              {"sha256", std::string(64, 'a')},
              {"sources", Json::array({Json{{"name", "source"}}})}};
}

Json block(std::uint32_t expert_id, std::uint64_t offset) {
  return Json{
      {"layer_id", 3},
      {"expert_id", expert_id},
      {"owner", "fixture"},
      {"pack_offset", offset},
      {"useful_bytes", kBlockBytes},
      {"stored_bytes", kBlockBytes},
      {"padding_bytes", 0},
      {"sha256", std::string(64, static_cast<char>('0' + expert_id))},
      {"tensors",
       Json::array(
           {view("w13_weight", "F8_E4M3", 0, 25'165'824,
                 {4'096, 6'144}, {6'144, 1}),
            view("w13_weight_scale_inv", "I32", 25'165'824, 196'608,
                 {4'096, 12}, {1, 4'096}),
            view("w2_weight", "F8_E4M3", 25'362'432, 12'582'912,
                 {6'144, 2'048}, {2'048, 1}),
            view("w2_weight_scale_inv", "I32", 37'945'344, 98'304,
                 {6'144, 4}, {1, 6'144})})}};
}

Json package(std::size_t blocks) {
  Json result{
      {"schema_version", 1},
      {"package_kind", "mirage-expert-execution-package"},
      {"scope", "routed-experts"},
      {"compiler_id", "mirage-glm-moe-dsa-fp8-deepgemm-compiler-v1"},
      {"model_id", "zai-org/GLM-5.3"},
      {"revision", "187fb9fff6319062325ff825627ef6db084d9bc6"},
      {"source_layout_sha256",
       "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb"},
      {"source_manifest_sha256", std::string(64, 'c')},
      {"config_sha256",
       "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"},
      {"owner", "fixture"},
      {"target_sm", "sm_121"},
      {"kernel_id", "glm_moe_dsa.fp8_routed_expert.v1"},
      {"kernel_plugin_abi", 1},
      {"quantization_id", "glm-moe-dsa-fp8-block128-e8m0-v1"},
      {"quantization", Json{{"method", "fp8"}}},
      {"workspace",
       Json{{"max_tokens", 1},
            {"layout_id", "deepgemm-dynamic-fp8-group128-v1"},
            {"bytes_per_token", 20'480}}},
      {"alignment", kAlignment},
      {"pack_gap_bytes", 0},
      {"arena_slot_bytes", kBlockBytes},
      {"data_bytes", kBlockBytes * blocks},
      {"padding_bytes", 0},
      {"pack_bytes", kBlockBytes * blocks},
      {"pack_sha256", std::string(64, 'd')},
      {"blocks", Json::array()}};
  for (std::uint32_t expert = 0; expert < blocks; ++expert) {
    result["blocks"].push_back(block(expert, kBlockBytes * expert));
  }
  return result;
}

SelectionRequest strong_request() {
  return SelectionRequest{3, {0, 1, 2, 3, 4, 5, 6, 7}, std::nullopt};
}

void test_formal_descriptor_contract() {
  const FixedDescriptorBundle descriptors(3);
  const char* reason = nullptr;
  require(
      mirage::plugins::glm_moe_dsa::RoutedExpertPluginV1::validate_package(
          &descriptors.package(), &reason),
      reason == nullptr ? "formal Package descriptor rejected" : reason);
  require(mirage::plugins::glm_moe_dsa::RoutedExpertPluginV1::validate_node(
              &descriptors.node(), &descriptors.domain(), &reason),
          reason == nullptr ? "formal routed node descriptor rejected" : reason);
}

void test_bounded_eight_distinct_selection() {
  const auto selected = validate_and_select_package(
      package(8), "/package", std::string(64, 'e'), 8 * kBlockBytes,
      strong_request());
  require(selected.gate == EvidenceGate::bounded_eight_distinct_experts,
          "eight distinct Blocks did not produce the strong bounded gate");
  require(selected.distinct_block_count == 8,
          "strong bounded gate did not retain eight Blocks");
  for (std::size_t route = 0; route < selected.routes.size(); ++route) {
    require(selected.routes[route].route_expert_id == route,
            "route order changed");
    require(selected.routes[route].source_expert_id == route,
            "strong route was aliased");
    require(selected.routes[route].unique_block_index == route,
            "strong Block order changed");
  }
}

void test_single_block_alias_is_explicitly_weak() {
  auto request = strong_request();
  request.weak_alias_source_expert = 0;
  const auto selected = validate_and_select_package(
      package(1), "/package", std::string(64, 'e'), kBlockBytes, request);
  require(selected.gate == EvidenceGate::weak_single_block_alias,
          "single-Block alias was not labeled weak");
  require(selected.distinct_block_count == 1,
          "weak gate reported more than one physical Block");
  for (const auto& route : selected.routes) {
    require(route.source_expert_id == 0 && route.unique_block_index == 0,
            "weak gate did not alias all routes to the declared source");
  }
}

void test_false_strong_claims_are_rejected() {
  require_contract_error(
      [&] {
        static_cast<void>(validate_and_select_package(
            package(1), "/package", std::string(64, 'e'), kBlockBytes,
            strong_request()));
      },
      "one Block was accepted as an eight-Block gate");

  auto old_model = package(8);
  old_model["model_id"] = "zai-org/GLM-5.3-Flash";
  require_contract_error(
      [&] {
        static_cast<void>(validate_and_select_package(
            old_model, "/package", std::string(64, 'e'), 8 * kBlockBytes,
            strong_request()));
      },
      "old Flash package was accepted");

  auto wrong_stride = package(8);
  wrong_stride["blocks"][0]["tensors"][1]["element_strides"] = {12, 1};
  require_contract_error(
      [&] {
        static_cast<void>(validate_and_select_package(
            wrong_stride, "/package", std::string(64, 'e'), 8 * kBlockBytes,
            strong_request()));
      },
      "wrong physical scale stride was accepted");

  auto duplicate = strong_request();
  duplicate.route_expert_ids[7] = 0;
  require_contract_error(
      [&] {
        static_cast<void>(validate_and_select_package(
            package(8), "/package", std::string(64, 'e'), 8 * kBlockBytes,
            duplicate));
      },
      "duplicate route ID within one token was accepted");
}

void test_fixed_input_is_byte_stable() {
  static_assert(std::endian::native == std::endian::little);
  const auto first = make_fixed_input(strong_request());
  const auto second = make_fixed_input(strong_request());
  require(first.hidden_bf16 == second.hidden_bf16,
          "fixed hidden generator is not deterministic");
  require(first.hidden_sha256 == second.hidden_sha256 &&
              first.route_ids_sha256 == second.route_ids_sha256 &&
              first.route_weights_sha256 == second.route_weights_sha256,
          "fixed input identities are not deterministic");
  require(first.hidden_sha256 ==
              "7ed931f082f900d554d69bfc4e296729e16af9a68b65d3f3f519bea92cb109aa" &&
              first.route_ids_sha256 ==
                  "ff1f6ee5d67458cfac950f62e93042e21fcb867e2234dcc8721801231064ad40" &&
              first.route_weights_sha256 ==
                  "581a97dad2b12cd494aba9dd4309a88770bd462d43ae930bbcaa3b809560d2b2",
          "fixed input identities differ from the cross-language fixture");
  require(first.route_ids == std::array<std::int32_t, 8>{0, 1, 2, 3, 4, 5, 6, 7},
          "fixed route IDs differ");
  require(first.route_weights ==
              std::array<float, 8>{0.25F, 0.1875F, 0.15625F, 0.125F,
                                   0.09375F, 0.078125F, 0.0625F, 0.046875F},
          "fixed route weights differ");
  float total = 0.0F;
  for (const auto weight : first.route_weights) total += weight;
  require(total == 1.0F, "fixed binary route weights do not sum exactly to one");
  require(first.hidden_bf16.front() != first.hidden_bf16.back(),
          "fixed hidden fixture collapsed to a constant");
}

void test_pack_integrity_is_checked_before_cuda() {
  const auto directory = std::filesystem::temp_directory_path() /
                         "mirage-fixed-routed-contract-test";
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  const auto path = directory / "experts.pack";
  {
    std::ofstream stream(path, std::ios::binary);
    stream << "abc";
  }
  auto selection = PackageSelection{};
  selection.pack_path = path;
  selection.pack_bytes = 3;
  selection.pack_sha256 =
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
  verify_pack_integrity(selection);
  selection.pack_sha256 = std::string(64, '0');
  require_contract_error(
      [&] { verify_pack_integrity(selection); },
      "corrupt package data identity was accepted");
  std::filesystem::remove_all(directory);
}

}  // namespace

int main() {
  try {
    test_formal_descriptor_contract();
    test_bounded_eight_distinct_selection();
    test_single_block_alias_is_explicitly_weak();
    test_false_strong_claims_are_rejected();
    test_fixed_input_is_byte_stable();
    test_pack_integrity_is_checked_before_cuda();
    std::cout << "fixed routed Expert contract tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "fixed routed Expert contract test: " << error.what() << '\n';
    return 1;
  }
}
