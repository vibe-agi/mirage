#include "mirage/backends/deepgemm_aot/routed/routed_receipt.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <sys/stat.h>

#include <nlohmann/json.hpp>

namespace {

using Json = nlohmann::json;
using mirage::backends::deepgemm_aot::routed::RoutedReceiptError;
using mirage::backends::deepgemm_aot::routed::compute_routed_launch_recipe_sha256;
using mirage::backends::deepgemm_aot::routed::load_and_validate_routed_receipt;
using mirage::backends::deepgemm_aot::routed::load_and_validate_routed_execution_receipt;

constexpr std::array<std::pair<std::string_view, std::string_view>, 16>
    kArtifacts{{
        {"glue_source", "routed_m1_glue.cu"},
        {"glue_cubin", "routed_m1_glue.cubin"},
        {"input_bf16", "input.bf16.raw"},
        {"route_ids_i32", "route-ids.i32.raw"},
        {"route_weights_f32", "route-weights.f32.raw"},
        {"expected_input_fp8", "expected-input.fp8.raw"},
        {"expected_input_scale_i32", "expected-input-scale.i32.raw"},
        {"expected_gate_up_bf16", "expected-gate-up.bf16.raw"},
        {"expected_activation_fp8", "expected-activation.fp8.raw"},
        {"expected_activation_scale_i32", "expected-activation-scale.i32.raw"},
        {"expected_route_outputs_bf16", "expected-route-outputs.bf16.raw"},
        {"expected_output_bf16", "expected-output.bf16.raw"},
        {"build_log", "build.log"},
        {"vllm_license", "LICENSE.vLLM"},
        {"deepgemm_license", "LICENSE.DeepGEMM"},
        {"cutlass_license", "LICENSE.CUTLASS"},
    }};

std::size_t fixed_artifact_bytes(const std::string_view role) {
  constexpr std::array<std::pair<std::string_view, std::size_t>, 10> sizes{{
      {"input_bf16", 12'288},
      {"route_ids_i32", 32},
      {"route_weights_f32", 32},
      {"expected_input_fp8", 6'144},
      {"expected_input_scale_i32", 192},
      {"expected_gate_up_bf16", 8'192},
      {"expected_activation_fp8", 2'048},
      {"expected_activation_scale_i32", 64},
      {"expected_route_outputs_bf16", 98'304},
      {"expected_output_bf16", 12'288},
  }};
  const auto match = std::find_if(
      sizes.begin(), sizes.end(),
      [role](const auto& entry) { return entry.first == role; });
  return match == sizes.end() ? 0 : match->second;
}

struct TemporaryDirectory final {
  std::filesystem::path path;

  TemporaryDirectory() {
    const auto base = std::filesystem::temp_directory_path();
    for (int attempt = 0; attempt < 100; ++attempt) {
      path = base / ("mirage-routed-receipt-test-" +
                     std::to_string(std::rand()) + "-" +
                     std::to_string(attempt));
      std::error_code error;
      if (std::filesystem::create_directory(path, error)) return;
    }
    throw std::runtime_error("cannot create routed receipt fixture");
  }

  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

void write_bytes(const std::filesystem::path& path,
                 const std::string_view value) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream.write(value.data(), static_cast<std::streamsize>(value.size()))) {
    throw std::runtime_error("cannot write routed receipt fixture");
  }
}

std::string digest(const std::string_view value) {
  return mirage::detail::sha256_hex(std::string(value));
}

Json artifact(const std::filesystem::path& root, const std::string_view role,
              const std::string_view file) {
  const auto fixed_bytes = fixed_artifact_bytes(role);
  const auto payload = fixed_bytes == 0
                           ? std::string(role) + "-fixture"
                           : std::string(fixed_bytes, role.front());
  write_bytes(root / file, payload);
  return Json{{"role", role},
              {"file", file},
              {"bytes", payload.size()},
              {"sha256", digest(payload)}};
}

Json kernel(const std::string_view role, const std::string_view symbol,
            Json grid, Json block) {
  return Json{{"role", role},
              {"symbol", symbol},
              {"grid", std::move(grid)},
              {"block", std::move(block)},
              {"dynamic_smem_bytes", 0}};
}

Json valid_receipt(const std::filesystem::path& root) {
  std::filesystem::create_directory(root / "w13");
  std::filesystem::create_directory(root / "w2");
  write_bytes(root / "w13" / "receipt.json", "w13-child-receipt\n");
  write_bytes(root / "w2" / "receipt.json", "w2-child-receipt\n");

  Json artifacts = Json::array();
  for (const auto& [role, file] : kArtifacts) {
    artifacts.push_back(artifact(root, role, file));
  }
  Json value{
      {"schema_version", 1},
      {"kind", "mirage-deepgemm-aot-routed-m1-launch-receipt"},
      {"operation",
       {{"id", "glm_moe_dsa.fp8_e4m3.ue8m0.routed_mlp.m1.v1"},
        {"hidden_size", 6144},
        {"intermediate_size", 2048},
        {"top_k", 8},
        {"group_size", 128},
        {"fp8_max", 448.0},
        {"activation", "silu"},
        {"round_swiglu_to_bf16", true},
        {"route_reduction", "fp32-route-order"},
        {"output_dtype", "BF16"}}},
      {"target",
       {{"binary_arch", "sm_120f"},
        {"elf_arch", "sm_120"},
        {"embedded_ptx", false},
        {"device_compute_capability", Json::array({12, 1})},
        {"num_sms", 48}}},
      {"upstream",
       {{"vllm_revision", "487ecf187d3dfe74d2cf6119a92881dba403c219"},
        {"deepgemm_revision", "8b1392b978f5a03c828dd1711090d7fb50958b8a"},
        {"cutlass_revision", "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"},
        {"vllm_fp8_utils_sha256",
         "ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90"},
        {"vllm_native_quantizer_sha256",
         "1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105"},
        {"vllm_deep_gemm_utils_sha256",
         "bfe74bf4c15bc25c27c27031ce708cb0f66d0c1ab1178c4e3f41afa1edd78b6b"},
        {"vllm_deep_gemm_moe_sha256",
         "16911a64a72eafc26a1bcb544a91f90144d85dc41e3ee57cf20e89925227bbb7"},
        {"reference_image_id",
         "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"}}},
      {"toolchain",
       {{"nvcc_version", "13.0.88"},
        {"cuda_toolkit_version", 13000},
        {"driver_version_at_build", 13000},
        {"online_minimum_driver_version", 13000},
        {"compiler_command_sha256", digest("stable compiler command")}}},
      {"projection_bundles",
       Json::array(
           {{{"role", "w13"},
             {"directory", "w13"},
             {"receipt_sha256", digest("w13-child-receipt\n")},
             {"launch_recipe_sha256", digest("w13 launch recipe")}},
            {{"role", "w2"},
             {"directory", "w2"},
             {"receipt_sha256", digest("w2-child-receipt\n")},
             {"launch_recipe_sha256", digest("w2 launch recipe")}}})},
      {"artifacts", std::move(artifacts)},
      {"glue",
       {{"kernels",
         Json::array(
             {kernel("quantize_hidden",
                     "mirage_deepgemm_aot_quantize_hidden_m1",
                     Json::array({3, 1, 1}), Json::array({256, 1, 1})),
              kernel("swiglu_quantize",
                     "mirage_deepgemm_aot_swiglu_quantize_m1",
                     Json::array({2, 1, 1}), Json::array({128, 1, 1})),
              kernel("weighted_reduce",
                     "mirage_deepgemm_aot_weighted_reduce_m1",
                     Json::array({6, 1, 1}), Json::array({256, 1, 1}))})}}},
      {"workspace",
       {{"layout_id", "glm-moe-dsa-routed-m1-workspace-v1"},
        {"bytes", 115200},
        {"alignment", 256}}},
      {"expert_block",
       {{"layout_id", "glm-moe-dsa-fp8-four-view-block-v1"},
        {"bytes", 38043648},
        {"alignment", 4096}}},
      {"oracle",
       {{"model_id", "zai-org/GLM-5.3"},
        {"revision", "187fb9fff6319062325ff825627ef6db084d9bc6"},
        {"layer_id", 3},
        {"expert_ids", Json::array({0, 1, 2, 3, 4, 5, 6, 7})},
        {"package_index_sha256", digest("package index")},
        {"pack_sha256", digest("expert pack")},
        {"fixed_input_id", "affine-mod257-qdiv64-bf16-v1"}}},
      {"numerical_gate",
       {{"cosine_min", 0.9999}, {"normalized_rmse_max", 0.01}}},
      {"online_contract",
       {{"python", false},
        {"pytorch", false},
        {"vllm_runtime", false},
        {"jit", false},
        {"weight_repack", false},
        {"launch_time_allocation", false}}},
      {"launch_recipe_sha256", digest("placeholder")}};
  value["launch_recipe_sha256"] =
      compute_routed_launch_recipe_sha256(value);
  return value;
}

void publish(const std::filesystem::path& root, const Json& value) {
  const auto encoded = value.dump(2) + "\n";
  write_bytes(root / "receipt.json", encoded);
  write_bytes(root / "receipt.sha256", digest(encoded) + "\n");
}

void expect_failure(const std::function<void()>& action,
                    const std::string_view expected) {
  try {
    action();
  } catch (const RoutedReceiptError& error) {
    if (std::string_view(error.what()).find(expected) ==
        std::string_view::npos) {
      throw std::runtime_error("unexpected routed receipt error: " +
                               std::string(error.what()));
    }
    return;
  }
  throw std::runtime_error("invalid routed receipt was accepted");
}

void thin_execution_requires_no_oracle_files() {
  TemporaryDirectory root;
  const auto value = valid_receipt(root.path);
  publish(root.path, value);
  const auto qualified = load_and_validate_routed_receipt(root.path);
  for (const auto& [role, file] : kArtifacts) {
    if (role == "glue_source" || role == "glue_cubin" || role.ends_with("_license")) continue;
    if (!std::filesystem::remove(root.path / file)) {
      throw std::runtime_error("missing original routed test witness");
    }
  }
  const auto execution = load_and_validate_routed_execution_receipt(root.path);
  if (execution.launch_recipe_sha256 != qualified.launch_recipe_sha256 ||
      execution.w13.receipt_sha256 != qualified.w13.receipt_sha256 ||
      execution.w2.receipt_sha256 != qualified.w2.receipt_sha256 ||
      execution.artifacts.size() != 16) {
    throw std::runtime_error("thin routed execution changed the qualified descriptor");
  }
  expect_failure([&] { static_cast<void>(load_and_validate_routed_receipt(root.path)); },
                 "regular non-symlink");
}

void execution_keeps_metadata_and_payload_boundaries() {
  for (const auto& [role, file] : kArtifacts) {
    const bool executable = role == "glue_source" || role == "glue_cubin" ||
                            role.ends_with("_license");
    TemporaryDirectory root;
    const auto value = valid_receipt(root.path);
    publish(root.path, value);
    const auto path = root.path / file;
    for (const int variant : {0, 1, 2, 3}) {
      std::filesystem::remove(path);
      if (variant == 1 && ::mkfifo(path.c_str(), 0600) != 0) {
        throw std::runtime_error("cannot create routed FIFO fixture");
      }
      if (variant == 2) std::filesystem::create_symlink("absent-target", path);
      if (variant == 3) write_bytes(path, "bad");
      const auto expected = variant == 3 ? "SHA-256/size" : "regular non-symlink";
      expect_failure([&] { static_cast<void>(load_and_validate_routed_receipt(root.path)); },
                     expected);
      if (executable) {
        expect_failure([&] { static_cast<void>(load_and_validate_routed_execution_receipt(root.path)); },
                       expected);
      } else {
        static_cast<void>(load_and_validate_routed_execution_receipt(root.path));
      }
    }
  }
}

void run_tests(mirage::backends::deepgemm_aot::routed::RoutedM1Receipt (*load)(const std::filesystem::path&)) {
  for (const auto& [role, bad_bytes] : std::array<std::pair<std::string_view, int>, 2>{{
           {"expected_input_scale_i32", 180}, {"expected_activation_scale_i32", 52}}}) {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    for (auto& artifact : value["artifacts"]) {
      if (artifact["role"] == role) artifact["bytes"] = bad_bytes;
    }
    publish(root.path, value);
    expect_failure([&] { static_cast<void>(load(root.path)); }, "fixed tensor extent");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    for (auto& artifact : value["artifacts"]) {
      if (artifact["role"] == "build_log") artifact["bytes"] = 512ULL * 1024 * 1024 + 1;
    }
    publish(root.path, value);
    expect_failure([&] { static_cast<void>(load(root.path)); }, "bounded routed evidence");
  }
  for (const auto* child : {"w13", "w2"}) {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    publish(root.path, value);
    write_bytes(root.path / child / "receipt.json", "tampered child receipt");
    expect_failure([&] { static_cast<void>(load(root.path)); }, "child receipt SHA-256");
  }
  {
    TemporaryDirectory root;
    const auto value = valid_receipt(root.path);
    publish(root.path, value);
    const auto receipt = load(root.path);
    if (receipt.glue_kernels.size() != 3 || receipt.artifacts.size() != 16 ||
        receipt.w13.root.filename() != "w13" ||
        receipt.w2.root.filename() != "w2" ||
        receipt.w13.launch_recipe_sha256 != digest("w13 launch recipe") ||
        receipt.workspace_bytes != 115200 || receipt.oracle.layer_id != 3 ||
        receipt.oracle.expert_ids !=
            std::array{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U} ||
        receipt.numerical_gate.cosine_min != 0.9999 ||
        receipt.numerical_gate.normalized_rmse_max != 0.01) {
      throw std::runtime_error("valid routed receipt was decoded incompletely");
    }
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["online_contract"]["jit"] = true;
    value["launch_recipe_sha256"] =
        compute_routed_launch_recipe_sha256(value);
    publish(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "online_contract.jit");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["projection_bundles"][0]["directory"] = "../w13";
    value["launch_recipe_sha256"] =
        compute_routed_launch_recipe_sha256(value);
    publish(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "safe basename");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["glue"]["kernels"][1]["symbol"] = "unreviewed_swiglu";
    value["launch_recipe_sha256"] =
        compute_routed_launch_recipe_sha256(value);
    publish(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "glue kernel");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["artifacts"][2]["bytes"] = 12'287;
    publish(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "fixed tensor extent");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    publish(root.path, value);
    write_bytes(root.path / "routed_m1_glue.cubin", "tampered");
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "artifact SHA-256/size");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["workspace"]["bytes"] = 115199;
    value["launch_recipe_sha256"] =
        compute_routed_launch_recipe_sha256(value);
    publish(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "workspace");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["launch_recipe_sha256"] = digest("wrong recipe");
    publish(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "launch recipe SHA-256");
  }
}

}  // namespace

int main() {
  try {
    run_tests(load_and_validate_routed_receipt);
    run_tests(load_and_validate_routed_execution_receipt);
    thin_execution_requires_no_oracle_files();
    execution_keeps_metadata_and_payload_boundaries();
    std::cout << "DeepGEMM AOT routed receipt tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "DeepGEMM AOT routed receipt test failed: " << error.what()
              << '\n';
    return 1;
  }
}
