#include "mirage/backends/deepgemm_aot/receipt.hpp"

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

#include "sha256.hpp"

namespace {

using Json = nlohmann::json;
using mirage::backends::deepgemm_aot::BundleReceipt;
using mirage::backends::deepgemm_aot::ReceiptError;
using mirage::backends::deepgemm_aot::compute_launch_recipe_sha256;
using mirage::backends::deepgemm_aot::load_and_validate_bundle;
using mirage::backends::deepgemm_aot::load_and_validate_execution_bundle;

constexpr std::array<std::string_view, 18> kArgumentNames{
    "gmem_d",          "gmem_c",          "gmem_a_ptr",
    "gmem_b_ptr",      "grouped_layout",  "tensor_map_buffer",
    "gmem_workspace",  "shape_m",         "shape_n",
    "shape_k",         "stride_cd_m",     "stride_cd_n",
    "stride_cd_batch", "tensor_map_a",    "tensor_map_b",
    "tensor_map_sfa",  "tensor_map_sfb",  "tensor_map_cd"};

constexpr std::array<std::string_view, 18> kArgumentTypes{
    "device_pointer", "device_pointer", "device_pointer", "device_pointer",
    "device_pointer", "device_pointer", "device_pointer", "u32", "u32",
    "u32", "u32", "u32", "u32", "cu_tensor_map", "cu_tensor_map",
    "cu_tensor_map", "cu_tensor_map", "cu_tensor_map"};

struct TemporaryDirectory {
  std::filesystem::path path;

  TemporaryDirectory() {
    const auto base = std::filesystem::temp_directory_path();
    for (int attempt = 0; attempt < 100; ++attempt) {
      path = base / ("mirage-deepgemm-aot-test-" +
                     std::to_string(std::rand()) + "-" +
                     std::to_string(attempt));
      std::error_code error;
      if (std::filesystem::create_directory(path, error)) return;
    }
    throw std::runtime_error("cannot create temporary test directory");
  }

  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

void write_bytes(const std::filesystem::path& path, const std::string_view data) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream.write(data.data(), static_cast<std::streamsize>(data.size()))) {
    throw std::runtime_error("cannot write test fixture");
  }
}

std::string digest(const std::string_view data) {
  return mirage::detail::sha256_hex(std::string(data));
}

std::size_t w2_fixed_artifact_bytes(const std::string_view role) {
  if (role == "input_bf16") return 4096;
  if (role == "input_fp8") return 2048;
  if (role == "input_scale_i32") return 64;
  if (role == "expected_bf16") return 12288;
  return 0;
}

void replace_artifact(const std::filesystem::path& root, Json& artifacts,
                      const std::string_view role, const std::size_t bytes) {
  for (auto& artifact : artifacts) {
    if (artifact.at("role") != role) continue;
    const auto file = artifact.at("file").get<std::string>();
    const auto contents = std::string(bytes, role.front());
    write_bytes(root / file, contents);
    artifact["bytes"] = contents.size();
    artifact["sha256"] = digest(contents);
    return;
  }
  throw std::runtime_error("cannot replace missing test artifact");
}

Json tma(const std::string_view name, const std::string_view dtype,
         Json global_dimensions, Json global_strides_bytes,
         Json box_dimensions, const std::string_view swizzle) {
  return Json{{"name", name},
              {"dtype", dtype},
              {"rank", 2},
              {"global_dimensions", std::move(global_dimensions)},
              {"global_strides_bytes", std::move(global_strides_bytes)},
              {"box_dimensions", std::move(box_dimensions)},
              {"element_strides", Json::array({1, 1})},
              {"interleave", "none"},
              {"swizzle", swizzle},
              {"l2_promotion", "256b"},
              {"oob_fill", "none"}};
}

Json valid_receipt(const std::filesystem::path& root) {
  const std::array<std::pair<std::string_view, std::string_view>, 10> files{{
      {"kernel_source", "kernel.cu"},
      {"kernel_cubin", "kernel.cubin"},
      {"input_bf16", "input.bf16.raw"},
      {"input_fp8", "input.fp8.raw"},
      {"input_scale_i32", "input-scale.i32.raw"},
      {"expected_bf16", "expected.bf16.raw"},
      {"build_log", "build.log"},
      {"deepgemm_license", "LICENSE.DeepGEMM"},
      {"cutlass_license", "LICENSE.CUTLASS"},
      {"vllm_license", "LICENSE.vLLM"},
  }};
  Json artifacts = Json::array();
  for (const auto& [role, name] : files) {
    const auto fixed_bytes = w2_fixed_artifact_bytes(role);
    const auto contents = fixed_bytes == 0
                              ? std::string(role) + "-contents"
                              : std::string(fixed_bytes, role.front());
    write_bytes(root / name, contents);
    artifacts.push_back(Json{{"role", role},
                             {"file", name},
                             {"bytes", contents.size()},
                             {"sha256", digest(contents)}});
  }

  Json arguments = Json::array();
  for (std::size_t index = 0; index < kArgumentNames.size(); ++index) {
    arguments.push_back(
        Json{{"name", kArgumentNames[index]}, {"type", kArgumentTypes[index]}});
  }

  Json value{
      {"schema_version", 1},
      {"kind", "mirage-deepgemm-aot-launch-receipt"},
      {"operation",
       {{"id", "deepgemm.fp8_e4m3.ue8m0.normal_nt.w2.m1.v1"},
        {"logical", {{"m", 1}, {"n", 6144}, {"k", 2048}}},
        {"effective", {{"m", 6144}, {"n", 1}, {"k", 2048}}},
        {"swap_ab", true},
        {"with_accumulation", false},
        {"gran_k_a", 128},
        {"gran_k_b", 128},
        {"split_k", 1},
        {"output_dtype", "BF16"}}},
      {"target",
       {{"binary_arch", "sm_120f"},
        {"elf_arch", "sm_120"},
        {"embedded_ptx", false},
        {"device_compute_capability", Json::array({12, 1})},
        {"num_sms", 48},
        {"tc_util", 100}}},
      {"upstream",
       {{"vllm_revision", "487ecf187d3dfe74d2cf6119a92881dba403c219"},
        {"deepgemm_revision", "8b1392b978f5a03c828dd1711090d7fb50958b8a"},
        {"cutlass_revision", "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"},
        {"deepgemm_extension_sha256", digest("deepgemm extension")},
        {"vllm_wrapper_sha256", digest("vllm wrapper")},
        {"vllm_quantizer_sha256", digest("vllm quantizer")},
        {"reference_image_id",
         "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"}}},
      {"toolchain",
       {{"nvcc_version", "13.0.88"},
        {"cuda_toolkit_version", 13000},
        {"driver_version_at_build", 13000},
        {"online_minimum_driver_version", 13000},
        {"compiler_command_sha256", digest("nvcc command")}}},
      {"artifacts", std::move(artifacts)},
      {"kernel",
       {{"symbol", "_Z_deepgemm_test_kernel"},
        {"config",
         {{"block_m", 128},
          {"block_n", 16},
          {"block_k", 64},
          {"load_block_m", 128},
          {"load_block_n", 16},
          {"store_block_m", 128},
          {"num_stages", 5},
          {"swizzle_a_bytes", 64},
          {"swizzle_b_bytes", 64},
          {"swizzle_cd_bytes", 0}}},
        {"launch",
         {{"grid", Json::array({48, 1, 1})},
          {"block", Json::array({384, 1, 1})},
          {"dynamic_smem_bytes", 98432},
          {"cluster", Json::array({1, 1, 1})},
          {"programmatic_stream_serialization", true}}},
        {"arguments", std::move(arguments)}}},
      {"tma_descriptors",
       Json::array(
           {tma("a", "UINT8", Json::array({2048, 6144}),
                Json::array({2048}), Json::array({64, 128}), "64b"),
            tma("b", "UINT8", Json::array({2048, 1}),
                Json::array({2048}), Json::array({64, 16}), "64b"),
            tma("sfa", "INT32", Json::array({6144, 4}),
                Json::array({24576}), Json::array({128, 1}), "none"),
            tma("sfb", "INT32", Json::array({4, 4}),
                Json::array({16}), Json::array({16, 1}), "none"),
            tma("cd", "BF16", Json::array({6144, 6144}),
                Json::array({12288}), Json::array({16, 128}), "none")})},
      {"expert_block",
       {{"bytes", 38043648},
        {"alignment", 4096},
        {"weight",
         {{"role", "w2_weight"},
          {"offset", 25362432},
          {"bytes", 12582912},
          {"shape", Json::array({6144, 2048})},
          {"element_strides", Json::array({2048, 1})},
          {"dtype", "F8_E4M3"}}},
        {"scale",
         {{"role", "w2_weight_scale_inv"},
          {"offset", 37945344},
          {"bytes", 98304},
          {"shape", Json::array({6144, 4})},
          {"element_strides", Json::array({1, 6144})},
          {"dtype", "I32"}}},
        {"oracle_coordinate",
         {{"model_id", "zai-org/GLM-5.3"},
          {"revision", "187fb9fff6319062325ff825627ef6db084d9bc6"},
          {"layer_id", 3},
          {"expert_id", 0},
          {"block_sha256", digest("oracle expert block")}}}}},
      {"workspace", {{"bytes", 0}, {"preallocated", true}}},
      {"numerical_gate", {{"cosine_min", 0.9999}, {"max_abs_max", 0.01}}},
      {"online_contract",
       {{"python", false},
        {"pytorch", false},
        {"vllm_runtime", false},
        {"jit", false},
        {"weight_repack", false},
        {"launch_time_allocation", false}}}};
  value["kernel"]["launch_recipe_sha256"] =
      compute_launch_recipe_sha256(value);
  return value;
}

Json valid_w13_receipt(const std::filesystem::path& root) {
  auto value = valid_receipt(root);
  value["operation"]["id"] =
      "deepgemm.fp8_e4m3.ue8m0.normal_nt.w13.m1.v1";
  value["operation"]["logical"] =
      Json{{"m", 1}, {"n", 4096}, {"k", 6144}};
  value["operation"]["effective"] =
      Json{{"m", 4096}, {"n", 1}, {"k", 6144}};
  value["tma_descriptors"] = Json::array(
      {tma("a", "UINT8", Json::array({6144, 4096}),
           Json::array({6144}), Json::array({64, 128}), "64b"),
       tma("b", "UINT8", Json::array({6144, 1}), Json::array({6144}),
           Json::array({64, 16}), "64b"),
       tma("sfa", "INT32", Json::array({4096, 12}),
           Json::array({16384}), Json::array({128, 1}), "none"),
       tma("sfb", "INT32", Json::array({4, 12}), Json::array({16}),
           Json::array({16, 1}), "none"),
       tma("cd", "BF16", Json::array({4096, 4096}),
           Json::array({8192}), Json::array({16, 128}), "none")});
  value["expert_block"]["weight"] =
      Json{{"role", "w13_weight"},
           {"offset", 0},
           {"bytes", 25165824},
           {"shape", Json::array({4096, 6144})},
           {"element_strides", Json::array({6144, 1})},
           {"dtype", "F8_E4M3"}};
  value["expert_block"]["scale"] =
      Json{{"role", "w13_weight_scale_inv"},
           {"offset", 25165824},
           {"bytes", 196608},
           {"shape", Json::array({4096, 12})},
           {"element_strides", Json::array({1, 4096})},
           {"dtype", "I32"}};
  replace_artifact(root, value["artifacts"], "input_bf16", 12288);
  replace_artifact(root, value["artifacts"], "input_fp8", 6144);
  replace_artifact(root, value["artifacts"], "input_scale_i32", 192);
  replace_artifact(root, value["artifacts"], "expected_bf16", 8192);
  value["kernel"]["launch_recipe_sha256"] =
      compute_launch_recipe_sha256(value);
  return value;
}

void publish_receipt(const std::filesystem::path& root, const Json& value) {
  const auto encoded = value.dump(2) + "\n";
  write_bytes(root / "receipt.json", encoded);
  write_bytes(root / "receipt.sha256", digest(encoded) + "\n");
}

void expect_failure(const std::function<void()>& action,
                    const std::string_view expected) {
  try {
    action();
  } catch (const ReceiptError& error) {
    if (std::string_view(error.what()).find(expected) == std::string_view::npos) {
      throw std::runtime_error("unexpected failure: " + std::string(error.what()));
    }
    return;
  }
  throw std::runtime_error("expected receipt validation failure");
}

void thin_execution_requires_no_oracle_files() {
  for (const bool w13 : {false, true}) {
    TemporaryDirectory root;
    const auto value = w13 ? valid_w13_receipt(root.path) : valid_receipt(root.path);
    publish_receipt(root.path, value);
    const auto qualified = load_and_validate_bundle(root.path);
    for (const auto& file : {"input.bf16.raw", "input.fp8.raw",
                            "input-scale.i32.raw", "expected.bf16.raw", "build.log"}) {
      if (!std::filesystem::remove(root.path / file)) {
        throw std::runtime_error("missing original test witness");
      }
    }
    const auto execution = load_and_validate_execution_bundle(root.path);
    if (execution.kernel.launch_recipe_sha256 != qualified.kernel.launch_recipe_sha256 ||
        execution.tma != qualified.tma || execution.artifacts.size() != 10) {
      throw std::runtime_error("thin execution changed the qualified descriptor");
    }
    expect_failure([&] { static_cast<void>(load_and_validate_bundle(root.path)); },
                   "regular non-symlink");
  }
}

void execution_keeps_metadata_and_payload_boundaries() {
  // Every original witness remains mandatory offline, but is never opened by
  // execution admission, even if its pathname is a FIFO or dangling symlink.
  for (const auto* file : {"input.bf16.raw", "input.fp8.raw",
                           "input-scale.i32.raw", "expected.bf16.raw", "build.log"}) {
    TemporaryDirectory root;
    const auto value = valid_receipt(root.path);
    publish_receipt(root.path, value);
    const auto path = root.path / file;
    for (const int variant : {0, 1, 2, 3}) {
      std::filesystem::remove(path);
      if (variant == 1 && ::mkfifo(path.c_str(), 0600) != 0) {
        throw std::runtime_error("cannot create witness FIFO fixture");
      }
      if (variant == 2) std::filesystem::create_symlink("absent-target", path);
      if (variant == 3) write_bytes(path, "tampered");
      static_cast<void>(load_and_validate_execution_bundle(root.path));
      expect_failure([&] { static_cast<void>(load_and_validate_bundle(root.path)); },
                     variant == 3 ? "SHA-256/size" : "regular non-symlink");
    }
  }
  for (const auto* file : {"kernel.cu", "kernel.cubin", "LICENSE.DeepGEMM",
                           "LICENSE.CUTLASS", "LICENSE.vLLM"}) {
    TemporaryDirectory root;
    const auto value = valid_receipt(root.path);
    publish_receipt(root.path, value);
    const auto path = root.path / file;
    for (const int variant : {0, 1, 2, 3}) {
      std::filesystem::remove(path);
      if (variant == 1 && ::mkfifo(path.c_str(), 0600) != 0) {
        throw std::runtime_error("cannot create executable FIFO fixture");
      }
      if (variant == 2) std::filesystem::create_symlink("absent-target", path);
      if (variant == 3) write_bytes(path, "bad");
      for (const auto loader : {load_and_validate_bundle, load_and_validate_execution_bundle}) {
        expect_failure([&] { static_cast<void>(loader(root.path)); },
                       variant == 3 ? "SHA-256/size" : "regular non-symlink");
      }
    }
  }
}

void run_tests(BundleReceipt (*load)(const std::filesystem::path&)) {
  {
    TemporaryDirectory root;
    auto value = valid_w13_receipt(root.path);
    replace_artifact(root.path, value["artifacts"], "input_scale_i32", 180);
    publish_receipt(root.path, value);
    expect_failure([&] { static_cast<void>(load(root.path)); }, "TMA-safe projection");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    for (auto& artifact : value["artifacts"]) {
      if (artifact["role"] == "build_log") artifact["bytes"] = 512ULL * 1024 * 1024 + 1;
    }
    publish_receipt(root.path, value);
    expect_failure([&] { static_cast<void>(load(root.path)); }, "bounded AOT evidence");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    publish_receipt(root.path, value);
    const BundleReceipt receipt = load(root.path);
    if (receipt.operation.effective_m != 6144 ||
        receipt.target.elf_arch != "sm_120" || receipt.target.embedded_ptx ||
        receipt.kernel.launch.block_x != 384 || receipt.tma.size() != 5 ||
        receipt.artifacts.size() != 10) {
      throw std::runtime_error("valid receipt was not decoded completely");
    }
  }
  {
    TemporaryDirectory root;
    auto value = valid_w13_receipt(root.path);
    publish_receipt(root.path, value);
    const BundleReceipt receipt = load(root.path);
    if (receipt.operation.effective_m != 4096 ||
        receipt.operation.effective_k != 6144 ||
        receipt.expert_block.weight.role != "w13_weight" ||
        receipt.tma.size() != 5) {
      throw std::runtime_error("valid w13 receipt was not decoded completely");
    }
  }
  {
    TemporaryDirectory root;
    auto value = valid_w13_receipt(root.path);
    value["expert_block"]["weight"]["role"] = "w2_weight";
    value["kernel"]["launch_recipe_sha256"] =
        compute_launch_recipe_sha256(value);
    publish_receipt(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "expert_block");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    replace_artifact(root.path, value["artifacts"], "input_scale_i32", 52);
    publish_receipt(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "TMA-safe projection");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["target"]["embedded_ptx"] = true;
    value["kernel"]["launch_recipe_sha256"] =
        compute_launch_recipe_sha256(value);
    publish_receipt(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "target differs");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    publish_receipt(root.path, value);
    write_bytes(root.path / "receipt.json", value.dump() + " ");
    expect_failure([&] { static_cast<void>(load(root.path)); },
                   "receipt SHA-256");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["operation"]["split_k"] = 2;
    value["kernel"]["launch_recipe_sha256"] =
        compute_launch_recipe_sha256(value);
    publish_receipt(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); },
        "split_k");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["kernel"]["arguments"][13]["name"] = "wrong";
    value["kernel"]["launch_recipe_sha256"] =
        compute_launch_recipe_sha256(value);
    publish_receipt(root.path, value);
    expect_failure([&] { static_cast<void>(load(root.path)); },
                   "kernel.arguments");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["tma_descriptors"][3]["global_dimensions"] =
        Json::array({1, 4});
    value["kernel"]["launch_recipe_sha256"] =
        compute_launch_recipe_sha256(value);
    publish_receipt(root.path, value);
    expect_failure(
        [&] { static_cast<void>(load(root.path)); }, "TMA");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    publish_receipt(root.path, value);
    write_bytes(root.path / "kernel.cubin", "replacement");
    expect_failure([&] { static_cast<void>(load(root.path)); },
                   "artifact SHA-256");
  }
  {
    TemporaryDirectory root;
    auto value = valid_receipt(root.path);
    value["kernel"]["launch"]["dynamic_smem_bytes"] = 98431;
    publish_receipt(root.path, value);
    expect_failure([&] { static_cast<void>(load(root.path)); },
                   "launch recipe SHA-256");
  }
}

}  // namespace

int main() {
  try {
    run_tests(load_and_validate_bundle);
    run_tests(load_and_validate_execution_bundle);
    thin_execution_requires_no_oracle_files();
    execution_keeps_metadata_and_payload_boundaries();
    std::cout << "deepgemm AOT receipt tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
