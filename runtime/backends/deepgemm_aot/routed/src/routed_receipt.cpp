#include "mirage/backends/deepgemm_aot/routed/routed_receipt.hpp"

#include "mirage/backends/deepgemm_aot/routed/routed_contract.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <nlohmann/json.hpp>

namespace mirage::backends::deepgemm_aot::routed {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kKind =
    "mirage-deepgemm-aot-routed-m1-launch-receipt";
constexpr std::string_view kOperationId =
    "glm_moe_dsa.fp8_e4m3.ue8m0.routed_mlp.m1.v1";
constexpr std::string_view kVllmRevision =
    "487ecf187d3dfe74d2cf6119a92881dba403c219";
constexpr std::string_view kDeepGemmRevision =
    "8b1392b978f5a03c828dd1711090d7fb50958b8a";
constexpr std::string_view kCutlassRevision =
    "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8";
constexpr std::string_view kModelRevision =
    "187fb9fff6319062325ff825627ef6db084d9bc6";
constexpr std::string_view kReferenceImage =
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa";
constexpr std::string_view kFp8UtilsSha =
    "ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90";
constexpr std::string_view kNativeQuantizerSha =
    "1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105";
constexpr std::string_view kDeepGemmUtilsSha =
    "bfe74bf4c15bc25c27c27031ce708cb0f66d0c1ab1178c4e3f41afa1edd78b6b";
constexpr std::string_view kDeepGemmMoeSha =
    "16911a64a72eafc26a1bcb544a91f90144d85dc41e3ee57cf20e89925227bbb7";
constexpr std::array<std::string_view, 16> kArtifactRoles{
    "glue_source",
    "glue_cubin",
    "input_bf16",
    "route_ids_i32",
    "route_weights_f32",
    "expected_input_fp8",
    "expected_input_scale_i32",
    "expected_gate_up_bf16",
    "expected_activation_fp8",
    "expected_activation_scale_i32",
    "expected_route_outputs_bf16",
    "expected_output_bf16",
    "build_log",
    "vllm_license",
    "deepgemm_license",
    "cutlass_license",
};
constexpr std::array<std::string_view, 5> kExecutionArtifactRoles{
    "glue_source", "glue_cubin", "vllm_license", "deepgemm_license",
    "cutlass_license"};
constexpr std::array<std::pair<std::string_view, std::uint64_t>, 10>
    kFixedArtifactBytes{{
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
constexpr std::array<std::string_view, 3> kGlueRoles{
    "quantize_hidden", "swiglu_quantize", "weighted_reduce"};
constexpr std::array<std::string_view, 3> kGlueSymbols{
    "mirage_deepgemm_aot_quantize_hidden_m1",
    "mirage_deepgemm_aot_swiglu_quantize_m1",
    "mirage_deepgemm_aot_weighted_reduce_m1"};
constexpr std::array<std::array<std::uint32_t, 3>, 3> kGlueGrids{
    std::array<std::uint32_t, 3>{3, 1, 1},
    std::array<std::uint32_t, 3>{2, 1, 1},
    std::array<std::uint32_t, 3>{6, 1, 1}};
constexpr std::array<std::array<std::uint32_t, 3>, 3> kGlueBlocks{
    std::array<std::uint32_t, 3>{256, 1, 1},
    std::array<std::uint32_t, 3>{128, 1, 1},
    std::array<std::uint32_t, 3>{256, 1, 1}};
constexpr std::uint64_t kMaximumArtifactBytes = 512ULL * 1024ULL * 1024ULL;

[[noreturn]] void fail(const std::string& message) {
  throw RoutedReceiptError(message);
}

void require_exact_keys(const Json& object,
                        const std::initializer_list<std::string_view> keys,
                        const std::string_view location) {
  if (!object.is_object()) fail(std::string(location) + " must be an object");
  std::set<std::string> expected;
  for (const auto key : keys) expected.emplace(key);
  if (object.size() != expected.size()) {
    fail(std::string(location) + " has missing or unknown fields");
  }
  for (const auto& [key, value] : object.items()) {
    static_cast<void>(value);
    if (!expected.contains(key)) {
      fail(std::string(location) + " has unknown field: " + key);
    }
  }
}

const Json& member(const Json& object, const std::string_view name,
                   const std::string_view location) {
  const auto iterator = object.find(name);
  if (iterator == object.end()) {
    fail(std::string(location) + " is missing " + std::string(name));
  }
  return *iterator;
}

std::string string_member(const Json& object, const std::string_view name,
                          const std::string_view location) {
  const auto& value = member(object, name, location);
  if (!value.is_string() || value.get_ref<const std::string&>().empty()) {
    fail(std::string(location) + "." + std::string(name) +
         " must be a non-empty string");
  }
  return value.get<std::string>();
}

bool bool_member(const Json& object, const std::string_view name,
                 const std::string_view location) {
  const auto& value = member(object, name, location);
  if (!value.is_boolean()) {
    fail(std::string(location) + "." + std::string(name) +
         " must be boolean");
  }
  return value.get<bool>();
}

std::uint64_t uint_member(const Json& object, const std::string_view name,
                          const std::string_view location,
                          const bool allow_zero = false) {
  const auto& value = member(object, name, location);
  if (!value.is_number_integer() && !value.is_number_unsigned()) {
    fail(std::string(location) + "." + std::string(name) +
         " must be an integer");
  }
  if (value.is_number_integer() && !value.is_number_unsigned() &&
      value.get<std::int64_t>() < 0) {
    fail(std::string(location) + "." + std::string(name) +
         " must be non-negative");
  }
  std::uint64_t result{};
  try {
    result = value.get<std::uint64_t>();
  } catch (const Json::exception&) {
    fail(std::string(location) + "." + std::string(name) +
         " must fit uint64");
  }
  if (!allow_zero && result == 0) {
    fail(std::string(location) + "." + std::string(name) +
         " must be positive");
  }
  return result;
}

std::uint32_t uint32_member(const Json& object, const std::string_view name,
                            const std::string_view location,
                            const bool allow_zero = false) {
  const auto value = uint_member(object, name, location, allow_zero);
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    fail(std::string(location) + "." + std::string(name) +
         " exceeds uint32");
  }
  return static_cast<std::uint32_t>(value);
}

double number_member(const Json& object, const std::string_view name,
                     const std::string_view location) {
  const auto& value = member(object, name, location);
  if (!value.is_number()) {
    fail(std::string(location) + "." + std::string(name) +
         " must be numeric");
  }
  return value.get<double>();
}

bool is_digest(const std::string_view value) {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](const char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

std::string digest_member(const Json& object, const std::string_view name,
                          const std::string_view location) {
  const auto result = string_member(object, name, location);
  if (!is_digest(result)) {
    fail(std::string(location) + "." + std::string(name) +
         " must be a lowercase SHA-256");
  }
  return result;
}

template <typename Element, std::size_t Size>
std::array<Element, Size> integer_array(const Json& value,
                                        const std::string_view location,
                                        const bool allow_zero = false) {
  if (!value.is_array() || value.size() != Size) {
    fail(std::string(location) + " must be an array of length " +
         std::to_string(Size));
  }
  std::array<Element, Size> result{};
  for (std::size_t index = 0; index < Size; ++index) {
    const Json wrapper{{"value", value[index]}};
    const auto decoded = uint_member(wrapper, "value", location, allow_zero);
    if (decoded > std::numeric_limits<Element>::max()) {
      fail(std::string(location) + " contains an oversized integer");
    }
    result[index] = static_cast<Element>(decoded);
  }
  return result;
}

bool safe_basename(const std::string_view value) {
  return !value.empty() && value != "." && value != ".." &&
         value.find('/') == std::string_view::npos &&
         value.find('\\') == std::string_view::npos;
}

std::vector<std::byte> read_file(const std::filesystem::path& path,
                                 const std::uint64_t maximum_bytes) {
  std::error_code error;
  const auto status = std::filesystem::symlink_status(path, error);
  if (error || status.type() != std::filesystem::file_type::regular) {
    fail("routed artifact is not a regular non-symlink file: " +
         path.filename().string());
  }
  const auto bytes = std::filesystem::file_size(path, error);
  if (error || bytes > maximum_bytes ||
      bytes > static_cast<std::uint64_t>(
                  std::numeric_limits<std::size_t>::max()) ||
      bytes > static_cast<std::uint64_t>(
                  std::numeric_limits<std::streamsize>::max())) {
    fail("routed artifact has invalid size: " + path.filename().string());
  }
  std::vector<std::byte> result(static_cast<std::size_t>(bytes));
  std::ifstream stream(path, std::ios::binary);
  if (!stream ||
      (bytes != 0 &&
       !stream.read(reinterpret_cast<char*>(result.data()),
                    static_cast<std::streamsize>(result.size())))) {
    fail("cannot read routed artifact: " + path.filename().string());
  }
  if (stream.peek() != std::char_traits<char>::eof()) {
    fail("routed artifact changed while reading: " + path.filename().string());
  }
  return result;
}

std::string sha256(const std::span<const std::byte> bytes) {
  return mirage::detail::sha256_hex(bytes);
}

std::string to_string(const std::span<const std::byte> bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

void require_value(const std::string_view observed,
                   const std::string_view expected,
                   const std::string_view location) {
  if (observed != expected) {
    fail(std::string(location) + " differs from the pinned contract");
  }
}

RoutedArtifact parse_artifact(const Json& value, const std::size_t index) {
  const auto location = "artifacts[" + std::to_string(index) + "]";
  require_exact_keys(value, {"role", "file", "bytes", "sha256"}, location);
  RoutedArtifact result{string_member(value, "role", location),
                        string_member(value, "file", location),
                        uint_member(value, "bytes", location, true),
                        digest_member(value, "sha256", location)};
  if (!safe_basename(result.file)) {
    fail(location + ".file must be a safe basename");
  }
  if (result.bytes == 0) {
    fail(location + ".bytes must describe a non-empty evidence artifact");
  }
  const auto expected =
      std::find_if(kFixedArtifactBytes.begin(), kFixedArtifactBytes.end(),
                   [&result](const auto& entry) {
                     return entry.first == result.role;
                   });
  if (expected != kFixedArtifactBytes.end() &&
      result.bytes != expected->second) {
    fail(location + ".bytes differs from the fixed tensor extent for role " +
         result.role);
  }
  return result;
}

ProjectionBundleReference parse_projection(
    const Json& value, const std::size_t index,
    const std::filesystem::path& root, std::string& role) {
  const auto location = "projection_bundles[" + std::to_string(index) + "]";
  require_exact_keys(value,
                     {"role", "directory", "receipt_sha256",
                      "launch_recipe_sha256"},
                     location);
  role = string_member(value, "role", location);
  const auto directory = string_member(value, "directory", location);
  if (!safe_basename(directory)) {
    fail(location + ".directory must be a safe basename");
  }
  const auto path = root / directory;
  std::error_code error;
  const auto status = std::filesystem::symlink_status(path, error);
  if (error || status.type() != std::filesystem::file_type::directory) {
    fail(location + " must reference a non-symlink directory");
  }
  const auto canonical = std::filesystem::canonical(path, error);
  if (error || canonical.parent_path() != root) {
    fail(location + " escapes the routed bundle root");
  }
  ProjectionBundleReference result{
      canonical, digest_member(value, "receipt_sha256", location),
      digest_member(value, "launch_recipe_sha256", location)};
  const auto child_receipt = read_file(canonical / "receipt.json", 4U * 1024U * 1024U);
  if (sha256(child_receipt) != result.receipt_sha256) {
    fail(location + " child receipt SHA-256 differs");
  }
  return result;
}

GlueKernelReceipt parse_glue_kernel(const Json& value,
                                    const std::size_t index) {
  const auto location = "glue.kernels[" + std::to_string(index) + "]";
  require_exact_keys(value,
                     {"role", "symbol", "grid", "block",
                      "dynamic_smem_bytes"},
                     location);
  return {
      string_member(value, "role", location),
      string_member(value, "symbol", location),
      integer_array<std::uint32_t, 3>(member(value, "grid", location),
                                      location + ".grid"),
      integer_array<std::uint32_t, 3>(member(value, "block", location),
                                      location + ".block"),
      uint32_member(value, "dynamic_smem_bytes", location, true),
  };
}

}  // namespace

std::string compute_routed_launch_recipe_sha256(const Json& receipt_json) {
  try {
    const Json recipe{
        {"operation", receipt_json.at("operation")},
        {"target", receipt_json.at("target")},
        {"upstream", receipt_json.at("upstream")},
        {"projection_bundles", receipt_json.at("projection_bundles")},
        {"glue", receipt_json.at("glue")},
        {"workspace", receipt_json.at("workspace")},
        {"expert_block", receipt_json.at("expert_block")},
        {"online_contract", receipt_json.at("online_contract")},
    };
    return mirage::detail::sha256_hex(recipe.dump());
  } catch (const Json::exception& error) {
    throw RoutedReceiptError(
        std::string("cannot canonicalize routed launch recipe: ") +
        error.what());
  }
}

namespace {
enum class ValidationPurpose { offline_evidence, execution };

RoutedM1Receipt load_routed_receipt(const std::filesystem::path& bundle_root,
                                   const ValidationPurpose purpose) {
  std::error_code error;
  const auto status = std::filesystem::symlink_status(bundle_root, error);
  if (error || status.type() != std::filesystem::file_type::directory) {
    fail("routed bundle root must be a non-symlink directory");
  }
  const auto root = std::filesystem::canonical(bundle_root, error);
  if (error) fail("cannot canonicalize routed bundle root");

  const auto receipt_bytes = read_file(root / "receipt.json", 4U * 1024U * 1024U);
  const auto digest_bytes = read_file(root / "receipt.sha256", 65);
  auto declared_digest = to_string(digest_bytes);
  if (!declared_digest.empty() && declared_digest.back() == '\n') {
    declared_digest.pop_back();
  }
  if (!is_digest(declared_digest) || sha256(receipt_bytes) != declared_digest) {
    fail("routed receipt SHA-256 differs");
  }

  Json json;
  try {
    json = Json::parse(to_string(receipt_bytes));
  } catch (const Json::exception& parse_error) {
    fail(std::string("invalid routed receipt JSON: ") + parse_error.what());
  }
  require_exact_keys(
      json,
      {"schema_version", "kind", "operation", "target", "upstream",
       "toolchain", "projection_bundles", "artifacts", "glue", "workspace",
       "expert_block", "oracle", "numerical_gate", "online_contract",
       "launch_recipe_sha256"},
      "receipt");
  if (uint32_member(json, "schema_version", "receipt") != 1) {
    fail("routed receipt schema is not v1");
  }
  require_value(string_member(json, "kind", "receipt"), kKind,
                "receipt.kind");

  const auto& operation = member(json, "operation", "receipt");
  require_exact_keys(operation,
                     {"id", "hidden_size", "intermediate_size", "top_k",
                      "group_size", "fp8_max", "activation",
                      "round_swiglu_to_bf16", "route_reduction",
                      "output_dtype"},
                     "operation");
  if (string_member(operation, "id", "operation") != kOperationId ||
      uint_member(operation, "hidden_size", "operation") != 6144 ||
      uint_member(operation, "intermediate_size", "operation") != 2048 ||
      uint_member(operation, "top_k", "operation") != 8 ||
      uint_member(operation, "group_size", "operation") != 128 ||
      number_member(operation, "fp8_max", "operation") != 448.0 ||
      string_member(operation, "activation", "operation") != "silu" ||
      !bool_member(operation, "round_swiglu_to_bf16", "operation") ||
      string_member(operation, "route_reduction", "operation") !=
          "fp32-route-order" ||
      string_member(operation, "output_dtype", "operation") != "BF16") {
    fail("operation differs from the fixed routed M=1 contract");
  }

  RoutedM1Receipt result;
  result.bundle_root = root;
  const auto& target = member(json, "target", "receipt");
  require_exact_keys(target,
                     {"binary_arch", "elf_arch", "embedded_ptx",
                      "device_compute_capability", "num_sms"},
                     "target");
  const auto capability = integer_array<std::uint32_t, 2>(
      member(target, "device_compute_capability", "target"),
      "target.device_compute_capability", true);
  result.target = {string_member(target, "binary_arch", "target"),
                   string_member(target, "elf_arch", "target"),
                   bool_member(target, "embedded_ptx", "target"),
                   capability[0], capability[1],
                   uint32_member(target, "num_sms", "target")};
  if (result.target.binary_arch != "sm_120f" ||
      result.target.elf_arch != "sm_120" || result.target.embedded_ptx ||
      capability != std::array{12U, 1U} || result.target.num_sms != 48) {
    fail("target differs from the fixed GB10/sm_121 contract");
  }

  const auto& upstream = member(json, "upstream", "receipt");
  require_exact_keys(
      upstream,
      {"vllm_revision", "deepgemm_revision", "cutlass_revision",
       "vllm_fp8_utils_sha256", "vllm_native_quantizer_sha256",
       "vllm_deep_gemm_utils_sha256", "vllm_deep_gemm_moe_sha256",
       "reference_image_id"},
      "upstream");
  require_value(string_member(upstream, "vllm_revision", "upstream"),
                kVllmRevision, "upstream.vllm_revision");
  require_value(string_member(upstream, "deepgemm_revision", "upstream"),
                kDeepGemmRevision, "upstream.deepgemm_revision");
  require_value(string_member(upstream, "cutlass_revision", "upstream"),
                kCutlassRevision, "upstream.cutlass_revision");
  require_value(digest_member(upstream, "vllm_fp8_utils_sha256", "upstream"),
                kFp8UtilsSha, "upstream.vllm_fp8_utils_sha256");
  require_value(
      digest_member(upstream, "vllm_native_quantizer_sha256", "upstream"),
      kNativeQuantizerSha, "upstream.vllm_native_quantizer_sha256");
  require_value(
      digest_member(upstream, "vllm_deep_gemm_utils_sha256", "upstream"),
      kDeepGemmUtilsSha, "upstream.vllm_deep_gemm_utils_sha256");
  require_value(
      digest_member(upstream, "vllm_deep_gemm_moe_sha256", "upstream"),
      kDeepGemmMoeSha, "upstream.vllm_deep_gemm_moe_sha256");
  require_value(string_member(upstream, "reference_image_id", "upstream"),
                kReferenceImage, "upstream.reference_image_id");

  const auto& toolchain = member(json, "toolchain", "receipt");
  require_exact_keys(toolchain,
                     {"nvcc_version", "cuda_toolkit_version",
                      "driver_version_at_build", "online_minimum_driver_version",
                      "compiler_command_sha256"},
                     "toolchain");
  result.toolchain = {
      string_member(toolchain, "nvcc_version", "toolchain"),
      uint32_member(toolchain, "cuda_toolkit_version", "toolchain"),
      uint32_member(toolchain, "driver_version_at_build", "toolchain"),
      uint32_member(toolchain, "online_minimum_driver_version", "toolchain"),
      digest_member(toolchain, "compiler_command_sha256", "toolchain")};
  if (result.toolchain.cuda_toolkit_version < 12090 ||
      result.toolchain.online_minimum_driver_version < 12090) {
    fail("toolchain cannot produce/load sm_120f code on GB10");
  }

  const auto& projections = member(json, "projection_bundles", "receipt");
  if (!projections.is_array() || projections.size() != 2) {
    fail("projection_bundles must contain w13 and w2");
  }
  std::set<std::string> projection_roles;
  for (std::size_t index = 0; index < projections.size(); ++index) {
    std::string role;
    auto projection = parse_projection(projections[index], index, root, role);
    if (!projection_roles.emplace(role).second) {
      fail("projection_bundles contains duplicate roles");
    }
    if (role == "w13") {
      result.w13 = std::move(projection);
    } else if (role == "w2") {
      result.w2 = std::move(projection);
    } else {
      fail("projection_bundles contains an unknown role");
    }
  }
  if (result.w13.root.empty() || result.w2.root.empty()) {
    fail("projection_bundles is missing w13 or w2");
  }

  const auto& artifacts = member(json, "artifacts", "receipt");
  if (!artifacts.is_array() || artifacts.size() != kArtifactRoles.size()) {
    fail("artifacts must contain the exact routed evidence set");
  }
  std::set<std::string> roles;
  std::set<std::string> files;
  for (std::size_t index = 0; index < artifacts.size(); ++index) {
    auto parsed = parse_artifact(artifacts[index], index);
    if (!roles.emplace(parsed.role).second ||
        !files.emplace(parsed.file).second) {
      fail("artifacts contain a duplicate role or filename");
    }
    result.artifacts.push_back(std::move(parsed));
  }
  for (const auto role : kArtifactRoles) {
    if (!roles.contains(std::string(role))) {
      fail("artifacts are missing required role: " + std::string(role));
    }
  }

  const auto& glue = member(json, "glue", "receipt");
  require_exact_keys(glue, {"kernels"}, "glue");
  const auto& kernels = member(glue, "kernels", "glue");
  if (!kernels.is_array() || kernels.size() != kGlueRoles.size()) {
    fail("glue kernel set differs");
  }
  for (std::size_t index = 0; index < kernels.size(); ++index) {
    auto parsed = parse_glue_kernel(kernels[index], index);
    if (parsed.role != kGlueRoles[index] ||
        parsed.symbol != kGlueSymbols[index] ||
        parsed.grid != kGlueGrids[index] ||
        parsed.block != kGlueBlocks[index] ||
        parsed.dynamic_smem_bytes != 0) {
      fail("glue kernel receipt differs at index " + std::to_string(index));
    }
    result.glue_kernels.push_back(std::move(parsed));
  }

  constexpr auto workspace_layout = RoutedM1WorkspaceLayout::frozen();
  const auto& workspace = member(json, "workspace", "receipt");
  require_exact_keys(workspace, {"layout_id", "bytes", "alignment"},
                     "workspace");
  result.workspace_bytes = uint_member(workspace, "bytes", "workspace");
  result.workspace_alignment =
      uint_member(workspace, "alignment", "workspace");
  if (string_member(workspace, "layout_id", "workspace") !=
          "glm-moe-dsa-routed-m1-workspace-v1" ||
      result.workspace_bytes != workspace_layout.bytes ||
      result.workspace_alignment != workspace_layout.alignment) {
    fail("workspace differs from the frozen routed M=1 layout");
  }

  const auto& expert = member(json, "expert_block", "receipt");
  require_exact_keys(expert, {"layout_id", "bytes", "alignment"},
                     "expert_block");
  if (string_member(expert, "layout_id", "expert_block") !=
          "glm-moe-dsa-fp8-four-view-block-v1" ||
      uint_member(expert, "bytes", "expert_block") != 38043648 ||
      uint_member(expert, "alignment", "expert_block") != 4096) {
    fail("expert_block differs from the frozen four-view layout");
  }

  const auto& oracle = member(json, "oracle", "receipt");
  require_exact_keys(oracle,
                     {"model_id", "revision", "layer_id", "expert_ids",
                      "package_index_sha256", "pack_sha256",
                      "fixed_input_id"},
                     "oracle");
  const auto expert_ids = integer_array<std::uint32_t, 8>(
      member(oracle, "expert_ids", "oracle"), "oracle.expert_ids", true);
  result.oracle = {
      uint32_member(oracle, "layer_id", "oracle", true),
      expert_ids,
      digest_member(oracle, "package_index_sha256", "oracle"),
      digest_member(oracle, "pack_sha256", "oracle"),
      string_member(oracle, "fixed_input_id", "oracle"),
  };
  if (string_member(oracle, "model_id", "oracle") != "zai-org/GLM-5.3" ||
      string_member(oracle, "revision", "oracle") != kModelRevision ||
      result.oracle.layer_id != 3 ||
      expert_ids != std::array{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U} ||
      result.oracle.fixed_input_id != "affine-mod257-qdiv64-bf16-v1") {
    fail("oracle identity differs from the bounded eight-Expert gate");
  }

  const auto& numerical = member(json, "numerical_gate", "receipt");
  require_exact_keys(numerical, {"cosine_min", "normalized_rmse_max"},
                     "numerical_gate");
  result.numerical_gate = {
      number_member(numerical, "cosine_min", "numerical_gate"),
      number_member(numerical, "normalized_rmse_max", "numerical_gate"),
  };
  if (result.numerical_gate.cosine_min != 0.9999 ||
      result.numerical_gate.normalized_rmse_max != 0.01) {
    fail("numerical gate must remain cosine>=0.9999 and NRMSE<=0.01");
  }

  const auto& online = member(json, "online_contract", "receipt");
  require_exact_keys(online,
                     {"python", "pytorch", "vllm_runtime", "jit",
                      "weight_repack", "launch_time_allocation"},
                     "online_contract");
  for (const auto key : {"python", "pytorch", "vllm_runtime", "jit",
                         "weight_repack", "launch_time_allocation"}) {
    if (bool_member(online, key, "online_contract")) {
      fail(std::string("online_contract.") + key + " must be false");
    }
  }

  result.launch_recipe_sha256 =
      digest_member(json, "launch_recipe_sha256", "receipt");
  if (compute_routed_launch_recipe_sha256(json) !=
      result.launch_recipe_sha256) {
    fail("routed launch recipe SHA-256 differs");
  }

  for (const auto& artifact : result.artifacts) {
    if (artifact.bytes > kMaximumArtifactBytes) {
      fail("artifact exceeds bounded routed evidence size: " + artifact.role);
    }
    // Keep the complete metadata and child bindings, not their offline Oracle
    // files. Launch operands are supplied by the caller's device buffers.
    if (purpose == ValidationPurpose::execution &&
        std::find(kExecutionArtifactRoles.begin(), kExecutionArtifactRoles.end(),
                  artifact.role) == kExecutionArtifactRoles.end()) {
      continue;
    }
    const auto payload = read_file(root / artifact.file, artifact.bytes);
    if (payload.size() != artifact.bytes || sha256(payload) != artifact.sha256) {
      fail("artifact SHA-256/size differs: " + artifact.role);
    }
  }
  return result;
}
}  // namespace

RoutedM1Receipt load_and_validate_routed_receipt(
    const std::filesystem::path& bundle_root) {
  return load_routed_receipt(bundle_root, ValidationPurpose::offline_evidence);
}

RoutedM1Receipt load_and_validate_routed_execution_receipt(
    const std::filesystem::path& bundle_root) {
  return load_routed_receipt(bundle_root, ValidationPurpose::execution);
}

std::vector<std::byte> read_verified_routed_artifact(
    const RoutedM1Receipt& receipt, const std::string_view role) {
  const auto iterator =
      std::find_if(receipt.artifacts.begin(), receipt.artifacts.end(),
                   [role](const RoutedArtifact& artifact) {
                     return artifact.role == role;
                   });
  if (iterator == receipt.artifacts.end()) {
    fail("routed receipt does not contain artifact role: " +
         std::string(role));
  }
  const auto payload =
      read_file(receipt.bundle_root / iterator->file, iterator->bytes);
  if (payload.size() != iterator->bytes || sha256(payload) != iterator->sha256) {
    fail("artifact SHA-256/size differs during activation: " +
         std::string(role));
  }
  return payload;
}

}  // namespace mirage::backends::deepgemm_aot::routed
