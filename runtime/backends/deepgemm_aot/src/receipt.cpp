#include "mirage/backends/deepgemm_aot/receipt.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <nlohmann/json.hpp>

#include "sha256.hpp"

namespace mirage::backends::deepgemm_aot {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kKind = "mirage-deepgemm-aot-launch-receipt";
constexpr std::string_view kW2OperationId =
    "deepgemm.fp8_e4m3.ue8m0.normal_nt.w2.m1.v1";
constexpr std::string_view kW13OperationId =
    "deepgemm.fp8_e4m3.ue8m0.normal_nt.w13.m1.v1";
constexpr std::string_view kVllmRevision =
    "487ecf187d3dfe74d2cf6119a92881dba403c219";
constexpr std::string_view kDeepGemmRevision =
    "8b1392b978f5a03c828dd1711090d7fb50958b8a";
constexpr std::string_view kCutlassRevision =
    "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8";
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
constexpr std::array<std::string_view, 10> kArtifactRoles{
    "kernel_source",      "kernel_cubin",    "input_bf16",
    "input_fp8",          "input_scale_i32", "expected_bf16",
    "build_log",          "deepgemm_license", "cutlass_license",
    "vllm_license"};
constexpr std::array<std::string_view, 5> kExecutionArtifactRoles{
    "kernel_source", "kernel_cubin", "deepgemm_license", "cutlass_license",
    "vllm_license"};
constexpr std::uint64_t kMaximumArtifactBytes = 512ULL * 1024ULL * 1024ULL;

[[noreturn]] void fail(const std::string& message) {
  throw ReceiptError(message);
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
  if (!value.is_string()) {
    fail(std::string(location) + "." + std::string(name) +
         " must be a string");
  }
  return value.get<std::string>();
}

bool bool_member(const Json& object, const std::string_view name,
                 const std::string_view location) {
  const auto& value = member(object, name, location);
  if (!value.is_boolean()) {
    fail(std::string(location) + "." + std::string(name) +
         " must be a boolean");
  }
  return value.get<bool>();
}

std::uint64_t uint_member(const Json& object, const std::string_view name,
                          const std::string_view location,
                          const bool allow_zero = false) {
  const auto& value = member(object, name, location);
  if (!value.is_number_unsigned() && !value.is_number_integer()) {
    fail(std::string(location) + "." + std::string(name) +
         " must be an integer");
  }
  std::uint64_t result{};
  if (value.is_number_integer() && !value.is_number_unsigned() &&
      value.get<std::int64_t>() < 0) {
    fail(std::string(location) + "." + std::string(name) +
         " must be a non-negative integer");
  }
  try {
    result = value.get<std::uint64_t>();
  } catch (const Json::exception&) {
    fail(std::string(location) + "." + std::string(name) +
         " must be a non-negative integer");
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

bool is_lower_sha256(const std::string_view value) {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](const char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

std::string digest_member(const Json& object, const std::string_view name,
                          const std::string_view location) {
  auto value = string_member(object, name, location);
  if (!is_lower_sha256(value)) {
    fail(std::string(location) + "." + std::string(name) +
         " must be a lowercase SHA-256");
  }
  return value;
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
    if ((!value[index].is_number_unsigned() &&
         !value[index].is_number_integer())) {
      fail(std::string(location) + " must contain integers");
    }
    std::uint64_t decoded{};
    if (value[index].is_number_integer() && !value[index].is_number_unsigned() &&
        value[index].get<std::int64_t>() < 0) {
      fail(std::string(location) + " must contain non-negative integers");
    }
    try {
      decoded = value[index].get<std::uint64_t>();
    } catch (const Json::exception&) {
      fail(std::string(location) + " must contain non-negative integers");
    }
    if ((!allow_zero && decoded == 0) ||
        decoded > std::numeric_limits<Element>::max()) {
      fail(std::string(location) + " contains an invalid integer");
    }
    result[index] = static_cast<Element>(decoded);
  }
  return result;
}

std::vector<std::byte> read_file(const std::filesystem::path& path,
                                 const std::uint64_t maximum_bytes) {
  std::error_code error;
  const auto status = std::filesystem::symlink_status(path, error);
  if (error || status.type() != std::filesystem::file_type::regular) {
    fail("bundle artifact is not a regular non-symlink file: " +
         path.filename().string());
  }
  const auto bytes = std::filesystem::file_size(path, error);
  if (error || bytes > maximum_bytes ||
      bytes > static_cast<std::uint64_t>(
                  std::numeric_limits<std::size_t>::max()) ||
      bytes > static_cast<std::uint64_t>(
                  std::numeric_limits<std::streamsize>::max())) {
    fail("bundle artifact has an invalid size: " + path.filename().string());
  }
  std::vector<std::byte> payload(static_cast<std::size_t>(bytes));
  std::ifstream stream(path, std::ios::binary);
  if (!stream ||
      (bytes != 0 &&
       !stream.read(reinterpret_cast<char*>(payload.data()),
                    static_cast<std::streamsize>(payload.size())))) {
    fail("cannot read bundle artifact: " + path.filename().string());
  }
  if (stream.peek() != std::char_traits<char>::eof()) {
    fail("bundle artifact changed while reading: " + path.filename().string());
  }
  return payload;
}

std::string sha256(const std::span<const std::byte> payload) {
  return mirage::detail::sha256_hex(payload);
}

std::string bytes_to_string(const std::span<const std::byte> payload) {
  return {reinterpret_cast<const char*>(payload.data()), payload.size()};
}

void require_value(const std::string_view observed,
                   const std::string_view expected,
                   const std::string_view location) {
  if (observed != expected) {
    fail(std::string(location) + " differs from the pinned contract");
  }
}

Artifact parse_artifact(const Json& value, const std::size_t index) {
  const auto location = "artifacts[" + std::to_string(index) + "]";
  require_exact_keys(value, {"role", "file", "bytes", "sha256"}, location);
  Artifact result{string_member(value, "role", location),
                  string_member(value, "file", location),
                  uint_member(value, "bytes", location, true),
                  digest_member(value, "sha256", location)};
  if (result.file.empty() || result.file == "." || result.file == ".." ||
      result.file.find('/') != std::string::npos ||
      result.file.find('\\') != std::string::npos) {
    fail(location + ".file must be a safe basename");
  }
  return result;
}

TmaRecipe parse_tma(const Json& value, const std::size_t index) {
  const auto location = "tma_descriptors[" + std::to_string(index) + "]";
  require_exact_keys(value,
                     {"name", "dtype", "rank", "global_dimensions",
                      "global_strides_bytes", "box_dimensions",
                      "element_strides", "interleave", "swizzle",
                      "l2_promotion", "oob_fill"},
                     location);
  if (uint32_member(value, "rank", location) != 2) {
    fail(location + ".rank must be 2");
  }
  return TmaRecipe{
      string_member(value, "name", location),
      string_member(value, "dtype", location),
      integer_array<std::uint64_t, 2>(member(value, "global_dimensions", location),
                                      location + ".global_dimensions"),
      integer_array<std::uint64_t, 1>(
          member(value, "global_strides_bytes", location),
          location + ".global_strides_bytes"),
      integer_array<std::uint32_t, 2>(member(value, "box_dimensions", location),
                                      location + ".box_dimensions"),
      integer_array<std::uint32_t, 2>(member(value, "element_strides", location),
                                      location + ".element_strides"),
      string_member(value, "interleave", location),
      string_member(value, "swizzle", location),
      string_member(value, "l2_promotion", location),
      string_member(value, "oob_fill", location)};
}

ExpertView parse_expert_view(const Json& value,
                             const std::string_view location) {
  require_exact_keys(value,
                     {"role", "offset", "bytes", "shape", "element_strides",
                      "dtype"},
                     location);
  return ExpertView{
      string_member(value, "role", location),
      uint_member(value, "offset", location, true),
      uint_member(value, "bytes", location),
      integer_array<std::uint64_t, 2>(member(value, "shape", location),
                                      std::string(location) + ".shape"),
      integer_array<std::uint64_t, 2>(member(value, "element_strides", location),
                                      std::string(location) +
                                          ".element_strides"),
      string_member(value, "dtype", location)};
}

std::string swizzle_name(const std::uint32_t bytes) {
  switch (bytes) {
    case 0:
      return "none";
    case 32:
      return "32b";
    case 64:
      return "64b";
    case 128:
      return "128b";
    default:
      fail("kernel config contains unsupported TMA swizzle");
  }
}

std::uint32_t swizzled_inner(const std::uint32_t mode_bytes,
                             const std::uint32_t element_bytes,
                             const std::uint32_t unswizzled) {
  return mode_bytes == 0 ? unswizzled : mode_bytes / element_bytes;
}

TmaRecipe make_tma(std::string name, std::string dtype,
                   const std::array<std::uint64_t, 2> global_dimensions,
                   const std::array<std::uint64_t, 1> global_strides_bytes,
                   const std::array<std::uint32_t, 2> box_dimensions,
                   std::string swizzle) {
  return TmaRecipe{std::move(name),
                   std::move(dtype),
                   global_dimensions,
                   global_strides_bytes,
                   box_dimensions,
                   {1, 1},
                   "none",
                   std::move(swizzle),
                   "256b",
                   "none"};
}

}  // namespace

std::string compute_launch_recipe_sha256(const Json& receipt_json) {
  try {
    const auto& kernel = receipt_json.at("kernel");
    const Json recipe{{"operation", receipt_json.at("operation")},
                      {"target", receipt_json.at("target")},
                      {"kernel_config", kernel.at("config")},
                      {"launch", kernel.at("launch")},
                      {"arguments", kernel.at("arguments")},
                      {"tma_descriptors",
                       receipt_json.at("tma_descriptors")},
                      {"expert_block", receipt_json.at("expert_block")},
                      {"workspace", receipt_json.at("workspace")}};
    return mirage::detail::sha256_hex(recipe.dump());
  } catch (const Json::exception& error) {
    throw ReceiptError(std::string("cannot canonicalize launch recipe: ") +
                       error.what());
  }
}

std::vector<TmaRecipe> expected_tma_recipes(const BundleReceipt& receipt) {
  const auto& operation = receipt.operation;
  const auto& config = receipt.kernel.config;
  const auto align_elements = [](const std::uint64_t value,
                                 const std::uint64_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
  };
  const auto scale_k =
      (operation.effective_k + operation.gran_k_a * 4U - 1U) /
      (operation.gran_k_a * 4U);
  const auto scale_k_b =
      (operation.effective_k + operation.gran_k_b * 4U - 1U) /
      (operation.gran_k_b * 4U);
  return {
      make_tma("a", "UINT8",
               {operation.effective_k, operation.effective_m},
               {operation.effective_k},
               {swizzled_inner(config.swizzle_a_bytes, 1, config.block_k),
                config.load_block_m},
               swizzle_name(config.swizzle_a_bytes)),
      make_tma("b", "UINT8",
               {operation.effective_k, operation.effective_n},
               {operation.effective_k},
               {swizzled_inner(config.swizzle_b_bytes, 1, config.block_k),
                config.load_block_n},
               swizzle_name(config.swizzle_b_bytes)),
      make_tma("sfa", "INT32",
               {align_elements(operation.effective_m, 4), scale_k},
               {align_elements(operation.effective_m, 4) * 4},
               {config.block_m, 1}, "none"),
      make_tma("sfb", "INT32",
               {align_elements(operation.effective_n, 4), scale_k_b},
               {align_elements(operation.effective_n, 4) * 4},
               {config.block_n, 1}, "none"),
      // Pinned DeepGEMM still constructs this descriptor for the AB-swap
      // strided-store path, although that epilogue does not issue a TMA store.
      make_tma("cd", "BF16",
               {operation.logical_n, operation.effective_m},
               {operation.logical_n * 2ULL},
               {swizzled_inner(config.swizzle_cd_bytes, 2, config.block_n),
                config.store_block_m},
               swizzle_name(config.swizzle_cd_bytes)),
  };
}

namespace {
enum class ValidationPurpose { offline_evidence, execution };

BundleReceipt load_bundle(const std::filesystem::path& bundle_root,
                          const ValidationPurpose purpose) {
  std::error_code error;
  const auto root_status = std::filesystem::symlink_status(bundle_root, error);
  if (error || root_status.type() != std::filesystem::file_type::directory) {
    fail("bundle root must be a non-symlink directory");
  }
  const auto canonical_root = std::filesystem::canonical(bundle_root, error);
  if (error) fail("cannot canonicalize bundle root");

  const auto receipt_bytes =
      read_file(canonical_root / "receipt.json", 4U * 1024U * 1024U);
  const auto digest_bytes = read_file(canonical_root / "receipt.sha256", 65);
  auto declared_digest = bytes_to_string(digest_bytes);
  if (!declared_digest.empty() && declared_digest.back() == '\n') {
    declared_digest.pop_back();
  }
  if (!is_lower_sha256(declared_digest) || sha256(receipt_bytes) != declared_digest) {
    fail("receipt SHA-256 differs");
  }

  Json json;
  try {
    json = Json::parse(bytes_to_string(receipt_bytes));
  } catch (const Json::exception& parse_error) {
    fail(std::string("invalid receipt JSON: ") + parse_error.what());
  }
  require_exact_keys(
      json,
      {"schema_version", "kind", "operation", "target", "upstream",
       "toolchain", "artifacts", "kernel", "tma_descriptors",
       "expert_block", "workspace", "numerical_gate", "online_contract"},
      "receipt");
  if (uint32_member(json, "schema_version", "receipt") != 1) {
    fail("receipt schema is not v1");
  }
  require_value(string_member(json, "kind", "receipt"), kKind,
                "receipt.kind");

  BundleReceipt result;
  result.bundle_root = canonical_root;

  const auto& operation = member(json, "operation", "receipt");
  require_exact_keys(operation,
                     {"id", "logical", "effective", "swap_ab",
                      "with_accumulation", "gran_k_a", "gran_k_b", "split_k",
                      "output_dtype"},
                     "operation");
  const auto operation_id = string_member(operation, "id", "operation");
  ProjectionKind projection{};
  if (operation_id == kW13OperationId) {
    projection = ProjectionKind::w13;
  } else if (operation_id == kW2OperationId) {
    projection = ProjectionKind::w2;
  } else {
    fail("operation.id differs from the pinned projection contracts");
  }
  const auto& logical = member(operation, "logical", "operation");
  const auto& effective = member(operation, "effective", "operation");
  require_exact_keys(logical, {"m", "n", "k"}, "operation.logical");
  require_exact_keys(effective, {"m", "n", "k"}, "operation.effective");
  result.operation = Operation{
      projection,
      uint32_member(logical, "m", "operation.logical"),
      uint32_member(logical, "n", "operation.logical"),
      uint32_member(logical, "k", "operation.logical"),
      uint32_member(effective, "m", "operation.effective"),
      uint32_member(effective, "n", "operation.effective"),
      uint32_member(effective, "k", "operation.effective"),
      uint32_member(operation, "gran_k_a", "operation"),
      uint32_member(operation, "gran_k_b", "operation")};
  const bool expected_shape =
      result.operation.logical_m == 1 &&
      result.operation.effective_n == 1 &&
      ((projection == ProjectionKind::w13 &&
        result.operation.logical_n == 4096 &&
        result.operation.logical_k == 6144 &&
        result.operation.effective_m == 4096 &&
        result.operation.effective_k == 6144) ||
       (projection == ProjectionKind::w2 &&
        result.operation.logical_n == 6144 &&
        result.operation.logical_k == 2048 &&
        result.operation.effective_m == 6144 &&
        result.operation.effective_k == 2048));
  if (!expected_shape ||
      result.operation.gran_k_a != 128 ||
      result.operation.gran_k_b != 128 ||
      !bool_member(operation, "swap_ab", "operation") ||
      bool_member(operation, "with_accumulation", "operation") ||
      uint32_member(operation, "split_k", "operation") != 1 ||
      string_member(operation, "output_dtype", "operation") != "BF16") {
    fail("operation shape/split_k differs from the fixed M=1 projection gate");
  }

  const auto& target = member(json, "target", "receipt");
  require_exact_keys(target,
                     {"binary_arch", "elf_arch", "embedded_ptx",
                      "device_compute_capability", "num_sms", "tc_util"},
                     "target");
  const auto capability = integer_array<std::uint32_t, 2>(
      member(target, "device_compute_capability", "target"),
      "target.device_compute_capability", true);
  result.target = Target{string_member(target, "binary_arch", "target"),
                         string_member(target, "elf_arch", "target"),
                         bool_member(target, "embedded_ptx", "target"),
                         capability[0], capability[1],
                         uint32_member(target, "num_sms", "target"),
                         uint32_member(target, "tc_util", "target")};
  if (result.target.binary_arch != "sm_120f" ||
      result.target.elf_arch != "sm_120" || result.target.embedded_ptx ||
      capability != std::array{12U, 1U} ||
      result.target.tc_util > 100) {
    fail("target differs from sm_120f-family binary on GB10/sm_121");
  }

  const auto& upstream = member(json, "upstream", "receipt");
  require_exact_keys(upstream,
                     {"vllm_revision", "deepgemm_revision", "cutlass_revision",
                      "deepgemm_extension_sha256", "vllm_wrapper_sha256",
                      "vllm_quantizer_sha256", "reference_image_id"},
                     "upstream");
  require_value(string_member(upstream, "vllm_revision", "upstream"),
                kVllmRevision, "upstream.vllm_revision");
  require_value(string_member(upstream, "deepgemm_revision", "upstream"),
                kDeepGemmRevision, "upstream.deepgemm_revision");
  require_value(string_member(upstream, "cutlass_revision", "upstream"),
                kCutlassRevision, "upstream.cutlass_revision");
  static_cast<void>(digest_member(upstream, "deepgemm_extension_sha256",
                                  "upstream"));
  static_cast<void>(
      digest_member(upstream, "vllm_wrapper_sha256", "upstream"));
  static_cast<void>(
      digest_member(upstream, "vllm_quantizer_sha256", "upstream"));
  require_value(
      string_member(upstream, "reference_image_id", "upstream"),
      "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa",
      "upstream.reference_image_id");

  const auto& toolchain = member(json, "toolchain", "receipt");
  require_exact_keys(toolchain,
                     {"nvcc_version", "cuda_toolkit_version",
                      "driver_version_at_build", "online_minimum_driver_version",
                      "compiler_command_sha256"},
                     "toolchain");
  result.toolchain = Toolchain{
      string_member(toolchain, "nvcc_version", "toolchain"),
      uint32_member(toolchain, "cuda_toolkit_version", "toolchain"),
      uint32_member(toolchain, "driver_version_at_build", "toolchain"),
      uint32_member(toolchain, "online_minimum_driver_version", "toolchain"),
      digest_member(toolchain, "compiler_command_sha256", "toolchain")};
  if (result.toolchain.cuda_toolkit_version < 12090 ||
      result.toolchain.online_minimum_driver_version < 12090 ||
      result.toolchain.nvcc_version.empty()) {
    fail("toolchain cannot produce/load sm_120f DeepGEMM on GB10");
  }

  const auto& artifacts = member(json, "artifacts", "receipt");
  if (!artifacts.is_array() || artifacts.size() != kArtifactRoles.size()) {
    fail("artifacts must contain the exact AOT evidence set");
  }
  std::set<std::string> roles;
  std::set<std::string> files;
  for (std::size_t index = 0; index < artifacts.size(); ++index) {
    auto artifact = parse_artifact(artifacts[index], index);
    if (!roles.emplace(artifact.role).second ||
        !files.emplace(artifact.file).second) {
      fail("artifacts contain a duplicate role or filename");
    }
    result.artifacts.push_back(std::move(artifact));
  }
  for (const auto role : kArtifactRoles) {
    if (!roles.contains(std::string(role))) {
      fail("artifacts are missing required role: " + std::string(role));
    }
  }
  const auto artifact_bytes = [&result](const std::string_view role) {
    const auto found = std::find_if(
        result.artifacts.begin(), result.artifacts.end(),
        [role](const Artifact& artifact) { return artifact.role == role; });
    if (found == result.artifacts.end()) {
      fail("artifacts are missing required fixed tensor: " +
           std::string(role));
    }
    return found->bytes;
  };
  const auto scale_columns =
      (static_cast<std::uint64_t>(result.operation.logical_k) + 511U) / 512U;
  if (artifact_bytes("input_bf16") !=
          static_cast<std::uint64_t>(result.operation.logical_k) * 2U ||
      artifact_bytes("input_fp8") != result.operation.logical_k ||
      artifact_bytes("input_scale_i32") != scale_columns * 4U * 4U ||
      artifact_bytes("expected_bf16") !=
          static_cast<std::uint64_t>(result.operation.logical_n) * 2U) {
    fail("fixed numerical artifact extents differ from the TMA-safe projection");
  }

  const auto& kernel = member(json, "kernel", "receipt");
  require_exact_keys(kernel,
                     {"symbol", "config", "launch", "arguments",
                      "launch_recipe_sha256"},
                     "kernel");
  const auto& config = member(kernel, "config", "kernel");
  require_exact_keys(config,
                     {"block_m", "block_n", "block_k", "load_block_m",
                      "load_block_n", "store_block_m", "num_stages",
                      "swizzle_a_bytes", "swizzle_b_bytes",
                      "swizzle_cd_bytes"},
                     "kernel.config");
  result.kernel.config = KernelConfig{
      uint32_member(config, "block_m", "kernel.config"),
      uint32_member(config, "block_n", "kernel.config"),
      uint32_member(config, "block_k", "kernel.config"),
      uint32_member(config, "load_block_m", "kernel.config"),
      uint32_member(config, "load_block_n", "kernel.config"),
      uint32_member(config, "store_block_m", "kernel.config"),
      uint32_member(config, "num_stages", "kernel.config"),
      uint32_member(config, "swizzle_a_bytes", "kernel.config", true),
      uint32_member(config, "swizzle_b_bytes", "kernel.config", true),
      uint32_member(config, "swizzle_cd_bytes", "kernel.config", true)};
  static_cast<void>(swizzle_name(result.kernel.config.swizzle_a_bytes));
  static_cast<void>(swizzle_name(result.kernel.config.swizzle_b_bytes));
  static_cast<void>(swizzle_name(result.kernel.config.swizzle_cd_bytes));
  if (result.kernel.config.swizzle_cd_bytes != 0 ||
      result.kernel.config.load_block_m != result.kernel.config.block_m ||
      result.kernel.config.load_block_n != result.kernel.config.block_n) {
    fail("kernel.config differs from the DeepGEMM AB-swap storage contract");
  }

  const auto& launch = member(kernel, "launch", "kernel");
  require_exact_keys(launch,
                     {"grid", "block", "dynamic_smem_bytes", "cluster",
                      "programmatic_stream_serialization"},
                     "kernel.launch");
  const auto grid = integer_array<std::uint32_t, 3>(
      member(launch, "grid", "kernel.launch"), "kernel.launch.grid");
  const auto block = integer_array<std::uint32_t, 3>(
      member(launch, "block", "kernel.launch"), "kernel.launch.block");
  const auto cluster = integer_array<std::uint32_t, 3>(
      member(launch, "cluster", "kernel.launch"), "kernel.launch.cluster");
  result.kernel.launch = LaunchGeometry{
      grid[0],
      grid[1],
      grid[2],
      block[0],
      block[1],
      block[2],
      uint32_member(launch, "dynamic_smem_bytes", "kernel.launch", true),
      cluster[0],
      cluster[1],
      cluster[2],
      bool_member(launch, "programmatic_stream_serialization",
                  "kernel.launch")};
  if (grid != std::array{result.target.num_sms, 1U, 1U} ||
      block != std::array{384U, 1U, 1U} ||
      cluster != std::array{1U, 1U, 1U}) {
    fail("kernel.launch geometry differs from pinned DeepGEMM");
  }
  result.kernel.symbol = string_member(kernel, "symbol", "kernel");
  result.kernel.launch_recipe_sha256 =
      digest_member(kernel, "launch_recipe_sha256", "kernel");
  if (result.kernel.symbol.empty()) fail("kernel.symbol must not be empty");

  const auto& arguments = member(kernel, "arguments", "kernel");
  if (!arguments.is_array() || arguments.size() != kArgumentNames.size()) {
    fail("kernel.arguments differs from the 18-argument DeepGEMM ABI");
  }
  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const auto location = "kernel.arguments[" + std::to_string(index) + "]";
    require_exact_keys(arguments[index], {"name", "type"}, location);
    if (string_member(arguments[index], "name", location) !=
            kArgumentNames[index] ||
        string_member(arguments[index], "type", location) !=
            kArgumentTypes[index]) {
      fail("kernel.arguments differs at index " + std::to_string(index));
    }
  }

  const auto& raw_tma = member(json, "tma_descriptors", "receipt");
  if (!raw_tma.is_array() || raw_tma.size() != 5) {
    fail("TMA descriptor set must contain five recipes");
  }
  for (std::size_t index = 0; index < raw_tma.size(); ++index) {
    result.tma.push_back(parse_tma(raw_tma[index], index));
  }

  const auto& block_json = member(json, "expert_block", "receipt");
  require_exact_keys(block_json,
                     {"bytes", "alignment", "weight", "scale",
                      "oracle_coordinate"},
                     "expert_block");
  const auto& oracle =
      member(block_json, "oracle_coordinate", "expert_block");
  require_exact_keys(oracle,
                     {"model_id", "revision", "layer_id", "expert_id",
                      "block_sha256"},
                     "expert_block.oracle_coordinate");
  result.expert_block = ExpertBlock{
      uint_member(block_json, "bytes", "expert_block"),
      uint_member(block_json, "alignment", "expert_block"),
      parse_expert_view(member(block_json, "weight", "expert_block"),
                        "expert_block.weight"),
      parse_expert_view(member(block_json, "scale", "expert_block"),
                        "expert_block.scale"),
      string_member(oracle, "model_id", "expert_block.oracle_coordinate"),
      string_member(oracle, "revision", "expert_block.oracle_coordinate"),
      uint32_member(oracle, "layer_id", "expert_block.oracle_coordinate", true),
      uint32_member(oracle, "expert_id", "expert_block.oracle_coordinate", true),
      digest_member(oracle, "block_sha256",
                    "expert_block.oracle_coordinate")};
  const auto& expert = result.expert_block;
  const bool expected_views =
      expert.bytes == 38043648 && expert.alignment == 4096 &&
      expert.weight.dtype == "F8_E4M3" && expert.scale.dtype == "I32" &&
      ((projection == ProjectionKind::w13 &&
        expert.weight.role == "w13_weight" && expert.weight.offset == 0 &&
        expert.weight.bytes == 25165824 &&
        expert.weight.shape == std::array<std::uint64_t, 2>{4096, 6144} &&
        expert.weight.element_strides ==
            std::array<std::uint64_t, 2>{6144, 1} &&
        expert.scale.role == "w13_weight_scale_inv" &&
        expert.scale.offset == 25165824 && expert.scale.bytes == 196608 &&
        expert.scale.shape == std::array<std::uint64_t, 2>{4096, 12} &&
        expert.scale.element_strides ==
            std::array<std::uint64_t, 2>{1, 4096}) ||
       (projection == ProjectionKind::w2 &&
        expert.weight.role == "w2_weight" &&
        expert.weight.offset == 25362432 &&
        expert.weight.bytes == 12582912 &&
        expert.weight.shape == std::array<std::uint64_t, 2>{6144, 2048} &&
        expert.weight.element_strides ==
            std::array<std::uint64_t, 2>{2048, 1} &&
        expert.scale.role == "w2_weight_scale_inv" &&
        expert.scale.offset == 37945344 && expert.scale.bytes == 98304 &&
        expert.scale.shape == std::array<std::uint64_t, 2>{6144, 4} &&
        expert.scale.element_strides ==
            std::array<std::uint64_t, 2>{1, 6144}));
  if (!expected_views ||
      expert.oracle_model_id != "zai-org/GLM-5.3" ||
      expert.oracle_revision !=
          "187fb9fff6319062325ff825627ef6db084d9bc6" ||
      expert.oracle_layer_id != 3 ||
      expert.weight.offset + expert.weight.bytes > expert.bytes ||
      expert.scale.offset + expert.scale.bytes > expert.bytes) {
    fail("expert_block differs from the frozen CUDA-ready projection views");
  }

  const auto& workspace = member(json, "workspace", "receipt");
  require_exact_keys(workspace, {"bytes", "preallocated"}, "workspace");
  if (uint_member(workspace, "bytes", "workspace", true) != 0 ||
      !bool_member(workspace, "preallocated", "workspace")) {
    fail("workspace/split_k contract differs");
  }

  const auto& numerical = member(json, "numerical_gate", "receipt");
  require_exact_keys(numerical, {"cosine_min", "max_abs_max"},
                     "numerical_gate");
  result.numerical_gate =
      NumericalGate{number_member(numerical, "cosine_min", "numerical_gate"),
                    number_member(numerical, "max_abs_max", "numerical_gate")};
  if (result.numerical_gate.cosine_min != 0.9999 ||
      result.numerical_gate.max_abs_max != 0.01) {
    fail("numerical gate must remain cosine>=0.9999 and max_abs<=0.01");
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

  if (result.tma != expected_tma_recipes(result)) {
    fail("TMA recipes differ from pinned DeepGEMM descriptor construction");
  }
  if (compute_launch_recipe_sha256(json) !=
      result.kernel.launch_recipe_sha256) {
    fail("launch recipe SHA-256 differs");
  }

  for (const auto& artifact : result.artifacts) {
    if (artifact.bytes > kMaximumArtifactBytes) {
      fail("artifact exceeds the bounded AOT evidence size: " + artifact.role);
    }
    // All metadata (including full TMA footprints) was validated above.
    // Oracle payloads are offline evidence, never an execution dependency.
    if (purpose == ValidationPurpose::execution &&
        std::find(kExecutionArtifactRoles.begin(), kExecutionArtifactRoles.end(),
                  artifact.role) == kExecutionArtifactRoles.end()) {
      continue;
    }
    const auto payload = read_file(canonical_root / artifact.file,
                                   artifact.bytes);
    if (payload.size() != artifact.bytes || sha256(payload) != artifact.sha256) {
      fail("artifact SHA-256/size differs: " + artifact.role);
    }
  }
  return result;
}
}  // namespace

BundleReceipt load_and_validate_bundle(
    const std::filesystem::path& bundle_root) {
  return load_bundle(bundle_root, ValidationPurpose::offline_evidence);
}

BundleReceipt load_and_validate_execution_bundle(
    const std::filesystem::path& bundle_root) {
  return load_bundle(bundle_root, ValidationPurpose::execution);
}

std::vector<std::byte> read_verified_artifact(const BundleReceipt& receipt,
                                              const std::string_view role) {
  const auto iterator =
      std::find_if(receipt.artifacts.begin(), receipt.artifacts.end(),
                   [role](const Artifact& artifact) {
                     return artifact.role == role;
                   });
  if (iterator == receipt.artifacts.end()) {
    fail("receipt does not contain artifact role: " + std::string(role));
  }
  const auto payload = read_file(receipt.bundle_root / iterator->file,
                                 iterator->bytes);
  if (payload.size() != iterator->bytes || sha256(payload) != iterator->sha256) {
    fail("artifact SHA-256/size differs during activation: " +
         std::string(role));
  }
  return payload;
}

}  // namespace mirage::backends::deepgemm_aot
