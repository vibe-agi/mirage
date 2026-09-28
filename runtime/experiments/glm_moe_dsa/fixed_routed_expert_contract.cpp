#include "fixed_routed_expert_contract.hpp"

#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"
#include "sha256.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mirage::experiments::glm_moe_dsa {
namespace {

using Json = nlohmann::json;
using plugins::glm_moe_dsa::decode_workspace_bytes;
using plugins::glm_moe_dsa::expert_block_alignment;
using plugins::glm_moe_dsa::expert_block_bytes;
using plugins::glm_moe_dsa::hidden_size;
using plugins::glm_moe_dsa::package_workspace_bytes_per_token;
using plugins::glm_moe_dsa::routed_expert_count;
using plugins::glm_moe_dsa::routed_expert_kernel_id;
using plugins::glm_moe_dsa::routed_expert_quantization_id;
using plugins::glm_moe_dsa::routed_expert_target_sm;
using plugins::glm_moe_dsa::routed_top_k;

constexpr char kModelId[] = "zai-org/GLM-5.3";
constexpr char kRevision[] =
    "187fb9fff6319062325ff825627ef6db084d9bc6";
constexpr char kConfigSha256[] =
    "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69";
constexpr char kSourceLayoutSha256[] =
    "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb";
constexpr char kPackageKind[] = "mirage-expert-execution-package";
constexpr char kScope[] = "routed-experts";
constexpr char kCompilerId[] =
    "mirage-glm-moe-dsa-fp8-deepgemm-compiler-v1";
constexpr char kWorkspaceLayout[] =
    "deepgemm-dynamic-fp8-group128-v1";

struct ExpectedView {
  const char* role;
  const char* dtype;
  std::uint64_t offset;
  std::uint64_t bytes;
  std::array<std::int64_t, 2> shape;
  std::array<std::int64_t, 2> strides;
};

constexpr std::array<ExpectedView, 4> kExpectedViews{{
    {"w13_weight", "F8_E4M3", 0, 25'165'824, {4'096, 6'144},
     {6'144, 1}},
    {"w13_weight_scale_inv", "I32", 25'165'824, 196'608,
     {4'096, 12}, {1, 4'096}},
    {"w2_weight", "F8_E4M3", 25'362'432, 12'582'912,
     {6'144, 2'048}, {2'048, 1}},
    {"w2_weight_scale_inv", "I32", 37'945'344, 98'304,
     {6'144, 4}, {1, 6'144}},
}};

struct ParsedBlock {
  std::uint32_t layer_id;
  std::uint32_t expert_id;
  std::uint64_t pack_offset;
  std::size_t block_bytes;
  std::string sha256;
};

[[noreturn]] void fail(const std::string& message) {
  throw HarnessContractError(message);
}

const Json& member(const Json& object, const char* name,
                   const std::string& location) {
  if (!object.is_object()) fail(location + " must be an object");
  const auto found = object.find(name);
  if (found == object.end()) fail(location + "." + name + " is missing");
  return *found;
}

std::string string_member(const Json& object, const char* name,
                          const std::string& location) {
  const auto& value = member(object, name, location);
  if (!value.is_string()) fail(location + "." + name + " must be a string");
  return value.get<std::string>();
}

std::uint64_t integer_member(const Json& object, const char* name,
                             const std::string& location) {
  const auto& value = member(object, name, location);
  if (!(value.is_number_unsigned() || value.is_number_integer()) ||
      value.is_boolean()) {
    fail(location + "." + name + " must be a non-negative integer");
  }
  if (value.is_number_integer()) {
    const auto signed_value = value.get<std::int64_t>();
    if (signed_value < 0) {
      fail(location + "." + name + " must be a non-negative integer");
    }
    return static_cast<std::uint64_t>(signed_value);
  }
  return value.get<std::uint64_t>();
}

std::uint32_t uint32_member(const Json& object, const char* name,
                            const std::string& location) {
  const auto value = integer_member(object, name, location);
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    fail(location + "." + name + " exceeds uint32");
  }
  return static_cast<std::uint32_t>(value);
}

std::size_t size_member(const Json& object, const char* name,
                        const std::string& location) {
  const auto value = integer_member(object, name, location);
  if (value > std::numeric_limits<std::size_t>::max()) {
    fail(location + "." + name + " exceeds size_t");
  }
  return static_cast<std::size_t>(value);
}

void require_string(const Json& object, const char* name,
                    const std::string_view expected,
                    const std::string& location) {
  if (string_member(object, name, location) != expected) {
    fail(location + "." + name + " differs from the pinned Target contract");
  }
}

bool is_digest(const std::string_view value) noexcept {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](const char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

std::string digest_member(const Json& object, const char* name,
                          const std::string& location) {
  auto value = string_member(object, name, location);
  if (!is_digest(value)) fail(location + "." + name + " is not a SHA-256");
  return value;
}

std::array<std::int64_t, 2> dimension_pair(const Json& object,
                                           const char* name,
                                           const std::string& location) {
  const auto& value = member(object, name, location);
  if (!value.is_array() || value.size() != 2) {
    fail(location + "." + name + " must contain two dimensions");
  }
  std::array<std::int64_t, 2> result{};
  for (std::size_t index = 0; index < result.size(); ++index) {
    const auto& item = value[index];
    if (!(item.is_number_unsigned() || item.is_number_integer()) ||
        item.is_boolean()) {
      fail(location + "." + name + " contains a non-integer");
    }
    const auto parsed = item.get<std::int64_t>();
    if (parsed <= 0) {
      fail(location + "." + name + " contains an invalid dimension");
    }
    result[index] = parsed;
  }
  return result;
}

void validate_view(const Json& view, const ExpectedView& expected,
                   const std::string& location) {
  require_string(view, "role", expected.role, location);
  require_string(view, "dtype", expected.dtype, location);
  if (integer_member(view, "block_offset", location) != expected.offset ||
      integer_member(view, "length", location) != expected.bytes ||
      dimension_pair(view, "shape", location) != expected.shape ||
      dimension_pair(view, "element_strides", location) != expected.strides) {
    fail(location + " differs from the pinned final CUDA operand layout");
  }
  static_cast<void>(digest_member(view, "sha256", location));
  const auto& sources = member(view, "sources", location);
  if (!sources.is_array() || sources.empty()) {
    fail(location + ".sources must retain source provenance");
  }
}

ParsedBlock parse_block(const Json& block, const std::size_t index,
                        const std::uint64_t expected_offset) {
  const auto location = "blocks[" + std::to_string(index) + "]";
  const auto layer_id = uint32_member(block, "layer_id", location);
  const auto expert_id = uint32_member(block, "expert_id", location);
  const auto pack_offset = integer_member(block, "pack_offset", location);
  const auto useful_bytes = size_member(block, "useful_bytes", location);
  const auto stored_bytes = size_member(block, "stored_bytes", location);
  const auto padding_bytes = size_member(block, "padding_bytes", location);
  if (pack_offset != expected_offset || pack_offset % expert_block_alignment != 0) {
    fail(location + " is not at the declared aligned package offset");
  }
  if (useful_bytes != expert_block_bytes || stored_bytes != expert_block_bytes ||
      padding_bytes != 0) {
    fail(location + " does not contain one complete final CUDA Expert Block");
  }
  const auto& views = member(block, "tensors", location);
  if (!views.is_array() || views.size() != kExpectedViews.size()) {
    fail(location + ".tensors does not contain the four final operands");
  }
  for (std::size_t view_index = 0; view_index < kExpectedViews.size();
       ++view_index) {
    validate_view(views[view_index], kExpectedViews[view_index],
                  location + ".tensors[" + std::to_string(view_index) + "]");
  }
  return ParsedBlock{layer_id, expert_id, pack_offset, stored_bytes,
                     digest_member(block, "sha256", location)};
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) fail("cannot open package index: " + path.string());
  std::ostringstream contents;
  contents << stream.rdbuf();
  if (!stream.good() && !stream.eof()) {
    fail("cannot read package index: " + path.string());
  }
  return contents.str();
}

std::string hex_digest(const std::array<std::byte, 32>& digest) {
  constexpr char digits[] = "0123456789abcdef";
  std::string output(digest.size() * 2, '0');
  for (std::size_t index = 0; index < digest.size(); ++index) {
    const auto value = std::to_integer<unsigned char>(digest[index]);
    output[index * 2] = digits[value >> 4U];
    output[index * 2 + 1] = digits[value & 0x0fU];
  }
  return output;
}

template <typename Value, std::size_t Size>
std::string bytes_sha256(const std::array<Value, Size>& values) {
  const auto bytes = std::as_bytes(std::span(values));
  return detail::sha256_hex(bytes);
}

TensorViewDescriptor package_view(const ExpectedView& view,
                                  const ScalarType dtype) noexcept {
  return TensorViewDescriptor{view.role,
                              static_cast<std::size_t>(view.offset),
                              static_cast<std::size_t>(view.bytes),
                              dtype,
                              2,
                              {view.shape[0], view.shape[1], 0, 0},
                              {view.strides[0], view.strides[1], 0, 0}};
}

RuntimeTensorDescriptorV1 runtime_tensor(const char* id, std::size_t bytes,
                                         ScalarType dtype,
                                         std::int64_t columns) noexcept {
  return RuntimeTensorDescriptorV1{id,
                                   bytes,
                                   dtype,
                                   2,
                                   {1, columns, 0, 0},
                                   {columns, 1, 0, 0}};
}

}  // namespace

FixedDescriptorBundle::FixedDescriptorBundle(
    const std::uint32_t layer_id) noexcept {
  package_views_[0] = package_view(kExpectedViews[0], ScalarType::fp8_e4m3);
  package_views_[1] = package_view(kExpectedViews[1], ScalarType::int32);
  package_views_[2] = package_view(kExpectedViews[2], ScalarType::fp8_e4m3);
  package_views_[3] = package_view(kExpectedViews[3], ScalarType::int32);
  package_ = PackageKernelDescriptor{
      routed_expert_kernel_id,
      routed_expert_target_sm,
      routed_expert_quantization_id,
      expert_block_bytes,
      package_workspace_bytes_per_token,
      package_views_.data(),
      package_views_.size(),
      expert_block_alignment,
      1,
  };

  inputs_[0] = runtime_tensor("fixed.hidden.bf16", hidden_size * 2,
                              ScalarType::bf16, hidden_size);
  inputs_[1] = runtime_tensor("fixed.route_ids.i32", routed_top_k * 4,
                              ScalarType::int32, routed_top_k);
  inputs_[2] = runtime_tensor("fixed.route_weights.f32", routed_top_k * 4,
                              ScalarType::fp32, routed_top_k);
  outputs_[0] = runtime_tensor("fixed.output.bf16", hidden_size * 2,
                               ScalarType::bf16, hidden_size);
  node_ = ResidentNodeDescriptorV1{
      "glm_moe_dsa.fixed_routed_expert_oracle.v1",
      routed_expert_kernel_id,
      routed_expert_target_sm,
      decode_workspace_bytes,
      256,
      inputs_.data(),
      inputs_.size(),
      outputs_.data(),
      outputs_.size(),
      nullptr,
      0,
      nullptr,
      0,
  };
  domain_ = RoutedDomainDescriptorV1{
      layer_id,
      0,
      static_cast<std::uint32_t>(routed_expert_count),
      routed_top_k,
  };
}

const char* evidence_gate_name(const EvidenceGate gate) noexcept {
  switch (gate) {
    case EvidenceGate::bounded_eight_distinct_experts:
      return "bounded-eight-distinct-experts";
    case EvidenceGate::weak_single_block_alias:
      return "weak-single-block-alias";
  }
  return "unknown";
}

PackageSelection validate_and_select_package(
    const Json& index, const std::filesystem::path& package_root,
    const std::string& package_index_sha256,
    const std::uint64_t observed_pack_bytes,
    const SelectionRequest& request) {
  try {
    if (!index.is_object()) fail("package index must be an object");
    if (integer_member(index, "schema_version", "package") != 1 ||
        integer_member(index, "kernel_plugin_abi", "package") !=
            kernel_plugin_abi_v1) {
      fail("package schema or Kernel Plugin ABI is not v1");
    }
    require_string(index, "package_kind", kPackageKind, "package");
    require_string(index, "scope", kScope, "package");
    require_string(index, "compiler_id", kCompilerId, "package");
    require_string(index, "model_id", kModelId, "package");
    require_string(index, "revision", kRevision, "package");
    require_string(index, "source_layout_sha256", kSourceLayoutSha256,
                   "package");
    require_string(index, "config_sha256", kConfigSha256, "package");
    require_string(index, "target_sm", routed_expert_target_sm, "package");
    require_string(index, "kernel_id", routed_expert_kernel_id, "package");
    require_string(index, "quantization_id", routed_expert_quantization_id,
                   "package");
    static_cast<void>(digest_member(index, "source_manifest_sha256", "package"));
    if (string_member(index, "owner", "package").empty()) {
      fail("package.owner must not be empty");
    }
    // Copy these small metadata nodes. GCC 13 correctly refuses to prove that
    // member() cannot return a reference related to its temporary location
    // argument under -Wdangling-reference, even though the implementation
    // returns an iterator into index. Keeping owned values also makes the
    // lifetime obvious at this trust boundary.
    const auto quantization = member(index, "quantization", "package");
    require_string(quantization, "method", "fp8", "package.quantization");
    const auto workspace = member(index, "workspace", "package");
    require_string(workspace, "layout_id", kWorkspaceLayout,
                   "package.workspace");
    if (integer_member(workspace, "max_tokens", "package.workspace") != 1 ||
        integer_member(workspace, "bytes_per_token", "package.workspace") !=
            package_workspace_bytes_per_token) {
      fail("package.workspace differs from the fixed decode contract");
    }
    const auto alignment = integer_member(index, "alignment", "package");
    const auto gap = integer_member(index, "pack_gap_bytes", "package");
    const auto slot = integer_member(index, "arena_slot_bytes", "package");
    const auto declared_pack_bytes =
        integer_member(index, "pack_bytes", "package");
    if (alignment != expert_block_alignment ||
        gap % expert_block_alignment != 0 || slot != expert_block_bytes ||
        declared_pack_bytes != observed_pack_bytes) {
      fail("package range/alignment differs from its observed data file");
    }
    const auto pack_sha256 = digest_member(index, "pack_sha256", "package");
    if (!is_digest(package_index_sha256)) {
      fail("observed package index identity is not a SHA-256");
    }

    const auto raw_blocks = member(index, "blocks", "package");
    if (!raw_blocks.is_array()) fail("package.blocks must be an array");
    const auto expected_blocks =
        request.weak_alias_source_expert.has_value() ? 1U : fixed_route_count;
    if (raw_blocks.size() != expected_blocks) {
      fail(request.weak_alias_source_expert.has_value()
               ? "weak alias gate requires an exactly one-Block package"
               : "strong bounded gate requires an exactly eight-Block package");
    }

    std::map<std::uint32_t, ParsedBlock> by_expert;
    std::uint64_t expected_offset = 0;
    std::uint64_t computed_data_bytes = 0;
    for (std::size_t block_index = 0; block_index < raw_blocks.size();
         ++block_index) {
      const auto parsed =
          parse_block(raw_blocks[block_index], block_index, expected_offset);
      if (parsed.layer_id != request.layer_id) {
        fail("selected package contains a Block from another layer");
      }
      if (!by_expert.emplace(parsed.expert_id, parsed).second) {
        fail("selected package contains a duplicate Expert coordinate");
      }
      if (parsed.pack_offset >
          std::numeric_limits<std::uint64_t>::max() - parsed.block_bytes) {
        fail("package Block range overflows uint64");
      }
      computed_data_bytes += parsed.block_bytes;
      expected_offset = parsed.pack_offset + parsed.block_bytes;
      if (block_index + 1 < raw_blocks.size()) {
        if (expected_offset > std::numeric_limits<std::uint64_t>::max() - gap) {
          fail("package gap range overflows uint64");
        }
        expected_offset += gap;
      }
    }
    const auto declared_data_bytes =
        integer_member(index, "data_bytes", "package");
    const auto declared_padding_bytes =
        integer_member(index, "padding_bytes", "package");
    const auto computed_padding_bytes =
        gap * (raw_blocks.empty() ? 0 : raw_blocks.size() - 1);
    if (computed_data_bytes != declared_data_bytes ||
        computed_padding_bytes != declared_padding_bytes ||
        expected_offset != declared_pack_bytes) {
      fail("package aggregate byte accounting differs");
    }

    std::array<bool, routed_expert_count> seen{};
    for (const auto expert_id : request.route_expert_ids) {
      if (expert_id >= routed_expert_count || seen[expert_id]) {
        fail("fixed route IDs must be distinct and within the routed domain");
      }
      seen[expert_id] = true;
    }

    PackageSelection result{
        package_root,
        package_root / "experts.pack",
        package_index_sha256,
        pack_sha256,
        declared_pack_bytes,
        request.layer_id,
        request.weak_alias_source_expert.has_value()
            ? EvidenceGate::weak_single_block_alias
            : EvidenceGate::bounded_eight_distinct_experts,
        request.weak_alias_source_expert.has_value() ? 1U : fixed_route_count,
        {},
    };
    for (std::size_t route = 0; route < fixed_route_count; ++route) {
      const auto source_expert = request.weak_alias_source_expert.value_or(
          request.route_expert_ids[route]);
      const auto found = by_expert.find(source_expert);
      if (found == by_expert.end()) {
        fail("selected source Expert is absent from the bounded package");
      }
      const auto& block = found->second;
      result.routes[route] = SelectedRouteBlock{
          route,
          request.route_expert_ids[route],
          source_expert,
          block.pack_offset,
          block.block_bytes,
          block.sha256,
          request.weak_alias_source_expert.has_value() ? 0U : route,
      };
    }
    return result;
  } catch (const HarnessContractError&) {
    throw;
  } catch (const Json::exception& error) {
    throw HarnessContractError(std::string("invalid package index JSON: ") +
                               error.what());
  }
}

PackageSelection load_and_select_package(
    const std::filesystem::path& package_root,
    const SelectionRequest& request) {
  std::error_code error;
  const auto canonical_root = std::filesystem::canonical(package_root, error);
  if (error) fail("cannot resolve package root: " + error.message());
  const auto index_path = canonical_root / "index.json";
  const auto pack_path = canonical_root / "experts.pack";
  if (!std::filesystem::is_regular_file(index_path, error) || error) {
    fail("package index is not a regular file");
  }
  if (!std::filesystem::is_regular_file(pack_path, error) || error) {
    fail("package data is not a regular file");
  }
  const auto index_payload = read_file(index_path);
  Json index;
  try {
    index = Json::parse(index_payload);
  } catch (const Json::parse_error& parse_error) {
    fail(std::string("invalid package index JSON: ") + parse_error.what());
  }
  const auto observed_pack_bytes = std::filesystem::file_size(pack_path, error);
  if (error) fail("cannot stat package data: " + error.message());
  return validate_and_select_package(
      index, canonical_root, detail::sha256_hex(index_payload),
      static_cast<std::uint64_t>(observed_pack_bytes), request);
}

FixedInputPayload make_fixed_input(const SelectionRequest& request) {
  if constexpr (std::endian::native != std::endian::little) {
    fail("fixed numerical fixture requires a little-endian host");
  }
  FixedInputPayload result{};
  for (std::size_t index = 0; index < result.hidden_bf16.size(); ++index) {
    const auto mixed = static_cast<int>((index * 73U + 19U) % 257U);
    const auto value = static_cast<float>(mixed - 128) / 64.0F;
    auto bits = std::bit_cast<std::uint32_t>(value);
    const auto round_to_even = (bits >> 16U) & 1U;
    bits += 0x7fffU + round_to_even;
    result.hidden_bf16[index] = static_cast<std::uint16_t>(bits >> 16U);
  }
  for (std::size_t index = 0; index < fixed_route_count; ++index) {
    if (request.route_expert_ids[index] >= routed_expert_count) {
      fail("fixed route ID is outside the routed domain");
    }
    result.route_ids[index] =
        static_cast<std::int32_t>(request.route_expert_ids[index]);
  }
  result.route_weights = {0.25F,     0.1875F, 0.15625F, 0.125F,
                          0.09375F, 0.078125F, 0.0625F,  0.046875F};
  result.hidden_sha256 = bytes_sha256(result.hidden_bf16);
  result.route_ids_sha256 = bytes_sha256(result.route_ids);
  result.route_weights_sha256 = bytes_sha256(result.route_weights);
  return result;
}

void verify_pack_integrity(const PackageSelection& selection) {
  if (!is_digest(selection.pack_sha256)) {
    fail("declared package data identity is not a SHA-256");
  }
  std::error_code error;
  const auto observed_bytes =
      std::filesystem::file_size(selection.pack_path, error);
  if (error || observed_bytes != selection.pack_bytes) {
    fail("package data size differs before CUDA activation");
  }
  std::ifstream stream(selection.pack_path, std::ios::binary);
  if (!stream) {
    fail("cannot open package data: " + selection.pack_path.string());
  }
  constexpr std::size_t chunk_bytes = 8U * 1024U * 1024U;
  std::vector<std::byte> buffer(chunk_bytes);
  detail::Sha256 digest;
  std::uint64_t remaining = selection.pack_bytes;
  while (remaining != 0) {
    const auto requested = static_cast<std::size_t>(
        std::min<std::uint64_t>(remaining, buffer.size()));
    stream.read(reinterpret_cast<char*>(buffer.data()),
                static_cast<std::streamsize>(requested));
    if (stream.gcount() != static_cast<std::streamsize>(requested)) {
      fail("short read while hashing package data");
    }
    digest.update(buffer.data(), requested);
    remaining -= requested;
  }
  if (hex_digest(digest.finish()) != selection.pack_sha256) {
    fail("package data SHA-256 differs before CUDA activation");
  }
}

}  // namespace mirage::experiments::glm_moe_dsa
