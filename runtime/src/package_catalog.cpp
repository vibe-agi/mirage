#include "package_catalog.hpp"

#include "sha256.hpp"
#include "strict_json.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

namespace mirage::detail {
namespace {

using Json = nlohmann::json;

constexpr std::size_t manifest_limit = 8U * 1024U * 1024U;
constexpr std::size_t binding_limit = 1U * 1024U * 1024U;

struct PackageReference {
  std::string role;
  std::string owner;
  std::filesystem::path package_dir;
  std::filesystem::path binding_receipt;
  std::string package_sha256;
};

struct ParsedActivation {
  TargetIdentity target;
  std::vector<PackageReference> packages;
  ActivationSettings settings;
  std::optional<std::filesystem::path> prewarm_profile;
};

constexpr std::size_t profile_limit = 64U * 1024U * 1024U;

[[noreturn]] void fail(const RuntimeErrorCode code,
                       const std::string& message) {
  throw RuntimeError(code, message);
}

std::string read_bounded(const std::filesystem::path& path,
                         const std::size_t limit,
                         const RuntimeErrorCode code,
                         const std::string_view label) {
  UniqueFd descriptor(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  struct stat before{}, after{};
  if (descriptor.get() < 0 || ::fstat(descriptor.get(), &before) != 0 ||
      !S_ISREG(before.st_mode)) {
    fail(code, std::string(label) + " is not an available regular file");
  }
  if (before.st_size <= 0 || static_cast<std::uintmax_t>(before.st_size) > limit ||
      static_cast<std::uintmax_t>(before.st_size) > std::numeric_limits<std::size_t>::max()) {
    fail(code, std::string(label) + " size is out of range");
  }
  std::string result(static_cast<std::size_t>(before.st_size), '\0');
  std::size_t offset{};
  while (offset < result.size()) {
    const auto count = ::pread(descriptor.get(), result.data() + offset,
                                std::min(result.size() - offset, std::size_t{8 * 1024 * 1024}),
                                static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) fail(code, std::string(label) + " changed during read");
    offset += static_cast<std::size_t>(count);
  }
  if (::fstat(descriptor.get(), &after) != 0 ||
      before.st_dev != after.st_dev || before.st_ino != after.st_ino ||
      before.st_mode != after.st_mode || before.st_size != after.st_size ||
      before.st_uid != after.st_uid || before.st_gid != after.st_gid ||
      before.st_mtim.tv_sec != after.st_mtim.tv_sec || before.st_mtim.tv_nsec != after.st_mtim.tv_nsec ||
      before.st_ctim.tv_sec != after.st_ctim.tv_sec || before.st_ctim.tv_nsec != after.st_ctim.tv_nsec) {
    fail(code, std::string(label) + " changed during read");
  }
  return result;
}

Json parse_json(const std::string& payload, const RuntimeErrorCode code,
                const std::string_view label) {
  try {
    return parse_strict_json(payload);
  } catch (const std::invalid_argument& error) {
    fail(code, std::string(label) + ": " + error.what());
  } catch (const Json::exception& error) {
    fail(code, std::string("invalid ") + std::string(label) + ": " +
                   error.what());
  }
}

const Json& object_field(const Json& object, const char* field,
                         const RuntimeErrorCode code,
                         const std::string_view location) {
  if (!object.is_object()) {
    fail(code, std::string(location) + " must be an object");
  }
  const auto iterator = object.find(field);
  if (iterator == object.end()) {
    fail(code, std::string(location) + " is missing " + field);
  }
  return *iterator;
}

void exact_fields(const Json& object,
                  const std::initializer_list<std::string_view> expected,
                  const RuntimeErrorCode code,
                  const std::string_view location) {
  if (!object.is_object()) {
    fail(code, std::string(location) + " must be an object");
  }
  std::set<std::string_view> names(expected);
  for (const auto& [key, unused] : object.items()) {
    static_cast<void>(unused);
    if (!names.contains(key)) {
      fail(code, std::string(location) + " has unknown field " + key);
    }
    names.erase(key);
  }
  if (!names.empty()) {
    fail(code, std::string(location) + " is missing " +
                   std::string(*names.begin()));
  }
}

// Every required field, optional ones allowed, nothing else.
void known_fields(const Json& object,
                  const std::initializer_list<std::string_view> required,
                  const std::initializer_list<std::string_view> optional,
                  const RuntimeErrorCode code, const std::string_view location) {
  if (!object.is_object()) {
    fail(code, std::string(location) + " must be an object");
  }
  std::set<std::string_view> missing(required);
  const std::set<std::string_view> allowed(optional);
  for (const auto& [key, unused] : object.items()) {
    static_cast<void>(unused);
    if (missing.erase(key) == 0 && !allowed.contains(key)) {
      fail(code, std::string(location) + " has unknown field " + key);
    }
  }
  if (!missing.empty()) {
    fail(code, std::string(location) + " is missing " + std::string(*missing.begin()));
  }
}

std::string string_value(const Json& value, const RuntimeErrorCode code,
                         const std::string_view location,
                         const bool allow_empty = false) {
  if (!value.is_string()) {
    fail(code, std::string(location) + " must be a string");
  }
  const auto result = value.get<std::string>();
  if ((!allow_empty && result.empty()) || result.find('\0') != std::string::npos) {
    fail(code, std::string(location) + " is invalid");
  }
  return result;
}

std::string string_field(const Json& object, const char* field,
                         const RuntimeErrorCode code,
                         const std::string_view location,
                         const bool allow_empty = false) {
  return string_value(object_field(object, field, code, location), code,
                      std::string(location) + "." + field, allow_empty);
}

std::uint64_t unsigned_value(const Json& value, const RuntimeErrorCode code,
                             const std::string_view location,
                             const std::uint64_t maximum,
                             const bool positive = false) {
  std::uint64_t result = 0;
  try {
    if (value.is_number_unsigned()) {
      result = value.get<std::uint64_t>();
    } else if (value.is_number_integer()) {
      const auto signed_value = value.get<std::int64_t>();
      if (signed_value < 0) {
        fail(code, std::string(location) + " must not be negative");
      }
      result = static_cast<std::uint64_t>(signed_value);
    } else {
      fail(code, std::string(location) + " must be an integer");
    }
  } catch (const Json::exception&) {
    fail(code, std::string(location) + " integer is out of range");
  }
  if ((positive && result == 0) || result > maximum) {
    fail(code, std::string(location) + " integer is out of range");
  }
  return result;
}

std::uint64_t unsigned_field(const Json& object, const char* field,
                             const RuntimeErrorCode code,
                             const std::string_view location,
                             const std::uint64_t maximum =
                                 std::numeric_limits<std::uint64_t>::max(),
                             const bool positive = false) {
  return unsigned_value(object_field(object, field, code, location), code,
                        std::string(location) + "." + field, maximum, positive);
}

bool boolean_field(const Json& object, const char* field,
                   const RuntimeErrorCode code,
                   const std::string_view location) {
  const auto& value = object_field(object, field, code, location);
  if (!value.is_boolean()) {
    fail(code, std::string(location) + "." + field + " must be boolean");
  }
  return value.get<bool>();
}

std::string digest_value(const Json& value, const RuntimeErrorCode code,
                         const std::string_view location) {
  const auto digest = string_value(value, code, location);
  if (digest.size() != 64 ||
      std::any_of(digest.begin(), digest.end(), [](const char character) {
        return !(character >= '0' && character <= '9') &&
               !(character >= 'a' && character <= 'f');
      })) {
    fail(code, std::string(location) + " must be a lowercase SHA-256");
  }
  return digest;
}

std::string digest_field(const Json& object, const char* field,
                         const RuntimeErrorCode code,
                         const std::string_view location) {
  return digest_value(object_field(object, field, code, location), code,
                      std::string(location) + "." + field);
}

std::filesystem::path resolve_path(const std::filesystem::path& base,
                                   const std::string& value,
                                   const RuntimeErrorCode code,
                                   const std::string_view location) {
  auto path = std::filesystem::path(value);
  if (!path.is_absolute()) path = base / path;
  std::error_code error;
  auto resolved = std::filesystem::canonical(path, error);
  if (error) {
    fail(code, std::string(location) + " cannot be resolved: " +
                   error.message());
  }
  return resolved;
}

bool inside(const std::filesystem::path& child,
            const std::filesystem::path& parent) {
  auto child_iterator = child.begin();
  for (auto parent_iterator = parent.begin();
       parent_iterator != parent.end(); ++parent_iterator, ++child_iterator) {
    if (child_iterator == child.end() || *child_iterator != *parent_iterator) {
      return false;
    }
  }
  return true;
}

// Optional owner filter [begin, end) of Expert IDs; absent admits every ID.
std::pair<std::uint64_t, std::uint64_t> parse_expert_id_range(
    const Json& object, const std::string_view location) {
  constexpr std::uint64_t all = std::uint64_t{1} << 32U;
  if (!object.contains("expert_id_range")) return {0, all};
  const auto& value = object.at("expert_id_range");
  const auto where = std::string(location) + ".expert_id_range";
  if (!value.is_array() || value.size() != 2) {
    fail(RuntimeErrorCode::invalid_manifest, where + " must be [begin, end]");
  }
  const auto begin = unsigned_value(value[0], RuntimeErrorCode::invalid_manifest, where, all);
  const auto end = unsigned_value(value[1], RuntimeErrorCode::invalid_manifest, where, all);
  if (begin >= end) fail(RuntimeErrorCode::invalid_manifest, where + " is empty");
  return {begin, end};
}

ParsedActivation parse_activation(const std::filesystem::path& manifest_path) {
  const auto payload = read_bounded(manifest_path, manifest_limit,
                                    RuntimeErrorCode::invalid_manifest,
                                    "Activation Manifest");
  const auto root = parse_json(payload, RuntimeErrorCode::invalid_manifest,
                               "Activation Manifest");
  exact_fields(root,
               {"schema_version", "runtime_abi", "target", "packages",
                "arena", "io", "integrity"},
               RuntimeErrorCode::invalid_manifest, "Activation Manifest");
  if (unsigned_field(root, "schema_version",
                     RuntimeErrorCode::invalid_manifest,
                     "Activation Manifest", 1, true) != 1) {
    fail(RuntimeErrorCode::invalid_manifest,
         "unsupported Activation Manifest schema");
  }
  if (string_field(root, "runtime_abi", RuntimeErrorCode::invalid_manifest,
                   "Activation Manifest") != "mirage-package-runtime-v1") {
    fail(RuntimeErrorCode::invalid_manifest, "unsupported Runtime ABI");
  }

  const auto& target = object_field(root, "target",
                                    RuntimeErrorCode::invalid_manifest,
                                    "Activation Manifest");
  exact_fields(target,
               {"model_id", "revision", "source_layout_sha256", "target_sm"},
               RuntimeErrorCode::invalid_manifest, "Activation target");
  TargetIdentity identity{
      string_field(target, "model_id", RuntimeErrorCode::invalid_manifest,
                   "Activation target"),
      string_field(target, "revision", RuntimeErrorCode::invalid_manifest,
                   "Activation target", true),
      digest_field(target, "source_layout_sha256",
                   RuntimeErrorCode::invalid_manifest, "Activation target"),
      string_field(target, "target_sm", RuntimeErrorCode::invalid_manifest,
                   "Activation target")};

  const auto& arena = object_field(root, "arena",
                                   RuntimeErrorCode::invalid_manifest,
                                   "Activation Manifest");
  known_fields(arena, {"slots", "demand_slots"}, {"stream_slots", "expert_id_range"},
               RuntimeErrorCode::invalid_manifest, "Activation arena");
  const auto arena_slots = unsigned_field(
      arena, "slots", RuntimeErrorCode::invalid_manifest, "Activation arena",
      1U << 20U, true);
  const auto demand_slots = unsigned_field(
      arena, "demand_slots", RuntimeErrorCode::invalid_manifest,
      "Activation arena", 1U << 10U, true);
  const auto stream_slots =
      arena.contains("stream_slots")
          ? unsigned_field(arena, "stream_slots", RuntimeErrorCode::invalid_manifest,
                           "Activation arena", 1U << 20U)
          : 0;
  const auto id_range = parse_expert_id_range(arena, "Activation arena");

  const auto& io = object_field(root, "io", RuntimeErrorCode::invalid_manifest,
                                "Activation Manifest");
  known_fields(io,
               {"mode", "queue_depth", "prewarm_blocks",
                "register_files", "register_buffers"},
               {"prewarm_profile"}, RuntimeErrorCode::invalid_manifest, "Activation io");
  const auto mode = string_field(io, "mode", RuntimeErrorCode::invalid_manifest,
                                 "Activation io");
  IoMode io_mode{};
  if (mode == "direct-pread") {
    io_mode = IoMode::direct_pread;
  } else if (mode == "io-uring-direct") {
    io_mode = IoMode::io_uring_direct;
  } else {
    fail(RuntimeErrorCode::invalid_manifest, "unsupported Runtime I/O mode");
  }
  const auto queue_depth = unsigned_field(
      io, "queue_depth", RuntimeErrorCode::invalid_manifest, "Activation io",
      1U << 15U, true);
  const auto prewarm_blocks = unsigned_field(
      io, "prewarm_blocks", RuntimeErrorCode::invalid_manifest,
      "Activation io", arena_slots);
  const auto register_files = boolean_field(
      io, "register_files", RuntimeErrorCode::invalid_manifest, "Activation io");
  if (io_mode == IoMode::io_uring_direct && !register_files) {
    fail(RuntimeErrorCode::invalid_manifest,
         "io-uring-direct requires fixed-file registration");
  }
  const auto buffer_policy = string_field(
      io, "register_buffers", RuntimeErrorCode::invalid_manifest,
      "Activation io");
  BufferRegistration register_buffers{};
  if (buffer_policy == "required") {
    register_buffers = BufferRegistration::required;
  } else if (buffer_policy == "preferred") {
    register_buffers = BufferRegistration::preferred;
  } else if (buffer_policy == "disabled") {
    register_buffers = BufferRegistration::disabled;
  } else {
    fail(RuntimeErrorCode::invalid_manifest,
         "unsupported registered-buffer policy");
  }

  const auto& integrity = object_field(root, "integrity",
                                       RuntimeErrorCode::invalid_manifest,
                                       "Activation Manifest");
  exact_fields(integrity, {"activation", "fault"},
               RuntimeErrorCode::invalid_manifest, "Activation integrity");
  if (string_field(integrity, "activation",
                   RuntimeErrorCode::invalid_manifest,
                   "Activation integrity") != "verified-local-binding") {
    fail(RuntimeErrorCode::invalid_manifest,
         "unsupported activation integrity mode");
  }
  const auto fault_mode = string_field(integrity, "fault",
                                       RuntimeErrorCode::invalid_manifest,
                                       "Activation integrity");
  FaultIntegrity fault_integrity{};
  if (fault_mode == "retained-fd") {
    fault_integrity = FaultIntegrity::retained_fd;
  } else if (fault_mode == "sha256") {
    fault_integrity = FaultIntegrity::sha256;
  } else {
    fail(RuntimeErrorCode::invalid_manifest,
         "unsupported Fault integrity mode");
  }

  const auto& package_values = object_field(
      root, "packages", RuntimeErrorCode::invalid_manifest,
      "Activation Manifest");
  if (!package_values.is_array() || package_values.empty() ||
      package_values.size() > (1U << 16U)) {
    fail(RuntimeErrorCode::invalid_manifest,
         "Activation packages array is out of range");
  }
  const auto base = manifest_path.parent_path();
  std::vector<PackageReference> packages;
  packages.reserve(package_values.size());
  std::set<std::string> identities;
  for (std::size_t index = 0; index < package_values.size(); ++index) {
    const auto& value = package_values[index];
    const auto location = "Activation packages[" + std::to_string(index) + "]";
    exact_fields(value,
                 {"role", "owner", "package_dir", "binding_receipt",
                  "package_sha256"},
                 RuntimeErrorCode::invalid_manifest, location);
    const auto role = string_field(value, "role",
                                   RuntimeErrorCode::invalid_manifest, location);
    if (role != "routed-experts") {
      fail(RuntimeErrorCode::invalid_manifest,
           "unsupported Activation Package role");
    }
    const auto identity_digest = digest_field(
        value, "package_sha256", RuntimeErrorCode::invalid_manifest, location);
    if (!identities.insert(identity_digest).second) {
      fail(RuntimeErrorCode::invalid_manifest,
           "Activation Manifest repeats a Package Identity");
    }
    packages.push_back(PackageReference{
        role,
        string_field(value, "owner", RuntimeErrorCode::invalid_manifest,
                     location),
        resolve_path(
            base,
            string_field(value, "package_dir",
                         RuntimeErrorCode::invalid_manifest, location),
            RuntimeErrorCode::invalid_manifest, location + ".package_dir"),
        resolve_path(
            base,
            string_field(value, "binding_receipt",
                         RuntimeErrorCode::invalid_manifest, location),
            RuntimeErrorCode::invalid_manifest, location + ".binding_receipt"),
        identity_digest});
  }
  const ActivationSettings settings{static_cast<std::size_t>(arena_slots),
                                    static_cast<std::size_t>(demand_slots),
                                    static_cast<std::size_t>(queue_depth),
                                    static_cast<std::size_t>(prewarm_blocks),
                                    io_mode,
                                    register_files,
                                    register_buffers,
                                    fault_integrity,
                                    static_cast<std::size_t>(stream_slots),
                                    id_range.first,
                                    id_range.second};
  if (queue_depth < required_queue_depth(settings)) {
    fail(RuntimeErrorCode::invalid_manifest,
         "I/O queue depth cannot cover one Arena demand wave");
  }
  std::optional<std::filesystem::path> profile;
  if (io.contains("prewarm_profile")) {
    profile = resolve_path(base,
                           string_field(io, "prewarm_profile",
                                        RuntimeErrorCode::invalid_manifest,
                                        "Activation io"),
                           RuntimeErrorCode::invalid_manifest,
                           "Activation io.prewarm_profile");
  }
  return ParsedActivation{std::move(identity), std::move(packages), settings,
                          std::move(profile)};
}

ScalarType scalar_type(const std::string_view value) {
  if (value == "F32") return ScalarType::fp32;
  if (value == "BF16") return ScalarType::bf16;
  if (value == "F16") return ScalarType::fp16;
  if (value == "F8_E4M3") return ScalarType::fp8_e4m3;
  if (value == "F8_E5M2") return ScalarType::fp8_e5m2;
  if (value == "I8") return ScalarType::int8;
  if (value == "I32") return ScalarType::int32;
  if (value == "I64") return ScalarType::int64;
  if (value == "U8") return ScalarType::uint8;
  if (value == "I4_PACKED") return ScalarType::int4_packed;
  if (value == "NVFP4_PACKED") return ScalarType::nvfp4_packed;
  fail(RuntimeErrorCode::invalid_package,
       "Execution Package tensor dtype is unsupported");
}

void validate_view_span(const OwnedTensorView& view, const std::string_view location) {
  // This is descriptor bounds checking, not dtype/provider dispatch. Padding
  // may exceed the logical strided span (e.g. a complete TMA footprint); each
  // native Plugin still validates its stronger physical-layout contract.
  std::size_t elements = 1;
  for (std::size_t dimension = 0; dimension < view.shape.size(); ++dimension) {
    const auto extent = static_cast<std::size_t>(view.shape[dimension]);
    const auto stride = static_cast<std::size_t>(view.element_strides[dimension]);
    if (extent - 1 > (std::numeric_limits<std::size_t>::max() - elements) / stride) {
      fail(RuntimeErrorCode::invalid_package,
           std::string(location) + " tensor address span overflows");
    }
    elements += (extent - 1) * stride;
  }
  std::size_t width = 0;
  switch (view.dtype) {
    case ScalarType::int4_packed:
    case ScalarType::nvfp4_packed:
      if (elements / 2 + elements % 2 <= view.bytes) return;
      break;
    case ScalarType::fp8_e4m3:
    case ScalarType::fp8_e5m2:
    case ScalarType::int8:
    case ScalarType::uint8: width = 1; break;
    case ScalarType::bf16:
    case ScalarType::fp16: width = 2; break;
    case ScalarType::fp32:
    case ScalarType::int32: width = 4; break;
    case ScalarType::int64: width = 8; break;
    case ScalarType::unknown: break;
  }
  if (width != 0 && elements <= view.bytes / width) return;
  fail(RuntimeErrorCode::invalid_package,
       std::string(location) + " tensor physical span exceeds declared bytes");
}

std::vector<OwnedTensorView> parse_views(const Json& block,
                                         const std::size_t useful_bytes,
                                         const std::string_view location) {
  const auto& values = object_field(block, "tensors",
                                    RuntimeErrorCode::invalid_package, location);
  if (!values.is_array() || values.empty() || values.size() > (1U << 16U)) {
    fail(RuntimeErrorCode::invalid_package,
         std::string(location) + " tensor views are out of range");
  }
  std::vector<OwnedTensorView> result;
  result.reserve(values.size());
  std::set<std::string> roles;
  std::vector<std::pair<std::size_t, std::size_t>> ranges;
  for (std::size_t index = 0; index < values.size(); ++index) {
    const auto& value = values[index];
    const auto view_location =
        std::string(location) + ".tensors[" + std::to_string(index) + "]";
    exact_fields(value,
                 {"role", "block_offset", "length", "dtype", "shape",
                  "element_strides", "sha256", "sources"},
                 RuntimeErrorCode::invalid_package, view_location);
    const auto role = string_field(value, "role",
                                   RuntimeErrorCode::invalid_package,
                                   view_location);
    if (!roles.insert(role).second) {
      fail(RuntimeErrorCode::invalid_package,
           view_location + " repeats an operand role");
    }
    const auto offset = unsigned_field(
        value, "block_offset", RuntimeErrorCode::invalid_package, view_location,
        std::numeric_limits<std::size_t>::max());
    const auto bytes = unsigned_field(
        value, "length", RuntimeErrorCode::invalid_package, view_location,
        std::numeric_limits<std::size_t>::max(), true);
    if (offset > useful_bytes || bytes > useful_bytes - offset) {
      fail(RuntimeErrorCode::invalid_package,
           view_location + " exceeds the Expert Block");
    }
    digest_field(value, "sha256", RuntimeErrorCode::invalid_package,
                 view_location);
    const auto& sources = object_field(
        value, "sources", RuntimeErrorCode::invalid_package, view_location);
    if (!sources.is_array() || sources.empty() ||
        sources.size() > (1U << 16U)) {
      fail(RuntimeErrorCode::invalid_package,
           view_location + ".sources is out of range");
    }
    for (std::size_t source_index = 0; source_index < sources.size();
         ++source_index) {
      const auto& source = sources[source_index];
      const auto source_location =
          view_location + ".sources[" + std::to_string(source_index) + "]";
      exact_fields(source, {"name", "shard", "offset", "length", "sha256"},
                   RuntimeErrorCode::invalid_package, source_location);
      static_cast<void>(string_field(source, "name",
                                     RuntimeErrorCode::invalid_package,
                                     source_location));
      static_cast<void>(string_field(source, "shard",
                                     RuntimeErrorCode::invalid_package,
                                     source_location));
      static_cast<void>(unsigned_field(
          source, "offset", RuntimeErrorCode::invalid_package,
          source_location));
      static_cast<void>(unsigned_field(
          source, "length", RuntimeErrorCode::invalid_package,
          source_location, std::numeric_limits<std::uint64_t>::max(), true));
      static_cast<void>(digest_field(source, "sha256",
                                     RuntimeErrorCode::invalid_package,
                                     source_location));
    }
    const auto& shape_value = object_field(
        value, "shape", RuntimeErrorCode::invalid_package, view_location);
    if (!shape_value.is_array() || shape_value.empty() ||
        shape_value.size() > 4) {
      fail(RuntimeErrorCode::invalid_package,
           view_location + " shape rank is out of range");
    }
    std::vector<std::int64_t> shape;
    shape.reserve(shape_value.size());
    for (std::size_t dimension = 0; dimension < shape_value.size(); ++dimension) {
      shape.push_back(static_cast<std::int64_t>(unsigned_value(
          shape_value[dimension], RuntimeErrorCode::invalid_package,
          view_location + ".shape[" + std::to_string(dimension) + "]",
          std::numeric_limits<std::int64_t>::max(), true)));
    }
    const auto& stride_value = object_field(
        value, "element_strides", RuntimeErrorCode::invalid_package,
        view_location);
    if (!stride_value.is_array() || stride_value.size() != shape.size()) {
      fail(RuntimeErrorCode::invalid_package,
           view_location + " element strides differ from shape rank");
    }
    std::vector<std::int64_t> element_strides;
    element_strides.reserve(stride_value.size());
    for (std::size_t dimension = 0; dimension < stride_value.size();
         ++dimension) {
      element_strides.push_back(static_cast<std::int64_t>(unsigned_value(
          stride_value[dimension], RuntimeErrorCode::invalid_package,
          view_location + ".element_strides[" + std::to_string(dimension) +
              "]",
          std::numeric_limits<std::int64_t>::max(), true)));
    }
    result.push_back(OwnedTensorView{
        role, static_cast<std::size_t>(offset), static_cast<std::size_t>(bytes),
        scalar_type(string_field(value, "dtype",
                                 RuntimeErrorCode::invalid_package,
                                 view_location)),
        std::move(shape), std::move(element_strides)});
    validate_view_span(result.back(), view_location);
    ranges.emplace_back(static_cast<std::size_t>(offset),
                        static_cast<std::size_t>(offset + bytes));
  }
  std::sort(ranges.begin(), ranges.end());
  if (ranges.front().first != 0 || ranges.back().second != useful_bytes) {
    fail(RuntimeErrorCode::invalid_package,
         std::string(location) + " operand views do not cover useful bytes");
  }
  for (std::size_t index = 1; index < ranges.size(); ++index) {
    if (ranges[index - 1].second != ranges[index].first) {
      fail(RuntimeErrorCode::invalid_package,
           std::string(location) + " operand views overlap or have gaps");
    }
  }
  return result;
}

std::uint64_t timespec_ns(const timespec value) {
  if (value.tv_sec < 0 || value.tv_nsec < 0 || value.tv_nsec >= 1'000'000'000L) {
    fail(RuntimeErrorCode::stale_binding,
         "bound filesystem timestamp is out of range");
  }
  const auto seconds = static_cast<std::uint64_t>(value.tv_sec);
  if (seconds > (std::numeric_limits<std::uint64_t>::max() -
                 static_cast<std::uint64_t>(value.tv_nsec)) /
                    1'000'000'000ULL) {
    fail(RuntimeErrorCode::stale_binding,
         "bound filesystem timestamp overflows nanoseconds");
  }
  return seconds * 1'000'000'000ULL +
         static_cast<std::uint64_t>(value.tv_nsec);
}

void compare_binding_file(const Json& binding_file, const struct stat& observed) {
  const auto compare = [&](const char* field, const std::uint64_t value) {
    if (unsigned_field(binding_file, field, RuntimeErrorCode::stale_binding,
                       "Local Binding file") != value) {
      fail(RuntimeErrorCode::stale_binding,
           std::string("Local Binding has stale file.") + field);
    }
  };
  compare("device", static_cast<std::uint64_t>(observed.st_dev));
  compare("inode", static_cast<std::uint64_t>(observed.st_ino));
  compare("size", static_cast<std::uint64_t>(observed.st_size));
  compare("mtime_ns", timespec_ns(observed.st_mtim));
  compare("ctime_ns", timespec_ns(observed.st_ctim));
}

void ensure_equal(const std::string_view field, const std::string& observed,
                  const std::string& expected, const RuntimeErrorCode code) {
  if (observed != expected) {
    fail(code, std::string(field) + " differs across Runtime Activation");
  }
}

BoundPackage open_legacy_package(const PackageReference& reference,
                                 const TargetIdentity& target,
                                 const Json& index) {
  const auto package_kind = string_field(index, "package_kind", RuntimeErrorCode::invalid_package, "Execution Package");
  const auto owner = string_field(index, "owner", RuntimeErrorCode::invalid_package, "Execution Package");
  ensure_equal("owner", owner, reference.owner, RuntimeErrorCode::invalid_package);
  const auto& index_identity = reference.package_sha256;
  const auto pack_bytes = unsigned_field(index, "pack_bytes", RuntimeErrorCode::invalid_package,
                                         "Execution Package", std::numeric_limits<off_t>::max(), true);
  const auto binding_payload = read_bounded(
      reference.binding_receipt, binding_limit,
      RuntimeErrorCode::stale_binding, "Local Binding");
  const auto binding = parse_json(binding_payload,
                                  RuntimeErrorCode::stale_binding,
                                  "Local Binding");
  exact_fields(binding,
               {"schema_version", "package_kind", "index_sha256",
                "model_id", "revision", "layout_sha256", "owner",
                "pack_relative_path", "pack_sha256", "content_verified",
                "reader_mode", "resolved_path", "file"},
               RuntimeErrorCode::stale_binding, "Local Binding");
  if (!binding.is_object() ||
      unsigned_field(binding, "schema_version",
                     RuntimeErrorCode::stale_binding, "Local Binding", 1,
                     true) != 1 ||
      !boolean_field(binding, "content_verified",
                     RuntimeErrorCode::stale_binding, "Local Binding")) {
    fail(RuntimeErrorCode::stale_binding,
         "Local Binding is unsupported or unverified");
  }
  const auto compare_binding = [&](const char* field,
                                   const std::string& expected) {
    const auto observed =
        field == std::string_view("index_sha256") ||
                field == std::string_view("pack_sha256")
            ? digest_field(binding, field, RuntimeErrorCode::stale_binding,
                           "Local Binding")
            : string_field(binding, field, RuntimeErrorCode::stale_binding,
                           "Local Binding", field == std::string_view("revision"));
    if (observed != expected) {
      fail(RuntimeErrorCode::stale_binding,
           std::string("Local Binding has stale ") + field);
    }
  };
  const auto pack_sha256 = digest_field(index, "pack_sha256",
                                        RuntimeErrorCode::invalid_package,
                                        "Execution Package index");
  compare_binding("package_kind", package_kind);
  compare_binding("index_sha256", index_identity);
  compare_binding("model_id", target.model_id);
  compare_binding("revision", target.revision);
  compare_binding("layout_sha256", target.source_layout_sha256);
  compare_binding("owner", owner);
  compare_binding("pack_sha256", pack_sha256);
  static_cast<void>(string_field(binding, "reader_mode",
                                 RuntimeErrorCode::stale_binding,
                                 "Local Binding"));
  static_cast<void>(string_field(binding, "resolved_path",
                                 RuntimeErrorCode::stale_binding,
                                 "Local Binding"));
  const auto relative_pack = string_field(
      binding, "pack_relative_path", RuntimeErrorCode::stale_binding,
      "Local Binding");
  const std::filesystem::path relative_path(relative_pack);
  if (relative_path.is_absolute() ||
      std::any_of(relative_path.begin(), relative_path.end(),
                  [](const auto& part) { return part == ".."; })) {
    fail(RuntimeErrorCode::stale_binding,
         "Local Binding pack path escapes its package");
  }
  const auto pack_path = resolve_path(
      reference.package_dir, relative_pack, RuntimeErrorCode::stale_binding,
      "Local Binding pack path");
  if (!inside(pack_path, reference.package_dir)) {
    fail(RuntimeErrorCode::stale_binding,
         "Local Binding pack path escapes its package");
  }

  const auto raw_descriptor =
      ::open(pack_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  if (raw_descriptor < 0) {
    fail(RuntimeErrorCode::stale_binding,
         "cannot open bound package: " + std::string(std::strerror(errno)));
  }
  UniqueFd descriptor(raw_descriptor);
  struct stat observed {};
  if (::fstat(descriptor.get(), &observed) != 0 || !S_ISREG(observed.st_mode)) {
    fail(RuntimeErrorCode::stale_binding,
         "cannot stat bound package: " + std::string(std::strerror(errno)));
  }
  const auto& binding_file = object_field(
      binding, "file", RuntimeErrorCode::stale_binding, "Local Binding");
  exact_fields(binding_file, {"device", "inode", "size", "mtime_ns",
                              "ctime_ns"},
               RuntimeErrorCode::stale_binding, "Local Binding file");
  compare_binding_file(binding_file, observed);
  if (observed.st_size < 0 ||
      static_cast<std::uint64_t>(observed.st_size) != pack_bytes) {
    fail(RuntimeErrorCode::stale_binding,
         "bound package size differs from its index");
  }

  return BoundPackage{owner, index_identity, pack_sha256, pack_path, pack_bytes, std::move(descriptor)};
}

}  // namespace

PackageCatalog load_package_catalog(
    const std::filesystem::path& activation_manifest,
    KernelRegistry& kernels) {
  std::error_code path_error;
  const auto manifest_path =
      std::filesystem::canonical(activation_manifest, path_error);
  if (path_error) {
    fail(RuntimeErrorCode::invalid_manifest,
         "Activation Manifest cannot be resolved: " + path_error.message());
  }
  auto activation = parse_activation(manifest_path);
  std::vector<RetainedPackageInput> inputs;
  inputs.reserve(activation.packages.size());
  for (const auto& reference : activation.packages) {
    auto payload = read_bounded(reference.package_dir / "index.json", expert_index_metadata_limit_bytes,
                                RuntimeErrorCode::invalid_package, "Execution Package index");
    ensure_equal("Package Identity", sha256_hex(payload), reference.package_sha256,
                 RuntimeErrorCode::invalid_package);
    const auto index = parse_json(payload, RuntimeErrorCode::invalid_package, "Execution Package index");
    auto pack = open_legacy_package(reference, activation.target, index);
    inputs.push_back({std::move(payload), std::move(pack)});
  }
  auto catalog = admit_package_catalog(std::move(activation.target), activation.settings,
                                       std::move(inputs), kernels);
  if (activation.prewarm_profile.has_value()) {
    load_prewarm_profile(catalog, *activation.prewarm_profile);
  }
  return catalog;
}

std::pair<std::uint64_t, std::uint64_t> admitted_expert_ids(
    const PackageCatalog& catalog) noexcept {
  const auto& settings = catalog.settings;
  if (settings.expert_id_begin != 0 || settings.expert_id_end != (std::uint64_t{1} << 32U) ||
      catalog.experts.empty()) {
    return {settings.expert_id_begin, settings.expert_id_end};
  }
  std::uint64_t lowest = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t highest = 0;
  for (const auto& record : catalog.experts) {
    lowest = std::min<std::uint64_t>(lowest, record.key.expert_id);
    highest = std::max<std::uint64_t>(highest, record.key.expert_id);
  }
  return {lowest, highest + 1};
}

std::vector<ExpertKey> parse_expert_profile(const std::string_view payload,
                                            const std::string_view model_id,
                                            const std::string_view revision,
                                            const std::uint64_t expert_id_begin,
                                            const std::uint64_t expert_id_end) {
  constexpr auto code = RuntimeErrorCode::invalid_manifest;
  const auto root = parse_json(std::string(payload), code, "prewarm profile");
  if (string_field(root, "schema", code, "prewarm profile") != "mirage-expert-profile-v1") {
    fail(code, "unsupported prewarm profile schema");
  }
  if (string_field(root, "model_id", code, "prewarm profile") != model_id ||
      string_field(root, "revision", code, "prewarm profile", true) != revision) {
    fail(RuntimeErrorCode::incompatible_package, "prewarm profile belongs to another model");
  }
  const auto& owners = object_field(root, "owners", code, "prewarm profile");
  if (!owners.is_array()) fail(code, "prewarm profile owners must be an array");
  for (std::size_t index = 0; index < owners.size(); ++index) {
    const auto& owner = owners[index];
    const auto location = "prewarm profile owners[" + std::to_string(index) + "]";
    const auto begin = unsigned_field(owner, "expert_id_begin", code, location, 1ULL << 32U);
    const auto end = unsigned_field(owner, "expert_id_end", code, location, 1ULL << 32U);
    if (begin != expert_id_begin || end != expert_id_end) continue;
    const auto& order = object_field(owner, "order", code, location);
    if (!order.is_array() || order.size() > (1U << 24U)) {
      fail(code, location + ".order must be a bounded array");
    }
    std::vector<ExpertKey> keys;
    keys.reserve(order.size());
    std::set<ExpertKey> seen;
    for (std::size_t item = 0; item < order.size(); ++item) {
      const auto& pair = order[item];
      const auto where = location + ".order[" + std::to_string(item) + "]";
      if (!pair.is_array() || pair.size() != 2) fail(code, where + " must be [layer, expert]");
      const ExpertKey key{
          static_cast<std::uint32_t>(unsigned_value(pair[0], code, where, UINT32_MAX)),
          static_cast<std::uint32_t>(unsigned_value(pair[1], code, where, UINT32_MAX))};
      if (key.expert_id < begin || key.expert_id >= end) {
        fail(code, where + " is outside the owner's Expert IDs");
      }
      if (!seen.insert(key).second) fail(code, where + " repeats a key");
      keys.push_back(key);
    }
    return keys;
  }
  fail(code, "prewarm profile has no entry for this pool's Expert IDs");
}

void load_prewarm_profile(PackageCatalog& catalog, const std::filesystem::path& profile) {
  const auto payload = read_bounded(profile, profile_limit, RuntimeErrorCode::invalid_manifest,
                                    "prewarm profile");
  const auto [begin, end] = admitted_expert_ids(catalog);
  catalog.prewarm_order =
      parse_expert_profile(payload, catalog.model_id, catalog.revision, begin, end);
}

PackageCatalog admit_package_catalog(TargetIdentity target, ActivationSettings settings,
                                     std::vector<RetainedPackageInput> inputs,
                                     KernelRegistry& kernels) {
  if (inputs.empty() || inputs.size() > (1U << 16U) ||
      settings.arena_slots == 0 || settings.arena_slots > (1U << 20U) ||
      settings.stream_slots > (1U << 20U) ||
      settings.demand_slots == 0 || settings.demand_slots > (1U << 10U) ||
      settings.queue_depth == 0 || settings.queue_depth > (1U << 15U) ||
      settings.queue_depth < required_queue_depth(settings) ||
      settings.prewarm_blocks > settings.arena_slots ||
      settings.expert_id_begin >= settings.expert_id_end ||
      settings.expert_id_end > (std::uint64_t{1} << 32U) ||
      (settings.io_mode != IoMode::direct_pread && settings.io_mode != IoMode::io_uring_direct) ||
      (settings.io_mode == IoMode::io_uring_direct && !settings.register_files) ||
      (settings.register_buffers != BufferRegistration::required &&
       settings.register_buffers != BufferRegistration::preferred &&
       settings.register_buffers != BufferRegistration::disabled) ||
      (settings.fault_integrity != FaultIntegrity::retained_fd && settings.fault_integrity != FaultIntegrity::sha256)) {
    fail(RuntimeErrorCode::invalid_manifest, "retained Catalog activation settings are invalid");
  }
  PackageCatalog catalog{target.model_id, target.revision, target.source_layout_sha256,
                         {}, settings, {}, {}, {}};
  catalog.packages.reserve(inputs.size());
  std::set<std::string> identities;
  std::set<ExpertKey> expert_keys;
  std::string contract_package_kind;
  std::string contract_source_manifest;
  std::string contract_config;
  std::string contract_quantization;
  std::string contract_workspace;
  std::size_t page_count = 0;

  for (std::size_t package_index = 0;
       package_index < inputs.size(); ++package_index) {
    auto& reference = inputs[package_index].pack;
    const auto& index_payload = inputs[package_index].index_payload;
    if (index_payload.empty() || index_payload.size() > expert_index_metadata_limit_bytes) {
      fail(RuntimeErrorCode::invalid_package, "retained Package index size is out of range");
    }
    const auto index_identity = sha256_hex(index_payload);
    if (index_identity != reference.package_identity || !identities.insert(index_identity).second) {
      fail(RuntimeErrorCode::invalid_package,
           "Activation Package Identity differs from index content");
    }
    const auto index = parse_json(index_payload, RuntimeErrorCode::invalid_package,
                                  "Execution Package index");
    exact_fields(
        index,
        {"schema_version", "package_kind", "scope", "compiler_id",
         "model_id", "revision", "source_layout_sha256",
         "source_manifest_sha256", "config_sha256", "owner", "target_sm",
         "kernel_id", "kernel_plugin_abi", "quantization_id",
         "quantization", "workspace", "alignment", "pack_gap_bytes",
         "arena_slot_bytes", "data_bytes", "padding_bytes", "pack_bytes",
         "pack_sha256", "blocks"},
        RuntimeErrorCode::invalid_package, "Execution Package index");
    if (!index.is_object() ||
        unsigned_field(index, "schema_version",
                       RuntimeErrorCode::invalid_package,
                       "Execution Package index", 1, true) != 1) {
      fail(RuntimeErrorCode::invalid_package,
           "unsupported Execution Package schema");
    }
    const auto package_kind = string_field(
        index, "package_kind", RuntimeErrorCode::invalid_package,
        "Execution Package index");
    static_cast<void>(string_field(index, "scope",
                                   RuntimeErrorCode::invalid_package,
                                   "Execution Package index"));
    static_cast<void>(string_field(index, "compiler_id",
                                   RuntimeErrorCode::invalid_package,
                                   "Execution Package index"));
    const auto source_manifest = digest_field(
        index, "source_manifest_sha256", RuntimeErrorCode::invalid_package,
        "Execution Package index");
    const auto config = digest_field(index, "config_sha256",
                                     RuntimeErrorCode::invalid_package,
                                     "Execution Package index");
    const auto owner = string_field(index, "owner",
                                    RuntimeErrorCode::invalid_package,
                                    "Execution Package index");
    ensure_equal("owner", owner, reference.owner,
                 RuntimeErrorCode::invalid_package);
    ensure_equal("model_id",
                 string_field(index, "model_id",
                              RuntimeErrorCode::invalid_package,
                              "Execution Package index"),
                 target.model_id,
                 RuntimeErrorCode::incompatible_package);
    ensure_equal("revision",
                 string_field(index, "revision",
                              RuntimeErrorCode::invalid_package,
                              "Execution Package index", true),
                 target.revision,
                 RuntimeErrorCode::incompatible_package);
    ensure_equal("source_layout_sha256",
                 digest_field(index, "source_layout_sha256",
                              RuntimeErrorCode::invalid_package,
                              "Execution Package index"),
                 target.source_layout_sha256,
                 RuntimeErrorCode::incompatible_package);
    const auto target_sm = string_field(index, "target_sm",
                                        RuntimeErrorCode::invalid_package,
                                        "Execution Package index");
    ensure_equal("target_sm", target_sm, target.target_sm,
                 RuntimeErrorCode::incompatible_package);
    const auto alignment = unsigned_field(
        index, "alignment", RuntimeErrorCode::invalid_package,
        "Execution Package index", std::numeric_limits<std::size_t>::max(), true);
    const auto pack_gap_bytes = unsigned_field(
        index, "pack_gap_bytes", RuntimeErrorCode::invalid_package,
        "Execution Package index", std::numeric_limits<std::size_t>::max());
    const auto slot_bytes = unsigned_field(
        index, "arena_slot_bytes", RuntimeErrorCode::invalid_package,
        "Execution Package index", std::numeric_limits<std::size_t>::max(), true);
    const auto pack_bytes = unsigned_field(
        index, "pack_bytes", RuntimeErrorCode::invalid_package,
        "Execution Package index", std::numeric_limits<std::uint64_t>::max(), true);
    const auto declared_data_bytes = unsigned_field(
        index, "data_bytes", RuntimeErrorCode::invalid_package,
        "Execution Package index");
    const auto declared_padding_bytes = unsigned_field(
        index, "padding_bytes", RuntimeErrorCode::invalid_package,
        "Execution Package index");
    if (pack_bytes >
        static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
      fail(RuntimeErrorCode::invalid_package,
           "Execution Package is too large for positional I/O");
    }
    if ((alignment & (alignment - 1U)) != 0U ||
        alignment % sizeof(void*) != 0 ||
        slot_bytes % alignment != 0 || pack_gap_bytes % alignment != 0) {
      fail(RuntimeErrorCode::invalid_package,
           "Execution Package alignment contract is invalid");
    }
    if (settings.io_mode == IoMode::io_uring_direct &&
        slot_bytes > static_cast<std::uint64_t>(INT_MAX)) {
      fail(RuntimeErrorCode::unsupported_io,
           "Execution Package slot exceeds the io_uring read ABI");
    }
    const auto kernel_id = string_field(index, "kernel_id",
                                        RuntimeErrorCode::invalid_package,
                                        "Execution Package index");
    if (unsigned_field(index, "kernel_plugin_abi",
                       RuntimeErrorCode::invalid_package,
                       "Execution Package index", kernel_plugin_abi_v1,
                       true) != kernel_plugin_abi_v1) {
      fail(RuntimeErrorCode::unsupported_kernel,
           "Execution Package Kernel Plugin ABI is unsupported");
    }
    const auto& quantization = object_field(
        index, "quantization", RuntimeErrorCode::invalid_package,
        "Execution Package index");
    const auto quantization_id = string_field(
        index, "quantization_id", RuntimeErrorCode::invalid_package,
        "Execution Package index");
    const auto& workspace = object_field(
        index, "workspace", RuntimeErrorCode::invalid_package,
        "Execution Package index");
    const auto workspace_bytes = unsigned_field(
        workspace, "bytes_per_token", RuntimeErrorCode::invalid_package,
        "Execution Package workspace", std::numeric_limits<std::size_t>::max());
    const auto max_tokens = unsigned_field(
        workspace, "max_tokens", RuntimeErrorCode::invalid_package,
        "Execution Package workspace", std::numeric_limits<std::size_t>::max(),
        true);
    if (package_index == 0) {
      contract_package_kind = package_kind;
      contract_source_manifest = source_manifest;
      contract_config = config;
      catalog.kernel.kernel_id = kernel_id;
      catalog.kernel.target_sm = target_sm;
      catalog.kernel.quantization_id = quantization_id;
      catalog.kernel.alignment = static_cast<std::size_t>(alignment);
      catalog.kernel.slot_bytes = static_cast<std::size_t>(slot_bytes);
      catalog.kernel.workspace_bytes_per_token =
          static_cast<std::size_t>(workspace_bytes);
      catalog.kernel.max_tokens = static_cast<std::size_t>(max_tokens);
      contract_quantization = quantization.dump();
      contract_workspace = workspace.dump();
    } else if (contract_package_kind != package_kind ||
               contract_source_manifest != source_manifest ||
               contract_config != config ||
               catalog.kernel.kernel_id != kernel_id ||
               catalog.kernel.target_sm != target_sm ||
               catalog.kernel.quantization_id != quantization_id ||
               catalog.kernel.alignment != alignment ||
               catalog.kernel.slot_bytes != slot_bytes ||
               catalog.kernel.workspace_bytes_per_token != workspace_bytes ||
               catalog.kernel.max_tokens != max_tokens ||
               contract_quantization != quantization.dump() ||
               contract_workspace != workspace.dump()) {
      fail(RuntimeErrorCode::incompatible_package,
           "Execution Packages have incompatible activation contracts");
    }

    const auto pack_sha256 = digest_field(index, "pack_sha256", RuntimeErrorCode::invalid_package,
                                          "Execution Package index");
    ensure_equal("pack_sha256", pack_sha256, reference.pack_sha256, RuntimeErrorCode::stale_binding);
    struct stat observed {};
    const int flags = ::fcntl(reference.descriptor.get(), F_GETFL);
    const int fd_flags = ::fcntl(reference.descriptor.get(), F_GETFD);
    if (::fstat(reference.descriptor.get(), &observed) != 0 || !S_ISREG(observed.st_mode) ||
        observed.st_size < 0 || static_cast<std::uint64_t>(observed.st_size) != pack_bytes ||
        reference.pack_bytes != pack_bytes || flags < 0 || fd_flags < 0 ||
        (flags & O_ACCMODE) != O_RDONLY || !(flags & O_NONBLOCK) ||
        !(flags & O_DIRECT) || !(fd_flags & FD_CLOEXEC)) {
      fail(RuntimeErrorCode::stale_binding, "retained Expert FD type, size or I/O flags differ");
    }

    const auto& block_values = object_field(
        index, "blocks", RuntimeErrorCode::invalid_package,
        "Execution Package index");
    if (!block_values.is_array() || block_values.empty() ||
        block_values.size() > (1U << 24U)) {
      fail(RuntimeErrorCode::invalid_package,
           "Execution Package blocks array is out of range");
    }
    std::uint64_t previous_end = 0;
    std::uint64_t computed_data_bytes = 0;
    std::uint64_t computed_padding_bytes = 0;
    for (std::size_t block_index = 0; block_index < block_values.size();
         ++block_index) {
      const auto& block = block_values[block_index];
      const auto location = "Execution Package blocks[" +
                            std::to_string(block_index) + "]";
      exact_fields(block,
                   {"layer_id", "expert_id", "owner", "pack_offset",
                    "useful_bytes", "stored_bytes", "padding_bytes",
                    "sha256", "tensors"},
                   RuntimeErrorCode::invalid_package, location);
      const ExpertKey key{
          static_cast<std::uint32_t>(unsigned_field(
              block, "layer_id", RuntimeErrorCode::invalid_package, location,
              std::numeric_limits<std::uint32_t>::max())),
          static_cast<std::uint32_t>(unsigned_field(
              block, "expert_id", RuntimeErrorCode::invalid_package, location,
              std::numeric_limits<std::uint32_t>::max()))};
      if (!expert_keys.insert(key).second) {
        fail(RuntimeErrorCode::invalid_package,
             "duplicate Expert Key across Execution Packages");
      }
      ensure_equal("Expert owner",
                   string_field(block, "owner",
                                RuntimeErrorCode::invalid_package, location),
                   owner, RuntimeErrorCode::invalid_package);
      const auto offset = unsigned_field(
          block, "pack_offset", RuntimeErrorCode::invalid_package, location);
      const auto useful = unsigned_field(
          block, "useful_bytes", RuntimeErrorCode::invalid_package, location,
          std::numeric_limits<std::size_t>::max(), true);
      const auto stored = unsigned_field(
          block, "stored_bytes", RuntimeErrorCode::invalid_package, location,
          std::numeric_limits<std::size_t>::max(), true);
      const auto padding = unsigned_field(
          block, "padding_bytes", RuntimeErrorCode::invalid_package, location,
          std::numeric_limits<std::size_t>::max());
      const auto gap_before =
          block_index == 0 ? offset
                           : static_cast<std::uint64_t>(pack_gap_bytes);
      if (previous_end >
              std::numeric_limits<std::uint64_t>::max() - gap_before ||
          padding > std::numeric_limits<std::uint64_t>::max() - gap_before) {
        fail(RuntimeErrorCode::invalid_package,
             location + " byte range overflows");
      }
      const auto expected_offset = previous_end + gap_before;
      const auto padding_increment = gap_before + padding;
      if (offset % alignment != 0 || stored % alignment != 0 ||
          offset >
              static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) ||
          stored != slot_bytes || useful > stored || padding != stored - useful ||
          offset != expected_offset || offset > pack_bytes ||
          stored > pack_bytes - offset ||
          computed_data_bytes >
              std::numeric_limits<std::uint64_t>::max() - useful ||
          computed_padding_bytes >
              std::numeric_limits<std::uint64_t>::max() - padding_increment) {
        fail(RuntimeErrorCode::invalid_package,
             location + " byte range is invalid");
      }
      auto views = parse_views(block, static_cast<std::size_t>(useful), location);
      if (catalog.kernel.views.empty()) {
        catalog.kernel.views = std::move(views);
      } else if (catalog.kernel.views != views) {
        fail(RuntimeErrorCode::incompatible_package,
             "Execution Expert Blocks have incompatible operand views");
      }
      auto digest = digest_field(block, "sha256", RuntimeErrorCode::invalid_package, location);
      // Owner filter: every block is validated; only the pool's own Expert
      // IDs get a page, so no other key can ever be read.
      if (key.expert_id >= settings.expert_id_begin &&
          key.expert_id < settings.expert_id_end) {
        catalog.experts.push_back(ExpertRecord{key, page_count++, package_index, offset,
                                               static_cast<std::size_t>(stored),
                                               std::move(digest)});
      }
      computed_data_bytes += useful;
      computed_padding_bytes += padding_increment;
      previous_end = offset + stored;
    }
    if (previous_end != pack_bytes || computed_data_bytes != declared_data_bytes ||
        computed_padding_bytes != declared_padding_bytes ||
        computed_data_bytes > pack_bytes ||
        computed_padding_bytes != pack_bytes - computed_data_bytes) {
      fail(RuntimeErrorCode::invalid_package,
           "Execution Package aggregate byte accounting differs");
    }
    catalog.packages.push_back(std::move(reference));
  }

  std::sort(catalog.experts.begin(), catalog.experts.end(),
            [](const ExpertRecord& left, const ExpertRecord& right) {
              return left.key < right.key;
            });
  for (std::size_t index = 0; index < catalog.experts.size(); ++index) {
    catalog.experts[index].page_index = index;
  }
  if (catalog.experts.empty()) {
    fail(RuntimeErrorCode::invalid_manifest,
         "Activation owner filter admits no Expert Block");
  }
  if (catalog.settings.arena_slots > catalog.experts.size() ||
      catalog.settings.stream_slots > catalog.experts.size()) {
    fail(RuntimeErrorCode::invalid_manifest,
         "Activation Arena has more slots than Expert pages");
  }
  if (catalog.settings.stream_slots != 0) {
    std::size_t widest = 0;
    for (std::size_t begin = 0; begin < catalog.experts.size();) {
      auto end = begin;
      while (end < catalog.experts.size() &&
             catalog.experts[end].key.layer_id == catalog.experts[begin].key.layer_id) {
        ++end;
      }
      widest = std::max(widest, end - begin);
      begin = end;
    }
    if (catalog.settings.stream_slots < widest) {
      // A layer-major prefill pins one whole layer until it releases it.
      fail(RuntimeErrorCode::invalid_manifest,
           "stream_slots must hold every admitted Expert of one layer");
    }
  }

  std::vector<TensorViewDescriptor> raw_views;
  raw_views.reserve(catalog.kernel.views.size());
  for (const auto& view : catalog.kernel.views) {
    TensorViewDescriptor raw{};
    raw.role = view.role.c_str();
    raw.offset = view.offset;
    raw.bytes = view.bytes;
    raw.dtype = view.dtype;
    raw.rank = static_cast<std::uint32_t>(view.shape.size());
    std::copy(view.shape.begin(), view.shape.end(), raw.shape);
    std::copy(view.element_strides.begin(), view.element_strides.end(),
              raw.element_strides);
    raw_views.push_back(raw);
  }
  const PackageKernelDescriptor descriptor{
      catalog.kernel.kernel_id.c_str(), catalog.kernel.target_sm.c_str(),
      catalog.kernel.quantization_id.c_str(), catalog.kernel.slot_bytes,
      catalog.kernel.workspace_bytes_per_token, raw_views.data(),
      raw_views.size(), catalog.kernel.alignment, catalog.kernel.max_tokens};
  const char* reason = nullptr;
  if (const auto* routed =
          kernels.find_routed_expert(catalog.kernel.kernel_id);
      routed != nullptr) {
    if (!routed->plugin.validate_package(&descriptor, &reason)) {
      fail(RuntimeErrorCode::unsupported_kernel,
           "Routed Expert Plugin rejected package descriptor: " +
               std::string(reason == nullptr ? "unspecified reason" : reason));
    }
    catalog.kernel.activation_input = routed->activation_input;
    catalog.kernel.create_routed = routed->plugin.create;
    catalog.kernel.destroy_routed = routed->plugin.destroy;
    catalog.kernel.validate_routed_node = routed->plugin.validate_node;
    catalog.kernel.launch_routed = routed->plugin.launch;
    catalog.kernel.resident_routed = routed->plugin.resident;
    return catalog;
  }
  const auto* legacy = kernels.find_expert(catalog.kernel.kernel_id);
  if (legacy == nullptr) {
    fail(RuntimeErrorCode::unsupported_kernel,
         "Execution Package Kernel Plugin is not registered");
  }
  if (!legacy->validate_expert(&descriptor, &reason)) {
    fail(RuntimeErrorCode::unsupported_kernel,
         "Kernel Plugin rejected package descriptor: " +
             std::string(reason == nullptr ? "unspecified reason" : reason));
  }
  catalog.kernel.launch_expert = legacy->launch_expert;
  return catalog;
}

}  // namespace mirage::detail
