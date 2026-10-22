#include "model_package_loader.hpp"
#include "model_package_plan.hpp"
#include "sha256.hpp"
#include "strict_json.hpp"
#if defined(MIRAGE_HAS_NATIVE_PACKAGE_RUNTIME)
#include "package_catalog.hpp"
#include "package_runtime_adapter.hpp"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace mirage::model_runtime_candidate {
namespace {
using Json = nlohmann::json;
using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

void require(bool condition, const std::string& message) {
  if (!condition) throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan, message);
}

void fields(const Json& value, std::initializer_list<std::string_view> names) {
  require(value.is_object() && value.size() == names.size(), "Model Package fields differ");
  for (auto name : names) require(value.contains(name), "Model Package field is missing: " + std::string(name));
}

// Every required field, optional ones allowed, nothing else.
void fields(const Json& value, std::initializer_list<std::string_view> names,
            std::initializer_list<std::string_view> optional) {
  require(value.is_object(), "Model Package fields differ");
  std::size_t present = 0;
  for (auto name : names) require(value.contains(name), "Model Package field is missing: " + std::string(name));
  for (auto name : optional) present += value.contains(name) ? 1 : 0;
  require(value.size() == names.size() + present, "Model Package fields differ");
}

std::string text(const Json& value) {
  require(value.is_string(), "Model Package value must be a string");
  auto result = value.get<std::string>();
  require(!result.empty() && result.find('\0') == std::string::npos, "invalid Model Package string");
  return result;
}

std::uint64_t number(const Json& value) {
  require(value.is_number_unsigned() ||
              (value.is_number_integer() && value.get<std::int64_t>() >= 0),
          "Model Package integer is negative or non-integral");
  return value.get<std::uint64_t>();
}

std::string digest(const Json& value) {
  auto result = text(value);
  require(result.size() == 64 && result.find_first_not_of("0123456789abcdef") == std::string::npos,
          "invalid Model Package SHA-256");
  return result;
}

std::uint64_t add(std::uint64_t left, std::uint64_t right) {
  require(left <= UINT64_MAX - right, "Model Package allocation overflows");
  return left + right;
}

std::uint64_t multiply(std::uint64_t left, std::uint64_t right) {
  require(right == 0 || left <= UINT64_MAX / right, "Model Package allocation overflows");
  return left * right;
}

File own(int fd) {
  if (fd < 0) require(false, "cannot open Model Package file: " + std::string(std::strerror(errno)));
  auto* stream = ::fdopen(fd, "rb");
  if (!stream) {
    ::close(fd);
    require(false, "cannot own Model Package file");
  }
  return File(stream, &std::fclose);
}

std::filesystem::path relative(const Json& value) {
  const auto raw = text(value);
  const std::filesystem::path path(raw);
  require(!path.is_absolute() && raw == path.generic_string() &&
              path.lexically_normal().generic_string() == raw,
          "noncanonical Model Package relative path");
  for (const auto& part : path) {
    require(!part.empty() && part != "." && part != "..", "Model Package path traversal");
  }
  return path;
}

File open_relative(int directory, const std::filesystem::path& path, int leaf_flags = 0) {
  // Open each component beneath the retained root; canonical()/path.stat()
  // followed by a second open would reintroduce a pathname race.
  auto current = own(::fcntl(directory, F_DUPFD_CLOEXEC, 0));
  for (auto part = path.begin(); part != path.end(); ++part) {
    const bool leaf = std::next(part) == path.end();
    auto next = own(::openat(::fileno(current.get()), part->c_str(),
                            O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK |
                                (leaf ? leaf_flags : O_DIRECTORY)));
    current = std::move(next);
  }
  return current;
}

std::uint64_t timestamp(timespec value) {
  require(value.tv_sec >= 0 && value.tv_nsec >= 0 && value.tv_nsec < 1000000000,
          "invalid filesystem timestamp");
  const auto seconds = static_cast<std::uint64_t>(value.tv_sec);
  require(seconds <= (UINT64_MAX - static_cast<std::uint64_t>(value.tv_nsec)) / 1000000000,
          "filesystem timestamp overflow");
  return seconds * 1000000000 + static_cast<std::uint64_t>(value.tv_nsec);
}

Json stat_file(int fd) {
  struct stat observed {};
  require(::fstat(fd, &observed) == 0 && S_ISREG(observed.st_mode) && observed.st_size >= 0,
          "Model Package file is not regular or cannot be stat'ed");
#if defined(__APPLE__)
  const auto mtime = observed.st_mtimespec;
  const auto ctime = observed.st_ctimespec;
#else
  const auto mtime = observed.st_mtim;
  const auto ctime = observed.st_ctim;
#endif
  return {{"device", static_cast<std::uint64_t>(observed.st_dev)},
          {"inode", static_cast<std::uint64_t>(observed.st_ino)},
          {"size", static_cast<std::uint64_t>(observed.st_size)},
          {"mtime_ns", timestamp(mtime)}, {"ctime_ns", timestamp(ctime)}};
}

void read_exact(int fd, void* destination, std::size_t bytes,
                bool release_consumed_file_pages = false) {
  require(bytes <= static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()),
          "Model Package file exceeds positional I/O range");
#if defined(__linux__)
  std::size_t page_bytes = 0, advised = 0;
  if (release_consumed_file_pages) {
    const auto page = ::sysconf(_SC_PAGESIZE);
    require(page > 0, "cannot determine Resident source cache page size");
    page_bytes = static_cast<std::size_t>(page);
  }
#else
  static_cast<void>(release_consumed_file_pages);
#endif
  std::size_t offset = 0;
  while (offset < bytes) {
    const auto requested = std::min(bytes - offset, std::size_t{8 * 1024 * 1024});
    const auto count = ::pread(fd, static_cast<std::byte*>(destination) + offset,
                               requested, static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    require(count > 0 && static_cast<std::size_t>(count) <= requested,
            "short or failed Model Package read");
    offset += static_cast<std::size_t>(count);
#if defined(__linux__)
    if (release_consumed_file_pages) {
      // The destination already owns these bytes. Advise only the source FD's
      // consumed whole-page prefix, never the mapped Resident image or a
      // partial page. Hash/identity validation below still checks that image.
      const auto through = offset - offset % page_bytes;
      if (through > advised) {
        const int status = ::posix_fadvise(fd, static_cast<off_t>(advised),
            static_cast<off_t>(through - advised), POSIX_FADV_DONTNEED);
        if (status != 0)
          throw ModelRuntimeError(ModelRuntimeErrorCode::io_failure,
              "Resident source cache advice failed: " + std::string(std::strerror(status)));
        advised = through;
      }
    }
#endif
  }
}

std::string read_metadata(int fd, std::size_t limit) {
  const auto before = stat_file(fd);
  const auto bytes = number(before.at("size"));
  require(bytes > 0 && bytes <= limit, "Model Package metadata exceeds bounded reader");
  std::string payload(static_cast<std::size_t>(bytes), '\0');
  read_exact(fd, payload.data(), payload.size());
  require(stat_file(fd) == before, "Model Package metadata changed during read");
  return payload;
}

Json parse(const std::string& payload) {
  try {
    return mirage::detail::parse_strict_json(payload);
  } catch (const std::invalid_argument& error) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            std::string("Model Package: ") + error.what());
  }
}

struct BoundFile { File stream; Json identity; };
using BoundFiles = std::vector<BoundFile>;

struct ResidentOwner {
  std::shared_ptr<ExecutionPlatform> platform;
  MemoryRegion region{};
  std::shared_ptr<const BoundFiles> files;
  ~ResidentOwner() { if (region.handle) platform->release(region); }
};
struct ResidentPlacementOwners {
  std::shared_ptr<const void> source;
  std::shared_ptr<const void> placement;
};

// Memory Rule H: at least the host floor of MemTotal is never allocated.
// Memory Rule H host floor: mirage.rule_h.OS_FLOOR_BYTES (8 GiB since 2026-10-01;
// tp2_serving/memory_guard.hpp refuses at the same value).
constexpr std::uint64_t memory_floor_bytes = 8ULL << 30U;

std::uint64_t mem_total_bytes() {
  auto meminfo = own(::open("/proc/meminfo", O_RDONLY | O_CLOEXEC));
  char line[256];
  while (std::fgets(line, sizeof(line), meminfo.get()) != nullptr) {
    unsigned long long kilobytes = 0;
    if (std::sscanf(line, "MemTotal: %llu kB", &kilobytes) == 1 && kilobytes != 0) {
      return multiply(kilobytes, 1024);
    }
  }
  require(false, "Memory Rule H1 needs MemTotal from /proc/meminfo");
  return 0;
}

void validate_sources(const Json& view) {
  const auto& sources = view.at("sources");
  require(sources.is_array(), "Resident sources must be an array");
  using Key = std::tuple<std::string, std::string, std::uint64_t, std::uint64_t, std::string>;
  Key prior;
  bool first = true;
  for (const auto& row : sources) {
    fields(row, {"name", "shard", "offset", "length", "sha256"});
    const auto length = number(row.at("length"));
    require(length > 0, "Resident source length is zero");
    static_cast<void>(add(number(row.at("offset")), length));
    Key key{text(row.at("name")), relative(row.at("shard")).generic_string(),
            number(row.at("offset")), length, digest(row.at("sha256"))};
    require(first || prior < key, "Resident source provenance is not canonical");
    prior = std::move(key);
    first = false;
  }
  require(mirage::detail::sha256_hex(sources.dump(-1, ' ', true)) == digest(view.at("source_set_sha256")),
          "Resident source-set SHA differs");
}

std::unique_ptr<ModelRuntime> activate(
    const std::filesystem::path& manifest_path, KernelRegistry& kernels,
    std::shared_ptr<ExecutionPlatform> platform,
    const ExpertStoreFactory* factory, const ResidentImageFactory* resident_factory,
    const ModelArtifactFactory* artifact_factory, ConversationStateConfig states,
    const std::span<const SharedOperandBinding> shared) {
  require(platform != nullptr, "Model Package activation platform is absent");
  require(!factory || static_cast<bool>(factory->activate), "Expert store factory is empty");
  require(!resident_factory || static_cast<bool>(resident_factory->activate), "Resident image factory is empty");
  require(!artifact_factory || static_cast<bool>(artifact_factory->activate),
          "Model artifact factory is empty");
  constexpr std::size_t local_limit = 8 * 1024 * 1024;
  constexpr std::size_t index_limit = 64 * 1024 * 1024;
  auto manifest_file = own(::open(manifest_path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  const auto manifest = parse(read_metadata(::fileno(manifest_file.get()), local_limit));
  fields(manifest, {"schema_version", "runtime_abi", "target", "model_package_dir",
                    "binding_receipt", "model_index_sha256", "limits", "expert_pools", "io", "integrity"});
  require(number(manifest.at("schema_version")) == 1 &&
              text(manifest.at("runtime_abi")) == "mirage-model-runtime-v1", "unsupported Model Activation v1");
  const auto root_sha = digest(manifest.at("model_index_sha256"));
  const auto base = std::filesystem::absolute(manifest_path).parent_path();
  const auto package_path = base / text(manifest.at("model_package_dir"));
  auto directory = own(::open(package_path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW));
  const auto binding_path = base / text(manifest.at("binding_receipt"));
  auto binding_file = own(::open(binding_path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  const auto binding = parse(read_metadata(::fileno(binding_file.get()), local_limit));
  fields(binding, {"schema_version", "binding_kind", "model_index_sha256", "content_verified", "files"});
  require(number(binding.at("schema_version")) == 1 &&
              text(binding.at("binding_kind")) == "mirage-model-local-binding" &&
              digest(binding.at("model_index_sha256")) == root_sha &&
              binding.at("content_verified").is_boolean() && binding.at("content_verified").get<bool>(),
          "Model Binding is unverified or has a different root identity");
  require(binding.at("files").is_array() && !binding.at("files").empty() &&
              binding.at("files").size() <= 65536, "Model Binding file count is invalid");
  std::map<std::string, Json> bindings;
  std::set<std::filesystem::path> paths;
  for (const auto& row : binding.at("files")) {
    fields(row, {"file_id", "role", "relative_path", "content_sha256", "content_bytes", "file"});
    fields(row.at("file"), {"device", "inode", "size", "mtime_ns", "ctime_ns"});
    for (const auto& field : row.at("file")) static_cast<void>(number(field));
    require(number(row.at("content_bytes")) == number(row.at("file").at("size")), "Binding file size differs");
    static_cast<void>(digest(row.at("content_sha256")));
    static_cast<void>(text(row.at("role")));
    require(bindings.emplace(text(row.at("file_id")), row).second &&
                paths.insert(relative(row.at("relative_path"))).second, "duplicate Model Binding file");
  }
  auto files = std::make_shared<BoundFiles>();
  auto owner = std::make_shared<ResidentOwner>();
  owner->platform = platform;
  owner->files = files;
  files->reserve(bindings.size());
  std::set<std::string> consumed;
  const auto open_bound = [&](const std::string& id, const std::string& role,
                             const std::filesystem::path& path, const std::string& sha,
                             std::uint64_t expected_bytes = 0, int leaf_flags = 0) -> int {
    require(bindings.contains(id) && consumed.insert(id).second, "Model Binding file closure differs");
    const auto& bound = bindings.at(id);
    require(bound.at("role") == role && relative(bound.at("relative_path")) == path &&
                digest(bound.at("content_sha256")) == sha &&
                (expected_bytes == 0 || number(bound.at("content_bytes")) == expected_bytes),
            "Model Binding file contract differs");
    auto file = open_relative(::fileno(directory.get()), path, leaf_flags);
    const auto identity = stat_file(::fileno(file.get()));
    require(identity == bound.at("file"), "stale Model Binding file identity");
    const auto fd = ::fileno(file.get());
    files->push_back({std::move(file), identity});
    return fd;
  };
  const auto load_payload = [&](const std::string& id, const std::string& role,
                             const std::filesystem::path& path, const std::string& sha,
                             std::size_t maximum_bytes) {
    const auto fd = open_bound(id, role, path, sha);
    const auto payload = read_metadata(fd, maximum_bytes);
    require(mirage::detail::sha256_hex(payload) == sha, "Model Package child SHA differs");
    return payload;
  };
  const auto load_index = [&](const std::string& id, const std::string& role,
                             const std::filesystem::path& path, const std::string& sha) {
    return parse(load_payload(id, role, path, sha, index_limit));
  };
  const auto root = load_index("model-index", "model-index", "model.index.json", root_sha);
  const bool has_artifacts = root.contains("artifacts");
  fields(root, {"schema_version", "package_kind", "compiler_id", "identity", "plan", "resident", "experts", "totals"},
         {"artifacts", "shared_operands"});
  // Shared operands: the root declares the Plan operands another Package of
  // this process serves; the caller binds exactly those (export_operand).
  std::set<std::string> declared_shared, bound_shared;
  if (root.contains("shared_operands")) {
    const auto& list = root.at("shared_operands");
    require(list.is_array() && !list.empty(), "Model Package root.shared_operands must be a non-empty array");
    for (const auto& item : list)
      require(declared_shared.insert(text(item)).second, "Model Package root repeats a shared operand");
  }
  for (const auto& binding : shared)
    require(bound_shared.insert(binding.view_id).second, "Model Package repeats a shared operand binding");
  require(declared_shared == bound_shared,
          "Model Package shared operand bindings differ from the root declaration");
  require(number(root.at("schema_version")) == 1 &&
              text(root.at("package_kind")) == "mirage-model-execution-package" &&
              root.at("identity").dump() == manifest.at("target").dump(), "Model Package target/root differs");
  static_cast<void>(text(root.at("compiler_id")));
  require(root.at("experts").is_array() && manifest.at("expert_pools").is_array(), "Expert packages/pools must be arrays");
#if !defined(MIRAGE_HAS_NATIVE_PACKAGE_RUNTIME)
  // Host-only standalone builds do not silently substitute a CPU Expert Store.
  require(root.at("experts").empty() && manifest.at("expert_pools").empty(),
          "native Model Package routed catalog admission requires PackageRuntime");
#endif
  for (const auto* name : {"plan", "resident"}) fields(root.at(name), {"relative_path", "index_sha256"});
  const auto plan_path = relative(root.at("plan").at("relative_path"));
  const auto resident_path = relative(root.at("resident").at("relative_path"));
  require(resident_path.filename() == "index.json", "Resident child must name index.json");
  const auto plan_sha = digest(root.at("plan").at("index_sha256"));
  const auto plan_json = load_index("plan", "plan", plan_path, plan_sha);
  const auto resident = load_index("resident-index", "resident-index", resident_path,
                                   digest(root.at("resident").at("index_sha256")));
  fields(resident, {"schema_version", "package_kind", "compiler_id", "identity", "plan_sha256",
                    "build_contract_sha256", "pack_relative_path", "pack_sha256", "alignment",
                    "data_bytes", "padding_bytes", "pack_bytes", "views"});
  require(number(resident.at("schema_version")) == 1 &&
              text(resident.at("package_kind")) == "mirage-resident-execution-package" &&
              resident.at("identity").dump() == root.at("identity").dump() &&
              plan_json.at("identity").dump() == root.at("identity").dump() &&
              digest(resident.at("plan_sha256")) == plan_sha, "Resident/Plan identity differs");
  static_cast<void>(text(resident.at("compiler_id")));
  static_cast<void>(digest(resident.at("build_contract_sha256")));
  const auto pack_bytes = number(resident.at("pack_bytes"));
  const auto pack_path = resident_path.parent_path() / relative(resident.at("pack_relative_path"));
  require(pack_bytes > 0 && pack_bytes <= std::numeric_limits<std::size_t>::max(), "Resident pack size is invalid");
  const auto pack_sha = digest(resident.at("pack_sha256"));
  const auto pack_fd = open_bound("resident-pack", "resident-pack", pack_path, pack_sha, pack_bytes);
  const Json empty_artifacts = Json::array();
  const Json& artifact_rows = has_artifacts ? root.at("artifacts") : empty_artifacts;
  require(artifact_rows.is_array() &&
              static_cast<bool>(artifact_factory) == !artifact_rows.empty(),
          "Model artifact activation closure differs");
  std::vector<BoundModelArtifact> artifacts;
  artifacts.reserve(artifact_rows.size());
  std::set<std::string> artifact_ids;
  for (const auto& artifact : artifact_rows) {
    fields(artifact, {"artifact_id", "role", "relative_path", "sha256", "bytes"});
    const auto id = text(artifact.at("artifact_id"));
    const auto role = text(artifact.at("role"));
    const auto path = relative(artifact.at("relative_path"));
    const auto sha = digest(artifact.at("sha256"));
    const auto bytes = number(artifact.at("bytes"));
    require(bytes > 0 && artifact_ids.insert(id).second,
            "Model artifact identity is invalid");
    const auto fd = open_bound("artifact:" + id, role, path, sha, bytes);
    artifacts.push_back({id, role, fd, bytes, sha, files});
  }
  fields(root.at("totals"), {"resident_pack_bytes", "expert_pack_bytes", "expert_blocks", "expert_packages"});
  require(number(root.at("totals").at("resident_pack_bytes")) == pack_bytes, "Resident total differs");
  fields(manifest.at("limits"), {"sessions", "positions", "cuda_uma_ceiling_bytes"});
  const auto sessions = number(manifest.at("limits").at("sessions"));
  const auto positions = number(manifest.at("limits").at("positions"));
  const auto ceiling = number(manifest.at("limits").at("cuda_uma_ceiling_bytes"));
  require(sessions > 0 && sessions <= (1U << 20) && positions > 0 && positions <= (1ULL << 40) && ceiling > 0,
          "Model Activation limits are invalid");
  fields(manifest.at("io"), {"mode", "queue_depth", "register_files", "register_buffers"});
  const auto& io = manifest.at("io");
  require((io.at("mode") == "direct-pread" || io.at("mode") == "io-uring-direct") &&
              number(io.at("queue_depth")) > 0 && number(io.at("queue_depth")) <= (1U << 15) &&
              io.at("register_files").is_boolean() &&
              (io.at("register_buffers") == "required" || io.at("register_buffers") == "preferred" ||
               io.at("register_buffers") == "disabled"), "Model Activation I/O policy is invalid");
  require(io.at("mode") != "io-uring-direct" || io.at("register_files").get<bool>(), "io-uring requires fixed files");
  fields(manifest.at("integrity"), {"activation", "fault"});
  const auto& integrity = manifest.at("integrity");
  require(integrity.at("activation") == "verified-model-binding" &&
              (integrity.at("fault") == "retained-fd" || integrity.at("fault") == "sha256"),
          "unsupported Model Activation integrity policy");
  std::vector<ExpertPoolKey> pool_keys;
  std::uint64_t expert_pack_bytes = 0, expert_blocks = 0;
#if defined(MIRAGE_HAS_NATIVE_PACKAGE_RUNTIME)
  namespace native = mirage::detail;
  std::map<ExpertPoolKey, std::vector<native::RetainedPackageInput>> grouped;
  std::set<std::string> expert_identities;
  std::string common_source, common_config;
  for (std::size_t i = 0; i < root.at("experts").size(); ++i) {
    const auto& child = root.at("experts")[i];
    fields(child, {"owner", "relative_path", "index_sha256"});
    const auto path = relative(child.at("relative_path"));
    require(path.filename() == "index.json", "Expert child must name index.json");
    const auto sha = digest(child.at("index_sha256"));
    require(expert_identities.insert(sha).second, "duplicate Expert Package identity");
    auto payload = load_payload("expert-index-" + std::to_string(i), "expert-index", path, sha,
                                native::expert_index_metadata_limit_bytes);
    const auto index = parse(payload);
    require(text(index.at("owner")) == text(child.at("owner")), "Expert owner differs");
    // A source layout is the Model identity's graph-independent weight family.
    // All pools in this Model must also agree on the checkpoint metadata pins.
    const auto source = digest(index.at("source_manifest_sha256"));
    const auto config = digest(index.at("config_sha256"));
    if (i == 0) { common_source = source; common_config = config; }
    require(source == common_source && config == common_config, "Expert source provenance differs across pools");
    const auto bytes = number(index.at("pack_bytes"));
    require(bytes > 0, "Expert pack is empty");
    const auto child_pack = path.parent_path() / "experts.pack";
    const auto pack_digest = digest(index.at("pack_sha256"));
    const auto fd = open_bound("expert-pack-" + std::to_string(i), "expert-pack", child_pack,
                               pack_digest, bytes, O_DIRECT);
    native::UniqueFd retained(::fcntl(fd, F_DUPFD_CLOEXEC, 0));
    require(retained.get() >= 0, "cannot retain verified Expert pack FD");
    native::BoundPackage bound{text(child.at("owner")), sha, pack_digest, child_pack, bytes,
                                std::move(retained)};
    const ExpertPoolKey key{text(index.at("kernel_id")), text(index.at("quantization_id"))};
    grouped[key].push_back({std::move(payload), std::move(bound)});
    expert_pack_bytes = add(expert_pack_bytes, bytes);
  }
  std::vector<native::PackageCatalog> catalogs;
  catalogs.reserve(manifest.at("expert_pools").size());
  std::set<std::string> pool_ids;
  std::set<ExpertPoolKey> used_keys;
  const auto& target = root.at("identity");
  for (const auto& policy : manifest.at("expert_pools")) {
    // stream_slots: scan-resistant streaming ring; expert_id_range: owner
    // filter [begin, end); prewarm_profile: popularity order for prewarm.
    fields(policy, {"pool_id", "kernel_id", "quantization_id", "slots", "demand_slots", "prewarm_blocks"},
           {"stream_slots", "expert_id_range", "prewarm_profile"});
    require(pool_ids.insert(text(policy.at("pool_id"))).second, "duplicate Model Expert pool ID");
    ExpertPoolKey key{text(policy.at("kernel_id")), text(policy.at("quantization_id"))};
    require(used_keys.insert(key).second && grouped.contains(key), "Model Expert pool closure differs");
    const auto slots = number(policy.at("slots")), demands = number(policy.at("demand_slots"));
    const auto prewarm = number(policy.at("prewarm_blocks"));
    const auto stream = policy.contains("stream_slots") ? number(policy.at("stream_slots")) : 0;
    require(slots > 0 && slots <= (1U << 20) && demands >= sessions && demands <= slots &&
                demands <= (1U << 10) && prewarm <= slots && stream <= (1U << 20),
            "Model Expert pool capacity is invalid");
    std::uint64_t id_begin = 0, id_end = 1ULL << 32U;
    if (policy.contains("expert_id_range")) {
      const auto& range = policy.at("expert_id_range");
      require(range.is_array() && range.size() == 2, "Model Expert pool expert_id_range must be [begin, end]");
      id_begin = number(range[0]);
      id_end = number(range[1]);
      require(id_begin < id_end && id_end <= (1ULL << 32U), "Model Expert pool expert_id_range is invalid");
    }
    // Same rule as retained Catalog admission, reported before it: one demand
    // wave may fault every slot, so the queue must cover min(slots, 65536),
    // counting the streaming ring.
    require(number(io.at("queue_depth")) >= std::min<std::uint64_t>(add(slots, stream), 1U << 16),
            "Model Activation I/O queue depth cannot cover one Arena demand wave");
    native::ActivationSettings settings{
        static_cast<std::size_t>(slots), static_cast<std::size_t>(demands),
        static_cast<std::size_t>(number(io.at("queue_depth"))), static_cast<std::size_t>(prewarm),
        io.at("mode") == "direct-pread" ? native::IoMode::direct_pread : native::IoMode::io_uring_direct,
        io.at("register_files").get<bool>(),
        io.at("register_buffers") == "required" ? native::BufferRegistration::required :
          (io.at("register_buffers") == "preferred" ? native::BufferRegistration::preferred : native::BufferRegistration::disabled),
        integrity.at("fault") == "sha256" ? native::FaultIntegrity::sha256 : native::FaultIntegrity::retained_fd,
        static_cast<std::size_t>(stream), id_begin, id_end};
    auto catalog = native::admit_package_catalog(
        {text(target.at("model_id")), target.at("revision").get<std::string>(),
         digest(target.at("source_layout_sha256")), text(target.at("target_sm"))},
        settings, std::move(grouped.at(key)), kernels);
    require(catalog.kernel.launch_routed != nullptr, "Model Package requires a routed Expert Plugin");
    if (policy.contains("prewarm_profile")) {
      native::load_prewarm_profile(catalog, base / text(policy.at("prewarm_profile")));
    }
    expert_blocks = add(expert_blocks, catalog.experts.size());
    pool_keys.push_back(std::move(key));
    catalogs.push_back(std::move(catalog));
  }
  require(used_keys.size() == grouped.size(), "Model Package has unconfigured Expert pools");
#endif
  require(consumed.size() == bindings.size() &&
              paths.size() == add(add(4, multiply(2, root.at("experts").size())),
                                  artifact_rows.size()),
          "Model Binding file closure differs");
  require(number(root.at("totals").at("expert_pack_bytes")) == expert_pack_bytes &&
              number(root.at("totals").at("expert_blocks")) == expert_blocks &&
              number(root.at("totals").at("expert_packages")) == root.at("experts").size(),
          "Model Expert totals differ");
  PlanSpec plan;
  try {
    plan = project_model_plan(plan_json, resident, pool_keys, static_cast<std::size_t>(sessions), positions,
                              shared);
  } catch (const std::invalid_argument& error) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan, error.what());
  } catch (const std::out_of_range& error) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan, error.what());
  }
#if defined(MIRAGE_HAS_NATIVE_PACKAGE_RUNTIME)
  // Validate membership, not only cardinality: a missing in-domain page plus
  // an extra outside page must not survive activation and fault much later.
  // Each domain admits the Expert IDs of its Plan-owned subset (Expert
  // parallel; the whole domain by default) inside the pool's owner filter.
  std::set<ExpertKey> all_keys;
  for (std::size_t pool = 0; pool < catalogs.size(); ++pool) {
    const auto& catalog = catalogs[pool];
    const auto admitted = [&](const RoutedDomainSpec& domain) {
      const auto begin = std::max<std::uint64_t>(domain.owned_expert_start, catalog.settings.expert_id_begin);
      const auto end = std::min<std::uint64_t>(
          static_cast<std::uint64_t>(domain.owned_expert_start) + domain.owned_expert_count,
          catalog.settings.expert_id_end);
      return std::pair<std::uint64_t, std::uint64_t>{begin, std::max(begin, end)};
    };
    std::uint64_t expected = 0;
    for (const auto& domain : plan.routed_domains) {
      if (domain.expert_pool != pool) continue;
      const auto [begin, end] = admitted(domain);
      expected = add(expected, end - begin);
      require(domain.top_k <= catalog.settings.arena_slots, "Expert Arena cannot hold one Top-K");
    }
    require(expected == catalog.experts.size(), "Model Expert domain cardinality differs");
    for (const auto& expert : catalog.experts) {
      require(all_keys.insert(expert.key).second, "duplicate Expert key across Model pools");
      const auto matches = std::count_if(plan.routed_domains.begin(), plan.routed_domains.end(), [&](const auto& domain) {
        const auto [begin, end] = admitted(domain);
        return domain.expert_pool == pool && expert.key.layer_id == domain.layer_id &&
            expert.key.expert_id >= begin && expert.key.expert_id < end;
      });
      require(matches == 1, "Model Expert key is outside its Plan domain");
    }
  }
  // The default local store serves every routed id; a partially owned domain
  // needs a store that serves only the owned subset (and its peers the rest).
  require(factory != nullptr ||
              std::all_of(plan.routed_domains.begin(), plan.routed_domains.end(),
                          [](const auto& domain) {
                            return domain.owned_expert_count == domain.expert_count;
                          }),
          "a partially owned Expert domain requires an owner-aware Expert store");
#endif
  // Bank admission follows complete Package/Plan checks, but precedes every
  // platform allocation and activation factory. Runtime owns exact layout and
  // metadata admission; this boundary only rejects malformed options and a
  // ceiling below a genuine Plan-derived payload minimum.
  require(states.count || (states.lane_state_buffers.empty() && !states.max_reserved_bytes),
          "disabled conversation bank has options");
  require(!states.count || (plan.max_sessions == 1 && states.max_reserved_bytes),
          "conversation bank requires one lane and an explicit payload budget");
  std::set<std::string> lane_states;
  for (const auto& id : states.lane_state_buffers) {
    const auto buffer = std::find_if(plan.buffers.begin(), plan.buffers.end(),
                                    [&](const auto& item) { return item.buffer_id == id; });
    require(buffer != plan.buffers.end() && buffer->storage == BufferStorage::session_state &&
                lane_states.insert(id).second,
            "invalid or duplicate lane state buffer ID");
  }
  std::uint64_t bank_minimum = 0, max_buffer_alignment = 1;
  const auto alignment = number(resident.at("alignment"));
  require(alignment > 0 && (alignment & (alignment - 1)) == 0 && alignment <= SIZE_MAX, "Resident alignment is invalid");
  std::vector<bool> mapped(plan.buffers.size(), false);
  for (const auto& domain : plan.routed_domains) mapped[domain.route_ids_buffer] = true;
  std::uint64_t device_bytes = 0, device_alignment = 1, mapped_bytes = 0, mapped_alignment = 1;
  std::uint64_t workspace_bytes = 0, workspace_alignment = 1;
  for (std::size_t i = 0; i < plan.buffers.size(); ++i) {
    const auto& buffer = plan.buffers[i];
    max_buffer_alignment = std::max<std::uint64_t>(max_buffer_alignment, buffer.alignment);
    if (states.count) {
      const auto copies = buffer.storage == BufferStorage::session_state &&
                                  !lane_states.contains(buffer.buffer_id) ? states.count : 1;
      bank_minimum = add(bank_minimum, multiply(buffer.bytes, copies));
    }
    auto& bytes = mapped[i] ? mapped_bytes : device_bytes;
    auto& arena_alignment = mapped[i] ? mapped_alignment : device_alignment;
    bytes = add(add(bytes, buffer.alignment - 1) & ~(static_cast<std::uint64_t>(buffer.alignment) - 1), buffer.bytes);
    arena_alignment = std::max<std::uint64_t>(arena_alignment, buffer.alignment);
  }
  std::uint64_t session_bytes = 0;
  if (device_bytes) session_bytes = add(session_bytes, add(device_bytes, device_alignment - 1));
  if (mapped_bytes) session_bytes = add(session_bytes, add(mapped_bytes, mapped_alignment - 1));
  std::uint64_t pointer_count = 0;
  for (const auto& node : plan.nodes) {
    workspace_bytes = std::max<std::uint64_t>(workspace_bytes, node.workspace_bytes);
    workspace_alignment = std::max<std::uint64_t>(workspace_alignment, node.workspace_alignment);
    pointer_count = add(pointer_count, add(add(node.inputs.size(), node.outputs.size()),
                                          add(node.mutable_state.size(), node.resident_operands.size())));
  }
  if (workspace_bytes) session_bytes = add(session_bytes, add(workspace_bytes, workspace_alignment - 1));
  if (states.count) bank_minimum = add(bank_minimum, workspace_bytes);
  std::uint64_t host_payload = 0;
  // ModelRuntime keeps every node's host launch/arrays alive until stream
  // completion; include those payloads before the first native allocation.
  host_payload = add(host_payload, multiply(pointer_count, sizeof(void*)));
  host_payload = add(host_payload, multiply(plan.nodes.size(), sizeof(ResidentLaunchV1)));
  std::uint64_t pool_bytes = 0;
#if defined(MIRAGE_HAS_NATIVE_PACKAGE_RUNTIME)
  std::uint64_t max_routes = 0, max_demand = 0, max_experts = 0;
  for (const auto& domain : plan.routed_domains) {
    // Fixed-rows domains route their buffers' rows whatever the pool's
    // host-routed capacity (ModelRuntime sizes its scratch the same way).
    const std::uint64_t rows = plan.buffers[domain.route_ids_buffer].shape[0];
    const auto tokens = domain.fixed_rows != 0
                            ? rows
                            : std::min<std::uint64_t>(rows, catalogs[domain.expert_pool].kernel.max_tokens);
    const auto routes = multiply(tokens, domain.top_k);
    max_routes = std::max(max_routes, routes);
    max_demand = std::max(max_demand, std::min<std::uint64_t>(routes, domain.expert_count));
    max_experts = std::max<std::uint64_t>(max_experts, domain.expert_count);
  }
  host_payload = add(host_payload, multiply(max_demand, sizeof(ExpertKey)));
  host_payload = add(host_payload, multiply(max_routes, sizeof(std::uint32_t) + sizeof(RoutedExpertBindingV1)));
  host_payload = add(host_payload, multiply(max_experts, sizeof(std::size_t)));
  for (const auto& catalog : catalogs) {
    pool_bytes = add(pool_bytes, native::PackageRuntimeActivation::known_allocation_bytes(catalog));
    pool_bytes = add(pool_bytes, multiply(sessions, sizeof(ExpertLeaseSet)));
  }
#endif
  if (states.count) {
    bank_minimum = add(bank_minimum, host_payload);
    require(bank_minimum <= states.max_reserved_bytes,
            "conversation bank ceiling is below Plan payload minimum");
    // At most two lane arenas, two arenas per state and two workspace
    // allocations (the second may belong to optional side forks). Payload
    // already pays for internal padding; this is physical alignment slack.
    const auto arena_slack = multiply(multiply(2, add(states.count, 1)), max_buffer_alignment - 1);
    const auto workspace_slack = multiply(2, workspace_alignment - 1);
    session_bytes = add(states.max_reserved_bytes, add(arena_slack, workspace_slack));
    require(session_bytes <= SIZE_MAX, "conversation bank allocation overflows size_t");
  } else {
    session_bytes = add(session_bytes, host_payload);
  }
  // Peak of the known allocations. The mapped Resident source is read first;
  // a Resident factory may place a copy and release that source before any
  // Expert pool, session or artifact exists.
  const auto source_bytes = add(pack_bytes, alignment - 1);
  const auto placement_bytes = resident_factory ? add(resident_factory->additional_allocation_bytes,
                                                      sizeof(ResidentPlacementOwners)) : 0;
  const auto steady_bytes = add(add(add(pool_bytes, multiply(session_bytes, sessions)),
                                    factory ? factory->additional_allocation_bytes : 0),
                                artifact_factory ? artifact_factory->additional_allocation_bytes : 0);
  const auto known_bytes = resident_factory && resident_factory->release_source_after_placement
                               ? std::max(add(source_bytes, placement_bytes), add(placement_bytes, steady_bytes))
                               : add(add(source_bytes, placement_bytes), steady_bytes);
  require(known_bytes <= ceiling, "known Model Package allocations exceed ceiling");
  // Memory Rule H1: the known peak leaves at least the floor of MemTotal (the
  // declared ceiling additionally carries the external baseline X_ext).
  const auto mem_total = mem_total_bytes();
  require(mem_total > memory_floor_bytes && known_bytes <= mem_total - memory_floor_bytes,
          "Memory Rule H1: known Model Package allocations " + std::to_string(known_bytes) +
              " exceed MemTotal - " + std::to_string(memory_floor_bytes >> 30U) + " GiB (" +
              std::to_string(mem_total > memory_floor_bytes ? mem_total - memory_floor_bytes : 0) +
              "); derive the Activation with mirage size-activation");
  // No second full-size upload buffer: fill the existing mapped-host platform
  // allocation directly. This budget is not a full native-overhead/UMA proof.
  try {
    owner->region = platform->allocate(MemoryKind::host_mapped, static_cast<std::size_t>(pack_bytes),
                                       static_cast<std::size_t>(alignment));
  } catch (const PlatformError& error) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted, error.what());
  }
  require(owner->region.host && owner->region.device && owner->region.handle && owner->region.bytes >= pack_bytes,
          "Resident allocation has no valid host/device aliases");
  require(owner->region.bytes <= UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(owner->region.host) &&
              owner->region.bytes <= UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(owner->region.device),
          "Resident allocation pointer range overflows");
  require(owner->region.alignment >= alignment &&
              (owner->region.alignment & (owner->region.alignment - 1)) == 0 &&
              reinterpret_cast<std::uintptr_t>(owner->region.host) % alignment == 0 &&
              reinterpret_cast<std::uintptr_t>(owner->region.device) % alignment == 0,
          "Resident allocation alignment differs");
  read_exact(pack_fd, owner->region.host, static_cast<std::size_t>(pack_bytes), true);
  const auto image = std::span(static_cast<const std::byte*>(owner->region.host), static_cast<std::size_t>(pack_bytes));
  require(mirage::detail::sha256_hex(image) == pack_sha, "Resident payload SHA differs");
  for (const auto& view : resident.at("views")) {
    validate_sources(view);
    const auto offset = number(view.at("offset")), bytes = number(view.at("length"));
    require(offset <= image.size() && bytes <= image.size() - offset, "Resident view exceeds image");
    require(mirage::detail::sha256_hex(image.subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(bytes))) ==
                digest(view.at("sha256")), "Resident view payload SHA differs");
  }
  for (const auto& file : *files) {
    require(stat_file(::fileno(file.stream.get())) == file.identity, "bound file changed during activation");
  }
  ResidentImage resident_image{owner->region.device, static_cast<std::size_t>(pack_bytes), owner};
  if (resident_factory) {
    auto placed = resident_factory->activate(image, static_cast<std::size_t>(alignment));
    const auto address = reinterpret_cast<std::uintptr_t>(placed.device_base);
    require(address != 0 && placed.bytes == pack_bytes && placed.owner && placed.owner.use_count() > 0 &&
                address % alignment == 0 && placed.bytes <= UINTPTR_MAX - address,
            "Resident image factory returned invalid span/alignment/ownership");
    const auto source_begin = reinterpret_cast<std::uintptr_t>(owner->region.device);
    const bool aliases_source = address >= source_begin && address - source_begin < owner->region.bytes;
    placed.owner = std::make_shared<ResidentPlacementOwners>(ResidentPlacementOwners{owner, std::move(placed.owner)});
    resident_image = std::move(placed);
    if (resident_factory->release_source_after_placement) {
      // Nothing has been launched yet, so unregistering the mapped bytes is
      // safe; `image` must not be read past this point. FDs stay retained.
      require(!aliases_source, "Resident placement aliases the mapped source image; it cannot be released");
      platform->release(owner->region);
      owner->region = {};
    }
  }
  std::vector<std::shared_ptr<ExpertStorePort>> stores;
#if defined(MIRAGE_HAS_NATIVE_PACKAGE_RUNTIME)
  stores.reserve(catalogs.size());
  for (auto& catalog : catalogs) {
    auto pool = native::PackageRuntimeActivation::activate(std::move(catalog));
    if (!factory) {
      stores.push_back(std::make_shared<PackageRuntimeExpertStore>(
          std::move(pool), static_cast<std::size_t>(sessions)));
      continue;
    }
    const auto expected = pool->contract();
    // A faulty callback may destroy the incoming pool. Copy borrowed strings
    // before invoking it so the rejection path never reads dangling views.
    const std::string kernel(expected.kernel_id), sm(expected.target_sm), quant(expected.quantization_id);
    auto store = factory->activate(std::move(pool), plan, stores.size());
    require(store != nullptr, "Expert store factory returned no store");
    const auto actual = store->contract();
    require(actual.kernel_id == kernel && actual.target_sm == sm && actual.quantization_id == quant &&
                actual.block_alignment == expected.block_alignment && actual.block_bytes == expected.block_bytes &&
                actual.workspace_bytes_per_token == expected.workspace_bytes_per_token &&
                actual.workspace_max_tokens == expected.workspace_max_tokens &&
                actual.supports_routed_launch == expected.supports_routed_launch &&
                actual.session_capacity >= sessions,
            "Expert store factory changed the admitted pool contract");
    stores.push_back(std::move(store));
  }
#else
  require(!factory, "Expert store factory requires native PackageRuntime support");
#endif
  if (artifact_factory) artifact_factory->activate(artifacts);
  auto runtime = ModelRuntime::activate(
      {std::move(plan), std::move(resident_image),
       std::vector<SharedOperandBinding>(shared.begin(), shared.end())},
      kernels, std::move(platform), std::move(stores), std::move(states));
  for (const auto& file : *files) {
    require(stat_file(::fileno(file.stream.get())) == file.identity, "bound file changed during activation");
  }
  return runtime;
}
}  // namespace

std::unique_ptr<ModelRuntime> activate_model_package(
    const std::filesystem::path& manifest, KernelRegistry& kernels,
    std::shared_ptr<ExecutionPlatform> platform,
    const ExpertStoreFactory* factory, const ResidentImageFactory* resident_factory,
    const ModelArtifactFactory* artifact_factory, ConversationStateConfig states,
    const std::span<const SharedOperandBinding> shared) {
  try {
    return activate(manifest, kernels, std::move(platform), factory,
                    resident_factory, artifact_factory, std::move(states), shared);
  } catch (const Json::exception& error) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::invalid_plan,
                            "invalid Model Package JSON: " + std::string(error.what()));
  } catch (const std::bad_alloc&) {
    throw ModelRuntimeError(ModelRuntimeErrorCode::resource_exhausted, "Model Package activation allocation failed");
#if defined(MIRAGE_HAS_NATIVE_PACKAGE_RUNTIME)
  } catch (const RuntimeError& error) {
    auto code = ModelRuntimeErrorCode::invalid_plan;
    if (error.code() == RuntimeErrorCode::resource_exhausted) code = ModelRuntimeErrorCode::resource_exhausted;
    if (error.code() == RuntimeErrorCode::io_failure) code = ModelRuntimeErrorCode::io_failure;
    if (error.code() == RuntimeErrorCode::unsupported_kernel) code = ModelRuntimeErrorCode::unsupported_plugin;
    throw ModelRuntimeError(code, error.what());
  } catch (const ExpertStoreError& error) {
    throw ModelRuntimeError(error.code() == ExpertStoreErrorCode::resource_exhausted ?
                                ModelRuntimeErrorCode::resource_exhausted : ModelRuntimeErrorCode::unsupported_plugin,
                            error.what());
#endif
  }
}

}  // namespace mirage::model_runtime_candidate
