#include "mirage/backends/deepgemm_aot/receipt.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_receipt.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/fs.h>
#include <sys/syscall.h>
#endif

#include <nlohmann/json.hpp>

namespace {
namespace fs = std::filesystem;
namespace dg = mirage::backends::deepgemm_aot;
namespace routed = mirage::backends::deepgemm_aot::routed;
using Json = nlohmann::json;
using Bytes = std::vector<std::byte>;

constexpr std::uint64_t kReceiptLimit = 4U * 1024U * 1024U;
constexpr std::uint64_t kArtifactLimit = 512ULL * 1024ULL * 1024ULL;
constexpr std::string_view kUsage =
    "usage: --kind projection|routed --source DIR --receipt-sha256 SHA --output NEWDIR";
constexpr std::array<std::string_view, 5> kProjectionRoles{
    "kernel_source", "kernel_cubin", "deepgemm_license", "cutlass_license",
    "vllm_license"};
constexpr std::array<std::string_view, 5> kRoutedRoles{
    "glue_source", "glue_cubin", "deepgemm_license", "cutlass_license",
    "vllm_license"};

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error(message);
}

class Fd final {
 public:
  explicit Fd(const int value) : value_(value) {
    if (value_ < 0) fail("cannot open non-symlink filesystem object");
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  Fd(Fd&& other) noexcept : value_(std::exchange(other.value_, -1)) {}
  Fd& operator=(Fd&& other) noexcept {
    if (this != &other) {
      if (value_ >= 0) ::close(value_);
      value_ = std::exchange(other.value_, -1);
    }
    return *this;
  }
  ~Fd() { if (value_ >= 0) ::close(value_); }
  [[nodiscard]] int get() const { return value_; }
 private:
  int value_;
};

bool safe_name(const std::string_view name) {
  return !name.empty() && name != "." && name != ".." &&
         name.find_first_of("/\\") == std::string_view::npos &&
         name.find('\0') == std::string_view::npos;
}

bool is_pin(const std::string_view pin) {
  return pin.size() == 64 && std::all_of(pin.begin(), pin.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

struct Directory final {
  fs::path path;
  Fd fd;
};

Directory open_directory(const fs::path& supplied) {
  const auto absolute = fs::absolute(supplied);
  Fd current(::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
  fs::path path = "/";
  for (const auto& part : absolute.relative_path()) {
    const auto name = part.string();
    if (name == "." || name.empty()) continue;
    if (!safe_name(name)) fail("directory path traversal is forbidden");
    Fd next(::openat(current.get(), name.c_str(),
                     O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    struct stat status{};
    if (::fstat(next.get(), &status) != 0 || !S_ISDIR(status.st_mode)) {
      fail("opened directory FD is not a directory");
    }
    current = std::move(next);
    path /= part;
  }
  return {path, std::move(current)};
}

struct stat regular_stat(const int fd, const std::uint64_t limit) {
  struct stat result{};
  if (::fstat(fd, &result) != 0 || !S_ISREG(result.st_mode)) {
    fail("opened artifact FD is not a regular file");
  }
  if (result.st_size < 0 || static_cast<std::uint64_t>(result.st_size) > limit ||
      static_cast<std::uint64_t>(result.st_size) >
          std::numeric_limits<std::size_t>::max()) {
    fail("opened artifact exceeds its bounded size");
  }
  return result;
}

Fd open_file(const Directory& directory, const std::string& name) {
  if (!safe_name(name)) fail("artifact path traversal is forbidden");
  return Fd(::openat(directory.fd.get(), name.c_str(),
                     O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
}

bool same_file_stat(const struct stat& before, const struct stat& after) {
  if (before.st_dev != after.st_dev || before.st_ino != after.st_ino ||
      before.st_size != after.st_size || before.st_mode != after.st_mode) {
    return false;
  }
#if defined(__APPLE__)
  return before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec &&
         before.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec &&
         before.st_ctimespec.tv_sec == after.st_ctimespec.tv_sec &&
         before.st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec;
#else
  return before.st_mtim.tv_sec == after.st_mtim.tv_sec &&
         before.st_mtim.tv_nsec == after.st_mtim.tv_nsec &&
         before.st_ctim.tv_sec == after.st_ctim.tv_sec &&
         before.st_ctim.tv_nsec == after.st_ctim.tv_nsec;
#endif
}

Bytes read_file(const Directory& directory, const std::string& name,
                const std::uint64_t limit) {
  auto fd = open_file(directory, name);
  const auto before = regular_stat(fd.get(), limit);
  Bytes bytes(static_cast<std::size_t>(before.st_size));
  std::size_t cursor = 0;
  while (cursor != bytes.size()) {
    const auto count = ::read(fd.get(), bytes.data() + cursor, bytes.size() - cursor);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) fail("artifact read failed or was truncated: " + name);
    cursor += static_cast<std::size_t>(count);
  }
  std::byte extra{};
  ssize_t tail{};
  do { tail = ::read(fd.get(), &extra, 1); } while (tail < 0 && errno == EINTR);
  if (tail != 0 || !same_file_stat(before, regular_stat(fd.get(), limit))) {
    fail("artifact changed during read: " + name);
  }
  return bytes;
}

std::string as_string(const Bytes& bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

std::string sha(const Bytes& bytes) {
  return mirage::detail::sha256_hex(bytes);
}

struct Source final {
  Directory directory;
  Bytes receipt;
  Bytes receipt_digest;
  Json document;
  std::string pin;

  Source(const fs::path& root, std::string expected_pin)
      : directory(open_directory(root)),
        receipt(read_file(directory, "receipt.json", kReceiptLimit)),
        receipt_digest(read_file(directory, "receipt.sha256", 65)),
        pin(std::move(expected_pin)) {
    auto declared = as_string(receipt_digest);
    if (!declared.empty() && declared.back() == '\n') declared.pop_back();
    if (!is_pin(pin) || declared != pin || sha(receipt) != pin) {
      fail("explicit receipt SHA-256 pin differs");
    }
    document = Json::parse(as_string(receipt));
    const auto& artifacts = document.at("artifacts");
    if (!artifacts.is_array() || artifacts.size() > 16) {
      fail("artifact list exceeds fixed evidence set");
    }
    // Preflight every witness through the actual opened FD before the legacy
    // full reader touches paths. Immutable source trees remain a caller contract.
    for (const auto& artifact : artifacts) {
      auto fd = open_file(directory, artifact.at("file").get<std::string>());
      const auto status = regular_stat(fd.get(), kArtifactLimit);
      if (!artifact.at("bytes").is_number_unsigned() ||
          static_cast<std::uint64_t>(status.st_size) !=
              artifact.at("bytes").get<std::uint64_t>()) {
        fail("artifact FD length differs from receipt");
      }
    }
  }

  void verify_unchanged() const {
    if (read_file(directory, "receipt.json", kReceiptLimit) != receipt ||
        read_file(directory, "receipt.sha256", 65) != receipt_digest) {
      fail("source receipt changed during export");
    }
  }
};

void sync_directory(const Directory& directory) {
  if (::fsync(directory.fd.get()) != 0) fail("cannot fsync export directory");
}

void write_file(const Directory& destination, const std::string& name,
                const Bytes& bytes) {
  if (!safe_name(name)) fail("export filename is unsafe");
  Fd fd(::openat(destination.fd.get(), name.c_str(),
                 O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600));
  std::size_t cursor = 0;
  while (cursor != bytes.size()) {
    const auto count = ::write(fd.get(), bytes.data() + cursor, bytes.size() - cursor);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) fail("cannot write export artifact: " + name);
    cursor += static_cast<std::size_t>(count);
  }
  if (::fsync(fd.get()) != 0) fail("cannot fsync export artifact: " + name);
  const auto reread = read_file(destination, name, bytes.size());
  if (reread.size() != bytes.size() || sha(reread) != sha(bytes)) {
    fail("export artifact bytes changed after copy: " + name);
  }
}

class Staging final {
 public:
  explicit Staging(const Directory& parent) : directory(make(parent)) {}
  ~Staging() {
    if (!published_) {
      std::error_code error;
      fs::remove_all(directory.path, error);  // Only this newly created private tree.
    }
  }
  Staging(const Staging&) = delete;
  Staging& operator=(const Staging&) = delete;

  void publish(const Directory& parent, const std::string& name) {
    sync_directory(directory);
    const auto from = directory.path.filename().string();
#if defined(__APPLE__)
    const auto result = ::renameatx_np(parent.fd.get(), from.c_str(),
                                      parent.fd.get(), name.c_str(), RENAME_EXCL);
#elif defined(__linux__)
    const auto result = ::syscall(SYS_renameat2, parent.fd.get(), from.c_str(),
                                  parent.fd.get(), name.c_str(), RENAME_NOREPLACE);
#else
#error "AOT export requires an atomic no-replace directory rename"
#endif
    if (result != 0) fail("atomic no-replace publication failed");
    published_ = true;
    sync_directory(parent);
  }

  Directory directory;

 private:
  bool published_ = false;
  static Directory make(const Directory& parent) {
    auto pattern = (parent.path / ".mirage-aot-export-XXXXXX").string();
    if (::mkdtemp(pattern.data()) == nullptr) fail("cannot create private staging");
    return open_directory(pattern);
  }
};

bool projection_role(const std::string_view role) {
  return std::find(kProjectionRoles.begin(), kProjectionRoles.end(), role) !=
         kProjectionRoles.end();
}

void copy_projection(const Source& source, const dg::BundleReceipt& receipt,
                      const Directory& destination) {
  for (const auto& artifact : receipt.artifacts) {
    if (!projection_role(artifact.role)) continue;
    const auto bytes = read_file(source.directory, artifact.file, artifact.bytes);
    if (bytes.size() != artifact.bytes || sha(bytes) != artifact.sha256) {
      fail("source artifact SHA-256 differs during copy: " + artifact.role);
    }
    write_file(destination, artifact.file, bytes);
  }
  write_file(destination, "receipt.json", source.receipt);
  write_file(destination, "receipt.sha256", source.receipt_digest);
  sync_directory(destination);
  source.verify_unchanged();
}

void verify_projection_export(const Directory& directory,
                              const dg::BundleReceipt& original) {
  const auto execution = dg::load_and_validate_execution_bundle(directory.path);
  if (execution.kernel.launch_recipe_sha256 != original.kernel.launch_recipe_sha256) {
    fail("export changed projection launch recipe");
  }
  const auto omitted = std::find_if(original.artifacts.begin(), original.artifacts.end(),
      [](const auto& artifact) { return !projection_role(artifact.role); });
  if (omitted == original.artifacts.end()) fail("missing projection witness descriptor");
  try {
    static_cast<void>(dg::load_and_validate_bundle(directory.path));
  } catch (const dg::ReceiptError& error) {
    const std::string_view diagnostic(error.what());
    if (diagnostic.find("regular non-symlink") != std::string_view::npos &&
        diagnostic.find(omitted->file) != std::string_view::npos) return;
    throw;
  }
  fail("full reader unexpectedly accepted an execution-only export");
}

void verify_child(const Source& source, const dg::BundleReceipt& child,
                  const routed::ProjectionBundleReference& reference,
                  const routed::RoutedM1Receipt& parent,
                  const dg::ProjectionKind expected) {
  if (source.directory.path != reference.root ||
      source.pin != reference.receipt_sha256 ||
      child.kernel.launch_recipe_sha256 != reference.launch_recipe_sha256 ||
      child.operation.projection != expected) {
    fail("routed child projection/receipt/launch recipe differs");
  }
  if (child.target.binary_arch != parent.target.binary_arch ||
      child.target.elf_arch != parent.target.elf_arch ||
      child.target.embedded_ptx != parent.target.embedded_ptx ||
      child.target.compute_capability_major != parent.target.compute_capability_major ||
      child.target.compute_capability_minor != parent.target.compute_capability_minor ||
      child.target.num_sms != parent.target.num_sms) {
    fail("routed child target differs");
  }
}

bool routed_role(const std::string_view role) {
  return std::find(kRoutedRoles.begin(), kRoutedRoles.end(), role) != kRoutedRoles.end();
}

void copy_routed(const Source& source, const routed::RoutedM1Receipt& receipt,
                  const Directory& destination) {
  for (const auto& artifact : receipt.artifacts) {
    if (!routed_role(artifact.role)) continue;
    const auto bytes = read_file(source.directory, artifact.file, artifact.bytes);
    if (bytes.size() != artifact.bytes || sha(bytes) != artifact.sha256) {
      fail("routed source artifact SHA-256 differs during copy: " + artifact.role);
    }
    write_file(destination, artifact.file, bytes);
  }
  write_file(destination, "receipt.json", source.receipt);
  write_file(destination, "receipt.sha256", source.receipt_digest);
  sync_directory(destination);
  source.verify_unchanged();
}

void verify_routed_export(const Directory& directory,
                          const routed::RoutedM1Receipt& original) {
  const auto execution = routed::load_and_validate_routed_execution_receipt(directory.path);
  if (execution.launch_recipe_sha256 != original.launch_recipe_sha256) {
    fail("export changed routed launch recipe");
  }
  const auto omitted = std::find_if(original.artifacts.begin(), original.artifacts.end(),
      [](const auto& artifact) { return !routed_role(artifact.role); });
  if (omitted == original.artifacts.end()) fail("missing routed witness descriptor");
  try {
    static_cast<void>(routed::load_and_validate_routed_receipt(directory.path));
  } catch (const routed::RoutedReceiptError& error) {
    const std::string_view diagnostic(error.what());
    if (diagnostic.find("regular non-symlink") != std::string_view::npos &&
        diagnostic.find(omitted->file) != std::string_view::npos) return;
    throw;
  }
  fail("full routed reader unexpectedly accepted an execution-only export");
}

void export_routed(const Source& source, const Directory& parent,
                    const std::string& output_name) {
  const auto& references = source.document.at("projection_bundles");
  if (!references.is_array() || references.size() != 2) fail("expected two routed children");
  std::optional<Source> w13_source;
  std::optional<Source> w2_source;
  for (const auto& child : references) {
    const auto name = child.at("directory").get<std::string>();
    if (!safe_name(name)) fail("routed child path traversal is forbidden");
    const auto role = child.at("role").get<std::string>();
    if (role != "w13" && role != "w2") fail("unknown routed child role");
    auto& slot = role == "w13" ? w13_source : w2_source;
    if (slot) fail("duplicate routed child role");
    slot.emplace(source.directory.path / name, child.at("receipt_sha256").get<std::string>());
  }
  if (!w13_source || !w2_source ||
      w13_source->directory.path == w2_source->directory.path) {
    fail("routed children must be distinct projection directories");
  }
  // Authenticate every witness in both children, not merely their receipt hashes.
  const auto receipt = routed::load_and_validate_routed_receipt(source.directory.path);
  const auto w13 = dg::load_and_validate_bundle(w13_source->directory.path);
  const auto w2 = dg::load_and_validate_bundle(w2_source->directory.path);
  verify_child(*w13_source, w13, receipt.w13, receipt, dg::ProjectionKind::w13);
  verify_child(*w2_source, w2, receipt.w2, receipt, dg::ProjectionKind::w2);
  source.verify_unchanged();
  w13_source->verify_unchanged();
  w2_source->verify_unchanged();

  Staging stage(parent);
  for (const auto& entry : std::array{
           std::pair{&*w13_source, &w13}, std::pair{&*w2_source, &w2}}) {
    const auto name = entry.first->directory.path.filename().string();
    if (::mkdirat(stage.directory.fd.get(), name.c_str(), 0700) != 0) {
      fail("cannot create private child export directory");
    }
    const auto child_directory = open_directory(stage.directory.path / name);
    copy_projection(*entry.first, *entry.second, child_directory);
    verify_projection_export(child_directory, *entry.second);
  }
  copy_routed(source, receipt, stage.directory);
  verify_routed_export(stage.directory, receipt);
  source.verify_unchanged();
  w13_source->verify_unchanged();
  w2_source->verify_unchanged();
  stage.publish(parent, output_name);
}

struct Arguments final {
  std::string kind;
  fs::path source;
  std::string pin;
  fs::path output;
};

Arguments arguments(const int argc, char** argv) {
  if (argc != 9) fail(std::string(kUsage));
  Json options = Json::object();
  for (int index = 1; index < argc; index += 2) {
    const std::string key(argv[index]);
    if (key != "--kind" && key != "--source" && key != "--receipt-sha256" && key != "--output") {
      fail("unknown option: " + key);
    }
    if (options.contains(key)) fail("duplicate option: " + key);
    if (std::string_view(argv[index + 1]).empty()) fail("empty option: " + key);
    options[key] = argv[index + 1];
  }
  Arguments result{options.at("--kind").get<std::string>(),
                   options.at("--source").get<std::string>(),
                   options.at("--receipt-sha256").get<std::string>(),
                   options.at("--output").get<std::string>()};
  if (result.kind != "projection" && result.kind != "routed") fail("unknown bundle kind");
  if (!is_pin(result.pin)) fail("receipt SHA-256 pin must be 64 lowercase hexadecimal characters");
  return result;
}

void export_bundle(const Arguments& args) {
  const auto output = fs::absolute(args.output);
  const auto name = output.filename().string();
  if (!safe_name(name)) fail("unsafe export directory name");
  auto parent = open_directory(output.parent_path());
  struct stat existing{};
  if (::fstatat(parent.fd.get(), name.c_str(), &existing, AT_SYMLINK_NOFOLLOW) == 0) {
    fail("output already exists");
  }
  if (errno != ENOENT) fail("cannot establish output nonexistence");
  Source source(args.source, args.pin);
  for (auto ancestor = parent.path;; ancestor = ancestor.parent_path()) {
    if (ancestor == source.directory.path) fail("output must be outside the source evidence tree");
    if (ancestor == ancestor.root_path()) break;
  }
  if (args.kind == "projection") {
    const auto receipt = dg::load_and_validate_bundle(source.directory.path);
    source.verify_unchanged();
    Staging stage(parent);
    copy_projection(source, receipt, stage.directory);
    verify_projection_export(stage.directory, receipt);
    source.verify_unchanged();
    stage.publish(parent, name);
  } else {
    export_routed(source, parent, name);
  }
  std::cout << Json{{"kind", args.kind}, {"receipt_sha256", args.pin},
                    {"files_copied", args.kind == "projection" ? 7 : 21},
                    {"full_evidence_validated", true},
                    {"execution_validated", true}, {"full_reader_rejects_export", true}}.dump()
            << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
      std::cout << kUsage << '\n';
      return 0;
    }
    export_bundle(arguments(argc, argv));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "aot-execution-export: " << error.what() << '\n';
    return 1;
  }
}
