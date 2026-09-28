#include "capture_files.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

namespace mirage::experiments::full_target_runtime {
namespace {
namespace fs = std::filesystem;
constexpr std::size_t kMetadataLimit = 2U * 1024U * 1024U;
constexpr std::string_view kActivationPin =
    "df123dd47b8921cf75f94c135e9d8aa9771c522d9c3a86e836e8b9ac456ee955";
constexpr std::string_view kBindingPin =
    "5608e61e78a8225cfb4af6545fedf723a90828b9c628ef54d0129dbb69f0e167";
constexpr std::string_view kModelPin =
    "da4f6caba1a554a9046caacc77cdadc473e368431dea85f7c8b7887b081c2b48";
constexpr std::string_view kPlanPin =
    "f045aa815ddbaeaec2570ae59371eb140808f9738d0107f7a6cc8d4193ffd9d7";

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error("capture files: " + message);
}

class Fd final {
 public:
  explicit Fd(const int fd) : fd_(fd) {
    if (fd_ < 0) fail("cannot open non-symlink filesystem object");
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  Fd(Fd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  Fd& operator=(Fd&& other) noexcept {
    if (this != &other) {
      if (fd_ >= 0) ::close(fd_);
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }
  ~Fd() { if (fd_ >= 0) ::close(fd_); }
  [[nodiscard]] int get() const { return fd_; }
 private:
  int fd_;
};

bool safe_component(const std::string_view part) {
  return !part.empty() && part != "." && part != ".." &&
         part.find_first_of("/\\") == std::string_view::npos &&
         part.find('\0') == std::string_view::npos;
}

void check_relative(const fs::path& relative) {
  if (relative.empty() || relative.is_absolute()) fail("expected a safe relative path");
  for (const auto& part : relative) {
    if (!safe_component(part.string())) fail("path traversal or unsafe component");
  }
}

Fd relative_directory(const int base, const fs::path& relative) {
  Fd current(::fcntl(base, F_DUPFD_CLOEXEC, 0));
  if (relative.empty()) return current;
  check_relative(relative);
  for (const auto& part : relative) {
    Fd next(::openat(current.get(), part.c_str(),
                     O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    struct stat status{};
    if (::fstat(next.get(), &status) != 0 || !S_ISDIR(status.st_mode)) {
      fail("opened directory FD is not a directory");
    }
    current = std::move(next);
  }
  return current;
}

Fd absolute_directory(const fs::path& path) {
  if (path.empty()) fail("directory path is empty");
  const auto absolute = fs::absolute(path);
  Fd root(::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  return relative_directory(root.get(), absolute.relative_path());
}

Fd relative_file(const int base, const fs::path& relative) {
  check_relative(relative);
  auto directory = relative_directory(base, relative.parent_path());
  return Fd(::openat(directory.get(), relative.filename().c_str(),
                     O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
}

struct stat file_stat(const int fd, const std::size_t limit) {
  struct stat status{};
  if (::fstat(fd, &status) != 0 || !S_ISREG(status.st_mode)) {
    fail("opened FD is not a regular file");
  }
  if (status.st_size < 0 || static_cast<std::uint64_t>(status.st_size) > limit) {
    fail("file exceeds bounded byte limit");
  }
  return status;
}

bool same_stat(const struct stat& a, const struct stat& b) {
  if (a.st_dev != b.st_dev || a.st_ino != b.st_ino || a.st_size != b.st_size ||
      a.st_mode != b.st_mode) return false;
#if defined(__APPLE__)
  return a.st_mtimespec.tv_sec == b.st_mtimespec.tv_sec &&
         a.st_mtimespec.tv_nsec == b.st_mtimespec.tv_nsec &&
         a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec &&
         a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec;
#else
  return a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
         a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
#endif
}

struct ControlFile final {
  Fd fd;
  struct stat before;
  std::vector<std::byte> bytes;
  Json document;

  void verify_stable() const {
    if (!same_stat(before, file_stat(fd.get(), kMetadataLimit))) {
      fail("control FD changed during read/validation");
    }
  }
};

ControlFile control_file(const int parent, const fs::path& path,
                          const std::string_view pin) {
  auto fd = relative_file(parent, path);
  const auto before = file_stat(fd.get(), kMetadataLimit);
  std::vector<std::byte> bytes(static_cast<std::size_t>(before.st_size));
  std::size_t cursor = 0;
  while (cursor != bytes.size()) {
    const auto count = ::read(fd.get(), bytes.data() + cursor, bytes.size() - cursor);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) fail("control file read failed or truncated");
    cursor += static_cast<std::size_t>(count);
  }
  std::byte extra{};
  ssize_t tail{};
  do { tail = ::read(fd.get(), &extra, 1); } while (tail < 0 && errno == EINTR);
  if (tail != 0 || !same_stat(before, file_stat(fd.get(), kMetadataLimit))) {
    fail("control FD changed during read");
  }
  if (mirage::detail::sha256_hex(bytes) != pin) {
    fail("fixed control SHA-256 differs: " + path.string());
  }
  const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  auto document = Json::parse(text);
  return {std::move(fd), before, std::move(bytes), std::move(document)};
}

void verify_binding_entry(const Json& binding, const std::string_view role,
                           const fs::path& path, const std::string_view pin,
                           const std::size_t size) {
  std::size_t found = 0;
  for (const auto& row : binding.at("files")) {
    if (row.at("file_id") != role) continue;
    ++found;
    if (row.at("role") != role || row.at("relative_path") != path.generic_string() ||
        row.at("content_sha256") != pin || row.at("content_bytes") != size) {
      fail("binding control-file content/path closure differs");
    }
  }
  if (found != 1) fail("binding must name exactly one control file per role");
}

void sync_fd(const int fd) {
  int result;
  do { result = ::fsync(fd); } while (result < 0 && errno == EINTR);
  if (result != 0) fail("cannot durably sync diagnostic file/directory");
}

std::span<const std::byte> byte_view(const std::string& text) {
  return {reinterpret_cast<const std::byte*>(text.data()), text.size()};
}

void check_json_value(const Json& value) {
  if (value.is_binary() || value.is_discarded() ||
      (value.is_number_float() && !std::isfinite(value.get<double>()))) {
    fail("metadata must contain only finite standard JSON values");
  }
  if (value.is_structured()) {
    for (const auto& child : value) check_json_value(child);
  }
}

void check_metadata(const Json& metadata) {
  if (!metadata.is_object()) fail("metadata must be a JSON object");
  check_json_value(metadata);
}

std::string metadata_bytes(const Json& document) {
  std::string bytes;
  try { bytes = document.dump() + '\n'; }
  catch (const Json::exception&) { fail("metadata must be valid UTF-8 JSON"); }
  if (bytes.size() > kMetadataLimit) fail("metadata exceeds bounded byte limit");
  return bytes;
}

// A .partial is intentionally preserved on failure. linkat is a same-directory,
// no-replace publication: a previous diagnostic is never silently overwritten.
void publish_file(const int directory, const std::string& name,
                  const std::span<const std::byte> bytes) {
  const auto partial = name + ".partial";
  Fd output(::openat(directory, partial.c_str(),
                     O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK,
                     0600));
  std::size_t written = 0;
  while (written != bytes.size()) {
    const auto result = ::write(output.get(), bytes.data() + written, bytes.size() - written);
    if (result < 0 && errno == EINTR) continue;
    if (result <= 0) fail("diagnostic write failed; partial evidence retained");
    written += static_cast<std::size_t>(result);
  }
  sync_fd(output.get());
  const auto status = file_stat(output.get(), bytes.size());
  if (static_cast<std::uint64_t>(status.st_size) != bytes.size()) {
    fail("diagnostic FD size differs after write");
  }
  std::vector<std::byte> actual(bytes.size());
  std::size_t read = 0;
  while (read != actual.size()) {
    const auto result = ::pread(output.get(), actual.data() + read, actual.size() - read,
                                static_cast<off_t>(read));
    if (result < 0 && errno == EINTR) continue;
    if (result <= 0) fail("diagnostic FD readback failed");
    read += static_cast<std::size_t>(result);
  }
  if (mirage::detail::sha256_hex(actual) != mirage::detail::sha256_hex(bytes) ||
      !same_stat(status, file_stat(output.get(), bytes.size()))) {
    fail("diagnostic FD bytes changed during publication");
  }
  if (::linkat(directory, partial.c_str(), directory, name.c_str(), 0) != 0) {
    fail("cannot exclusively publish diagnostic; partial evidence retained");
  }
  sync_fd(directory);
  if (::unlinkat(directory, partial.c_str(), 0) != 0) {
    fail("cannot retire published diagnostic partial name");
  }
  sync_fd(directory);
}

std::string frame_stem(const std::size_t ordinal) {
  std::ostringstream name;
  name << "frame-" << std::setfill('0') << std::setw(6) << ordinal;
  return name.str();
}
}  // namespace

Json load_capture_plan(const std::filesystem::path& activation_path) {
  return load_capture_plan(activation_path, kActivationPin);
}

Json load_capture_plan(const std::filesystem::path& activation_path,
                       const std::string_view expected_activation_sha256) {
  if (expected_activation_sha256.size() != 64 ||
      expected_activation_sha256.find_first_not_of("0123456789abcdef") != std::string_view::npos ||
      expected_activation_sha256.find_first_not_of('0') == std::string_view::npos) {
    fail("Activation requires a trusted nonzero lowercase SHA-256");
  }
  if (activation_path.empty()) fail("activation path is empty");
  const auto absolute = fs::absolute(activation_path);
  auto parent = absolute_directory(absolute.parent_path());
  auto activation = control_file(parent.get(), absolute.filename(), expected_activation_sha256);
  const auto binding_path = activation.document.at("binding_receipt").get<std::string>();
  auto binding = control_file(parent.get(), binding_path, kBindingPin);
  const auto model_path = activation.document.at("model_package_dir").get<std::string>();
  check_relative(model_path);
  auto model = relative_directory(parent.get(), model_path);
  auto index = control_file(model.get(), "model.index.json", kModelPin);
  const auto plan_path = index.document.at("plan").at("relative_path").get<std::string>();
  auto plan = control_file(model.get(), plan_path, kPlanPin);
  if (activation.document.at("model_index_sha256") != kModelPin ||
      binding.document.at("model_index_sha256") != kModelPin ||
      binding.document.at("content_verified") != true ||
      index.document.at("plan").at("index_sha256") != kPlanPin ||
      activation.document.at("target") != index.document.at("identity") ||
      index.document.at("identity") != plan.document.at("identity")) {
    fail("authenticated control identity closure differs");
  }
  verify_binding_entry(binding.document, "model-index", "model.index.json", kModelPin,
                       index.bytes.size());
  verify_binding_entry(binding.document, "plan", plan_path, kPlanPin, plan.bytes.size());
  activation.verify_stable();
  binding.verify_stable();
  index.verify_stable();
  plan.verify_stable();
  return std::move(plan.document);
}

struct CaptureFiles::State {
  Fd directory;
  std::size_t frame_bytes;
  std::size_t maximum_frames;
  std::size_t completed = 0;
  bool poisoned = false;
};

CaptureFiles::CaptureFiles(const std::filesystem::path& dir,
                           const std::size_t frame_bytes,
                           const std::size_t maximum_frames, const Json& layout_metadata) {
  if (frame_bytes == 0 || frame_bytes > 16U * 1024U * 1024U ||
      maximum_frames == 0 || maximum_frames > 128) {
    fail("frame geometry exceeds positive bounded limits");
  }
  check_metadata(layout_metadata);
  const Json layout{{"kind", "mirage-full-target-diagnostic-layout"},
                    {"schema_version", 1}, {"frame_bytes", frame_bytes},
                    {"maximum_frames", maximum_frames}, {"layout_metadata", layout_metadata},
                    {"diagnostic_only", true}, {"numerical_accepted", false}};
  const auto encoded = metadata_bytes(layout);
  if (dir.empty()) fail("capture directory path is empty");
  const auto absolute = fs::absolute(dir);
  check_relative(absolute.filename());
  auto parent = absolute_directory(absolute.parent_path());
  if (::mkdirat(parent.get(), absolute.filename().c_str(), 0700) != 0) {
    fail("capture directory must be new and exclusively created");
  }
  auto directory = relative_directory(parent.get(), absolute.filename());
  sync_fd(parent.get());
  state_ = std::make_unique<State>(State{std::move(directory), frame_bytes, maximum_frames});
  publish_file(state_->directory.get(), "layout.json", byte_view(encoded));
}
CaptureFiles::~CaptureFiles() = default;

void CaptureFiles::write_frame(const std::size_t ordinal,
                               const std::span<const std::byte> exact_frame,
                               const Json& actual_step_metadata) {
  if (state_->poisoned) fail("capture is poisoned after an I/O failure");
  if (ordinal != state_->completed || ordinal >= state_->maximum_frames) {
    fail("frame ordinal must be the next bounded continuous position");
  }
  if (exact_frame.size() != state_->frame_bytes) fail("frame size differs from fixed layout");
  check_metadata(actual_step_metadata);
  const auto stem = frame_stem(ordinal);
  const Json index{{"ordinal", ordinal}, {"file", stem + ".bin"},
                   {"bytes", exact_frame.size()},
                   {"sha256", mirage::detail::sha256_hex(exact_frame)},
                   {"actual_step_metadata", actual_step_metadata},
                   {"diagnostic_only", true}, {"numerical_accepted", false}};
  const auto encoded = metadata_bytes(index);
  try {
    publish_file(state_->directory.get(), stem + ".bin", exact_frame);
    publish_file(state_->directory.get(), stem + ".json", byte_view(encoded));
    ++state_->completed;
  } catch (...) {
    state_->poisoned = true;
    throw;
  }
}

std::size_t CaptureFiles::completed_frames() const noexcept { return state_->completed; }
}  // namespace mirage::experiments::full_target_runtime
