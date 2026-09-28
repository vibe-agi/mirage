#include "text_input.hpp"
#include "sha256.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
using mirage::experiments::full_target_runtime::TextInput;
constexpr auto metadata_sha256 =
    "8c2904ee743d72d91d7fba833d18fc438e750df6e338c36f91d9299175ba3f64";
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

std::string read_reference(const std::filesystem::path& path) {
  const auto fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  require(fd >= 0, "cannot open expected-only reference");
  struct Close {
    int fd;
    ~Close() { if (::close(fd) != 0) std::terminate(); }
  } close{fd};
  struct stat before{}, after{};
  require(::fstat(fd, &before) == 0 && S_ISREG(before.st_mode) && before.st_size > 0 &&
              before.st_size <= 1024 * 1024, "invalid reference FD/size");
  std::string bytes(static_cast<std::size_t>(before.st_size), '\0');
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const auto got = ::read(fd, bytes.data() + offset, bytes.size() - offset);
    if (got < 0 && errno == EINTR) continue;
    require(got > 0, "short expected-only reference read");
    offset += static_cast<std::size_t>(got);
  }
  require(::fstat(fd, &after) == 0 && before.st_dev == after.st_dev &&
              before.st_ino == after.st_ino && before.st_size == after.st_size,
          "reference FD changed");
  return bytes;  // Its immutable full bytes are hashed before JSON parsing.
}

void official_ascii(const std::filesystem::path& assets) {
  // Literal from the independent official TokenizersBackend capture, SHA
  // 7332daf830a7e83f5df01b27a7fbb74a7733196c5f863736d45a83dfacbdf2ab.
  // This host text integration is not a model/CUDA numerical Oracle.
  TextInput input(assets, metadata_sha256, "Hello, world!");
  constexpr std::array<std::int64_t, 4> expected{9703, 11, 1879, 0};
  require(std::ranges::equal(input.prompt_ids(), expected), "official ASCII IDs differ");
  require(input.decode(expected) == "Hello, world!", "official ASCII decode differs");
}

void official_raw_cases(const std::filesystem::path& assets,
                        const std::filesystem::path& reference_path,
                        std::string_view reference_sha256) {
  require(reference_sha256 ==
              "7332daf830a7e83f5df01b27a7fbb74a7733196c5f863736d45a83dfacbdf2ab",
          "wrong frozen official reference pin");
  const auto bytes = read_reference(reference_path);
  require(mirage::detail::sha256_hex(bytes) == reference_sha256, "reference SHA differs");
  const auto reference = nlohmann::json::parse(bytes);
  require(reference.at("schema_version") == 1 && reference.at("expected_only") == true &&
              reference.at("kind") == "mirage-official-text-reference" &&
              reference.at("metadata_sha256") == metadata_sha256 &&
              reference.at("cases").size() == 11, "wrong reference contract");
  const auto eos = reference.at("eos_token_ids").get<std::vector<std::int64_t>>();
  std::set<std::string> names;
  for (const auto& row : reference.at("cases")) {
    const auto name = row.at("name").get<std::string>();
    require(names.insert(name).second, "duplicate official case");
    const auto text = row.at("text").get<std::string>();
    TextInput input(assets, metadata_sha256, text);
    bool compared = false;
    for (const auto& encoding : row.at("encodings")) {
      if (encoding.at("add_special_tokens").get<bool>()) continue;
      require(!compared, "duplicate official raw encoding");
      const auto expected = encoding.at("ids").get<std::vector<std::int64_t>>();
      require(std::ranges::equal(input.prompt_ids(), expected), name + " IDs differ");
      require(input.decode(expected) == encoding.at("decoded_skip_special").get<std::string>(),
              name + " display decode differs");
      compared = true;
    }
    require(compared && std::ranges::equal(input.eos_ids(), eos), name + " EOS differs");
    require(input.decode(input.eos_ids()).empty(), "display emitted a true EOS special");
    require(std::ranges::equal(input.eos_ids(), eos), "display decode changed EOS IDs");
  }
}

template <class Operation>
void expect_failure(Operation&& operation, std::string_view expected) {
  try {
    operation();
  } catch (const std::runtime_error& error) {
    require(std::string_view(error.what()).find(expected) != std::string_view::npos,
            "unexpected rejection: " + std::string(error.what()));
    return;
  }
  throw std::runtime_error("invalid input was accepted: " + std::string(expected));
}

void invalid_pin_and_utf8(const std::filesystem::path& assets) {
  expect_failure([&] { TextInput value(assets, std::string(64, '0'), "A"); },
                 "authenticated create failed, native status=2");
  expect_failure([&] { TextInput value(assets, "no-pin", "A"); }, "64 lowercase hex");
  expect_failure([&] { TextInput value(assets, std::string(64, 'G'), "A"); },
                 "64 lowercase hex");
  const std::string invalid{static_cast<char>(0xff)};
  expect_failure([&] { TextInput value(assets, metadata_sha256, invalid); },
                 "prompt encode sizing failed, native status=3");
}

void unknown_and_padded_ids(const std::filesystem::path& assets) {
  TextInput input(assets, metadata_sha256, "A");
  for (const std::int64_t invalid : {154856LL, 154879LL, 154880LL, 4294967295LL}) {
    const std::array<std::int64_t, 3> ids{32, invalid, 33};
    expect_failure([&] { (void)input.decode(ids); }, "display decode sizing failed, native status=4");
  }
  for (const auto invalid : std::array<std::int64_t, 3>{-1, 4294967296LL,
                                                       std::numeric_limits<std::int64_t>::max()}) {
    const std::array<std::int64_t, 1> ids{invalid};
    expect_failure([&] { (void)input.decode(ids); }, "outside the native integer range");
  }
  require(input.decode(input.prompt_ids()) == "A", "failed decode damaged the frontend");
}

struct TemporaryAssets {
  std::filesystem::path root;
  TemporaryAssets() {
    auto pattern = (std::filesystem::temp_directory_path() / "mirage-text-input-test.XXXXXX").string();
    require(::mkdtemp(pattern.data()) != nullptr, "cannot create private filesystem fixture");
    root = pattern;
  }
  ~TemporaryAssets() noexcept {
    std::error_code error;
    std::filesystem::remove_all(root, error);
    if (error) std::terminate();
  }
  TemporaryAssets(const TemporaryAssets&) = delete;
  TemporaryAssets& operator=(const TemporaryAssets&) = delete;
  void metadata_from(const std::filesystem::path& assets) const {
    std::filesystem::copy_file(assets / "metadata.json", root / "metadata.json");
  }
};

void tokenizer_digest_is_not_only_metadata_admission(const std::filesystem::path& assets) {
  TemporaryAssets fixture;
  fixture.metadata_from(assets);
  const auto path = fixture.root / "tokenizer.json";
  std::filesystem::copy_file(assets / "tokenizer.json", path);
  const auto fd = ::open(path.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
  require(fd >= 0, "cannot open copied tokenizer fixture");
  struct stat value{};
  const bool valid = ::fstat(fd, &value) == 0 && value.st_size > 16;
  char whitespace = '\0';
  const auto read_status = valid ? ::pread(fd, &whitespace, 1, value.st_size - 16) : -1;
  // Same-length JSON whitespace mutation: still the same parsed tokenizer, but
  // the complete bytes no longer match the authenticated metadata digest.
  const char replacement = '\t';
  const auto write_status = read_status == 1 && whitespace == ' '
                                ? ::pwrite(fd, &replacement, 1, value.st_size - 16) : -1;
  const auto closed = ::close(fd);
  require(write_status == 1 && closed == 0, "cannot mutate known tokenizer whitespace");
  expect_failure([&] { TextInput input(fixture.root, metadata_sha256, "A"); },
                 "authenticated create failed, native status=2");
}

void fifo_is_promptly_rejected(const std::filesystem::path& assets) {
  for (const auto name : {"metadata.json", "tokenizer.json"}) {
    TemporaryAssets fixture;
    if (std::string_view(name) == "tokenizer.json") fixture.metadata_from(assets);
    require(::mkfifo((fixture.root / name).c_str(), 0600) == 0, "cannot create actual FIFO");
    const auto start = std::chrono::steady_clock::now();
    const auto pid = ::fork();
    require(pid >= 0, "cannot isolate a possibly blocking FIFO regression");
    if (pid == 0) {
      ::alarm(2);
      try {
        expect_failure([&] { TextInput value(fixture.root, metadata_sha256, "A"); },
                       "bounded regular file");
        ::_exit(0);
      } catch (...) {
        ::_exit(1);
      }
    }
    int status = 0;
    pid_t waited;
    do { waited = ::waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    require(waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "actual FIFO was not rejected before its watchdog");
    require(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(1500),
            "FIFO rejection was not prompt");
  }
}

void symlinks_and_nonregular_assets(const std::filesystem::path& assets) {
  for (const auto name : {"metadata.json", "tokenizer.json"}) {
    TemporaryAssets link;
    if (std::string_view(name) == "tokenizer.json") link.metadata_from(assets);
    std::filesystem::create_symlink(std::filesystem::absolute(assets / name), link.root / name);
    expect_failure([&] { TextInput value(link.root, metadata_sha256, "A"); }, "cannot open asset FD");
    TemporaryAssets directory;
    if (std::string_view(name) == "tokenizer.json") directory.metadata_from(assets);
    std::filesystem::create_directory(directory.root / name);
    expect_failure([&] { TextInput value(directory.root, metadata_sha256, "A"); },
                   "bounded regular file");
  }
  TemporaryAssets root_link;
  std::filesystem::create_directory_symlink(std::filesystem::absolute(assets), root_link.root / "link");
  for (const auto suffix : {"link", "link/", "link/."})
    expect_failure([&] { TextInput value(root_link.root / suffix, metadata_sha256, "A"); },
                   "cannot open asset FD");
  expect_failure([&] { TextInput value(assets / ".." / assets.filename(), metadata_sha256, "A"); },
                 "directory traversal");
}

void maximum_file_extents(const std::filesystem::path& assets) {
  for (const auto name : {"metadata.json", "tokenizer.json"}) {
    TemporaryAssets fixture;
    const bool metadata = std::string_view(name) == "metadata.json";
    if (!metadata) fixture.metadata_from(assets);
    const auto fd = ::open((fixture.root / name).c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    require(fd >= 0, "cannot create actual oversized asset");
    const auto status = ::ftruncate(fd, metadata ? 65537 : 33554433);
    const auto closed = ::close(fd);
    require(status == 0 && closed == 0, "cannot size oversized asset");
    expect_failure([&] { TextInput value(fixture.root, metadata_sha256, "A"); },
                   "bounded regular file");
  }
}

std::size_t open_fd_count() {
#if defined(__APPLE__)
  auto* directory = ::opendir("/dev/fd");
#else
  auto* directory = ::opendir("/proc/self/fd");
#endif
  require(directory != nullptr, "cannot inspect current host FD lifetime");
  const auto own_fd = ::dirfd(directory);
  std::size_t count = 0;
  while (const auto* entry = ::readdir(directory)) {
    const std::string_view name(entry->d_name);
    if (name.empty() || name.find_first_not_of("0123456789") != name.npos) continue;
    const auto fd = std::strtol(entry->d_name, nullptr, 10);
    if (fd != own_fd && fd >= 0 && fd <= std::numeric_limits<int>::max() &&
        ::fcntl(static_cast<int>(fd), F_GETFD) >= 0) ++count;
  }
  require(::closedir(directory) == 0, "cannot close FD inspection directory");
  return count;
}

void repeated_lifetime_and_retained_assets(const std::filesystem::path& assets) {
  const auto baseline = open_fd_count();
  for (unsigned i = 0; i < 4; ++i) {
    {
      TextInput input(assets, metadata_sha256, "A");
      require(open_fd_count() == baseline, "constructor retained asset FDs");
      require(input.decode(input.prompt_ids()) == "A", "repeated native lifetime differs");
    }
    require(open_fd_count() == baseline, "destructor did not retire host FDs");
  }
  TemporaryAssets fixture;
  fixture.metadata_from(assets);
  std::filesystem::copy_file(assets / "tokenizer.json", fixture.root / "tokenizer.json");
  TextInput input(fixture.root, metadata_sha256, "Hello, world!");
  std::filesystem::remove(fixture.root / "metadata.json");
  std::filesystem::remove(fixture.root / "tokenizer.json");
  require(open_fd_count() == baseline, "admitted bytes unexpectedly retained open FDs");
  require(input.decode(input.prompt_ids()) == "Hello, world!", "decode reread an asset path");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 5,
            "usage: text_input_test ASSET_DIR METADATA_SHA256 OFFICIAL_REFERENCE REFERENCE_SHA256");
    require(argv[2] == std::string_view(metadata_sha256), "wrong official metadata fixture pin");
    official_ascii(argv[1]);
    official_raw_cases(argv[1], argv[3], argv[4]);
    const auto baseline_fds = open_fd_count();
    invalid_pin_and_utf8(argv[1]);
    unknown_and_padded_ids(argv[1]);
    tokenizer_digest_is_not_only_metadata_admission(argv[1]);
    fifo_is_promptly_rejected(argv[1]);
    symlinks_and_nonregular_assets(argv[1]);
    maximum_file_extents(argv[1]);
    require(open_fd_count() == baseline_fds, "rejected constructors leaked host FDs");
    repeated_lifetime_and_retained_assets(argv[1]);
    std::cout << "text_input_tests_passed=9 official_raw_cases=11 host_text_only=true\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "text_input_test_failure=" << error.what() << '\n';
    return 1;
  }
}
