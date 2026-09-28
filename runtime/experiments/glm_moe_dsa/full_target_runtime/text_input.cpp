#include "text_input.hpp"
#include "text_frontend.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cerrno>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace mirage::experiments::full_target_runtime {
namespace {
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error("text input: " + message);
}
void require_status(MirageTextStatus status, const char* operation) {
  require(status == MIRAGE_TEXT_OK,
          std::string(operation) + " failed, native status=" + std::to_string(status));
}

class Fd {
 public:
  explicit Fd(int value) : value_(value) {
    // No allocating success path before this owner is fully constructed.
    if (value < 0) throw std::runtime_error("text input: cannot open asset FD");
  }
  ~Fd() noexcept {
    // Retrying close after EINTR can close somebody else's reused FD.
    if (value_ >= 0 && ::close(value_) != 0) std::terminate();
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  int get() const noexcept { return value_; }
 private:
  int value_;
};

bool stable(const struct stat& a, const struct stat& b) noexcept {
#if defined(__APPLE__)
  const auto am = a.st_mtimespec, bm = b.st_mtimespec;
  const auto ac = a.st_ctimespec, bc = b.st_ctimespec;
#else
  const auto am = a.st_mtim, bm = b.st_mtim;
  const auto ac = a.st_ctim, bc = b.st_ctim;
#endif
  return S_ISREG(b.st_mode) && a.st_dev == b.st_dev && a.st_ino == b.st_ino &&
         a.st_size == b.st_size && am.tv_sec == bm.tv_sec && am.tv_nsec == bm.tv_nsec &&
         ac.tv_sec == bc.tv_sec && ac.tv_nsec == bc.tv_nsec;
}

std::vector<std::uint8_t> read_child(int directory, const char* name, std::size_t maximum) {
  const Fd fd(::openat(directory, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
  struct stat before{}, after{};
  require(::fstat(fd.get(), &before) == 0 && S_ISREG(before.st_mode) &&
              before.st_size > 0 && static_cast<std::uintmax_t>(before.st_size) <= maximum,
          std::string(name) + " must be a nonempty bounded regular file");
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(before.st_size));
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const auto got = ::read(fd.get(), bytes.data() + offset, bytes.size() - offset);
    if (got < 0 && errno == EINTR) continue;
    require(got > 0, std::string(name) + " short read");
    offset += static_cast<std::size_t>(got);
  }
  std::uint8_t extra{};
  ssize_t got;
  do { got = ::read(fd.get(), &extra, 1); } while (got < 0 && errno == EINTR);
  require(got == 0 && ::fstat(fd.get(), &after) == 0 && stable(before, after),
          std::string(name) + " changed during the retained-FD read");
  return bytes;
}

std::filesystem::path admitted_root(const std::filesystem::path& path) {
  require(!path.empty() && path.native().find('\0') == std::string::npos,
          "invalid asset directory");
  for (const auto& component : path)
    require(component != "..", "asset directory traversal is forbidden");
  // Remove a trailing separator/dot without following a user symlink. Otherwise
  // open("symlink/", O_NOFOLLOW) could follow that final directory symlink.
  auto normalized = path.lexically_normal();
  while (normalized != normalized.root_path() && normalized.filename().empty())
    normalized = normalized.parent_path();
  return normalized;
}

std::array<std::uint8_t, 32> parse_pin(std::string_view hex) {
  require(hex.size() == 64 && hex.find_first_not_of("0123456789abcdef") == hex.npos,
          "trusted metadata SHA must be 64 lowercase hex characters");
  const auto nibble = [](char value) {
    return static_cast<unsigned>(value <= '9' ? value - '0' : value - 'a' + 10);
  };
  std::array<std::uint8_t, 32> result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = static_cast<std::uint8_t>((nibble(hex[i * 2]) << 4) | nibble(hex[i * 2 + 1]));
  return result;
}

struct Destroy {
  void operator()(MirageTextFrontend* handle) const noexcept {
    // The ABI catches Rust panics and returns a status. Destruction failure
    // cannot silently turn a partially retired text frontend into success.
    if (mirage_text_destroy(handle) != MIRAGE_TEXT_OK) std::terminate();
  }
};
using Handle = std::unique_ptr<MirageTextFrontend, Destroy>;

void require_sizing(MirageTextStatus status, std::size_t needed, const char* operation) {
  require((needed == 0 && status == MIRAGE_TEXT_OK) ||
              (needed != 0 && status == MIRAGE_TEXT_BUFFER_TOO_SMALL),
          std::string(operation) + " sizing failed, native status=" + std::to_string(status));
}
}  // namespace

struct TextInput::Impl {
  Handle frontend;
  std::vector<std::int64_t> prompt, eos;
};

TextInput::TextInput(const std::filesystem::path& build_assets,
                     std::string_view trusted_metadata_sha256,
                     std::string_view raw_utf8_prompt) : impl_(std::make_unique<Impl>()) {
  const auto pin = parse_pin(trusted_metadata_sha256);
  const auto root = admitted_root(build_assets);
  const Fd directory(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW |
                                            O_NONBLOCK | O_CLOEXEC));
  struct stat root_stat{};
  require(::fstat(directory.get(), &root_stat) == 0 && S_ISDIR(root_stat.st_mode),
          "asset root is not an opened directory");
  const auto metadata = read_child(directory.get(), "metadata.json", 64 * 1024);
  const auto tokenizer = read_child(directory.get(), "tokenizer.json", 32 * 1024 * 1024);
  MirageTextFrontend* raw = nullptr;
  const auto status = mirage_text_create(metadata.data(), metadata.size(), pin.data(),
                                        tokenizer.data(), tokenizer.size(), &raw);
  impl_->frontend.reset(raw);
  require_status(status, "authenticated create");
  require(raw != nullptr, "native create returned no frontend");

  // Native create has already checked the trusted metadata digest, strict
  // metadata schema and tokenizer digest. Parse these same immutable bytes;
  // never reopen a path to obtain EOS from a potentially substituted file.
  const auto authenticated = nlohmann::json::parse(metadata.begin(), metadata.end());
  for (const auto& value : authenticated.at("eos_token_ids")) {
    require(value.is_number_unsigned(), "EOS ID is not an unsigned integer");
    const auto id = value.get<std::uint64_t>();
    require(id <= std::numeric_limits<std::uint32_t>::max(), "EOS ID exceeds native range");
    std::uint8_t is_eos = 0;
    require_status(mirage_text_is_eos(raw, static_cast<std::uint32_t>(id), &is_eos), "EOS admission");
    require(is_eos == 1, "metadata EOS is not native-authenticated EOS");
    impl_->eos.push_back(static_cast<std::int64_t>(id));
  }
  const auto* text = reinterpret_cast<const std::uint8_t*>(raw_utf8_prompt.data());
  std::size_t needed = 0;
  const auto encode_status =
      mirage_text_encode(raw, text, raw_utf8_prompt.size(), 0, nullptr, 0, &needed);
  require_sizing(encode_status, needed, "prompt encode");
  std::vector<std::uint32_t> ids(needed);
  require_status(mirage_text_encode(raw, text, raw_utf8_prompt.size(), 0,
                                    ids.data(), ids.size(), &needed), "prompt encode");
  require(needed == ids.size(), "prompt encode extent changed");
  impl_->prompt.assign(ids.begin(), ids.end());
}

TextInput::~TextInput() noexcept = default;
std::span<const std::int64_t> TextInput::prompt_ids() const noexcept { return impl_->prompt; }
std::span<const std::int64_t> TextInput::eos_ids() const noexcept { return impl_->eos; }

std::string TextInput::decode(std::span<const std::int64_t> generated_ids) const {
  std::vector<std::uint32_t> ids;
  ids.reserve(generated_ids.size());
  for (const auto value : generated_ids) {
    require(value >= 0 && static_cast<std::uint64_t>(value) <=
                              std::numeric_limits<std::uint32_t>::max(),
            "decode ID is outside the native integer range");
    ids.push_back(static_cast<std::uint32_t>(value));
  }
  std::size_t needed = 0;
  const auto decode_status = mirage_text_decode(impl_->frontend.get(), ids.data(), ids.size(), 1,
                                               nullptr, 0, &needed);
  require_sizing(decode_status, needed, "display decode");
  std::string result(needed, '\0');
  require_status(mirage_text_decode(impl_->frontend.get(), ids.data(), ids.size(), 1,
                                    reinterpret_cast<std::uint8_t*>(result.data()),
                                    result.size(), &needed), "display decode");
  require(needed == result.size(), "display decode extent changed");
  return result;
}

}  // namespace mirage::experiments::full_target_runtime
