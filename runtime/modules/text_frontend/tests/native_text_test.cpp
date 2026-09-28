#include "text_frontend.h"
#include "sha256.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
using Json = nlohmann::json;
void require(bool condition, const std::string& detail) {
  if (!condition) throw std::runtime_error(detail);
}

std::string read_file(const std::filesystem::path& path) {
  const auto fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  require(fd >= 0, "cannot open regular test asset: " + path.string());
  struct Close { int fd; ~Close() { ::close(fd); } } close{fd};
  struct stat before{}, after{};
  require(::fstat(fd, &before) == 0 && S_ISREG(before.st_mode) && before.st_size >= 0 &&
              before.st_size <= 64 * 1024 * 1024, "non-regular or oversized test asset");
  std::string bytes(static_cast<std::size_t>(before.st_size), '\0');
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const auto got = ::read(fd, bytes.data() + offset, bytes.size() - offset);
    if (got < 0 && errno == EINTR) continue;
    require(got > 0, "short test-asset read");
    offset += static_cast<std::size_t>(got);
  }
  require(::fstat(fd, &after) == 0 && before.st_dev == after.st_dev &&
              before.st_ino == after.st_ino && before.st_size == after.st_size &&
              before.st_mtime == after.st_mtime && before.st_ctime == after.st_ctime,
          "test asset changed during read");
  return bytes;
}

std::array<std::uint8_t, 32> digest(const std::string& value) {
  require(value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos,
          "expected lowercase SHA-256 pin");
  std::array<std::uint8_t, 32> result{};
  for (std::size_t i = 0; i != result.size(); ++i)
    result[i] = static_cast<std::uint8_t>(std::stoul(value.substr(i * 2, 2), nullptr, 16));
  return result;
}

std::vector<std::uint32_t> encode(MirageTextFrontend* frontend, const std::string& text,
                                bool special) {
  std::size_t needed = SIZE_MAX;
  auto status = mirage_text_encode(frontend, reinterpret_cast<const std::uint8_t*>(text.data()),
                                  text.size(), special, nullptr, 0, &needed);
  require((needed == 0 && status == MIRAGE_TEXT_OK) || status == MIRAGE_TEXT_BUFFER_TOO_SMALL,
          "encode sizing failed");
  std::vector<std::uint32_t> ids(needed);
  status = mirage_text_encode(frontend, reinterpret_cast<const std::uint8_t*>(text.data()),
                             text.size(), special, ids.data(), ids.size(), &needed);
  require(status == MIRAGE_TEXT_OK && ids.size() == needed, "encode failed");
  return ids;
}

std::string decode(MirageTextFrontend* frontend, const std::vector<std::uint32_t>& ids,
                   bool special) {
  std::size_t needed = SIZE_MAX;
  auto status = mirage_text_decode(frontend, ids.data(), ids.size(), special, nullptr, 0, &needed);
  require((needed == 0 && status == MIRAGE_TEXT_OK) || status == MIRAGE_TEXT_BUFFER_TOO_SMALL,
          "decode sizing failed");
  std::string text(needed, '\0');
  status = mirage_text_decode(frontend, ids.data(), ids.size(), special,
                             reinterpret_cast<std::uint8_t*>(text.data()), text.size(), &needed);
  require(status == MIRAGE_TEXT_OK && text.size() == needed, "decode failed");
  return text;
}

void tiny_official_literals(MirageTextFrontend* frontend) {
  require(encode(frontend, "!", false) == std::vector<std::uint32_t>{0}, "literal ! token differs");
  require(encode(frontend, "A", false) == std::vector<std::uint32_t>{32}, "literal A token differs");
  require(encode(frontend, "a", false) == std::vector<std::uint32_t>{64}, "literal a token differs");
  require(encode(frontend, "", false).empty(), "empty text differs");
  require(decode(frontend, {0, 32, 64}, false) == "!Aa", "literal decode differs");
  for (const auto id : {154820U, 154827U, 154829U}) {
    std::uint8_t eos = 0;
    require(mirage_text_is_eos(frontend, id, &eos) == MIRAGE_TEXT_OK && eos == 1,
            "one of the three official EOS IDs differs");
  }
  for (const auto id : {154856U, 154879U, 154880U, UINT32_MAX}) {
    std::uint8_t output = 0xa5;
    std::size_t needed = SIZE_MAX;
    require(mirage_text_decode(frontend, &id, 1, 0, &output, 1, &needed) == MIRAGE_TEXT_UNKNOWN_TOKEN &&
                output == 0xa5 && needed == 0, "unknown/padded head ID was not rejected");
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3 || argc == 5,
            "usage: native_text_test ASSETS_DIR METADATA_SHA256 [OFFICIAL_ORACLE ORACLE_SHA256]");
    const auto root = std::filesystem::path(argv[1]);
    const auto metadata = read_file(root / "metadata.json");
    const auto tokenizer = read_file(root / "tokenizer.json");
    const auto pin = digest(argv[2]);
    MirageTextFrontend* raw = nullptr;
    require(mirage_text_create(reinterpret_cast<const std::uint8_t*>(metadata.data()), metadata.size(),
                              pin.data(), reinterpret_cast<const std::uint8_t*>(tokenizer.data()),
                              tokenizer.size(), &raw) == MIRAGE_TEXT_OK && raw,
            "authenticated native create failed");
    const auto destroy = [](MirageTextFrontend* value) { mirage_text_destroy(value); };
    std::unique_ptr<MirageTextFrontend, decltype(destroy)> frontend(raw, destroy);
    tiny_official_literals(raw);
    std::size_t compared = 0;
    if (argc == 5) {
      const auto oracle_bytes = read_file(argv[3]);
      digest(argv[4]);
      require(mirage::detail::sha256_hex(oracle_bytes) == argv[4], "official Oracle hash differs");
      const auto oracle = Json::parse(oracle_bytes);
      require(oracle.at("schema_version") == 1 && oracle.at("kind") == "mirage-official-text-reference" &&
                  oracle.at("expected_only") == true && oracle.at("metadata_sha256") == argv[2] &&
                  oracle.at("source").at("model_id") == "zai-org/GLM-5.3" &&
                  oracle.at("source").at("revision") == "187fb9fff6319062325ff825627ef6db084d9bc6" &&
                  oracle.at("provider").at("class") == "TokenizersBackend" &&
                  oracle.at("cases").size() == 11 && oracle.at("special_tokens").size() == 18,
              "official Oracle scope or identity differs");
      std::set<std::string> seen;
      for (const auto& row : oracle.at("cases")) {
        require(seen.insert(row.at("name").get<std::string>()).second && row.at("encodings").size() == 2,
                "duplicate or incomplete official case");
        std::set<bool> flags;
        for (const auto& expected : row.at("encodings")) {
          const auto add = expected.at("add_special_tokens").get<bool>();
          require(flags.insert(add).second, "duplicate add-special encoding");
          const auto ids = encode(raw, row.at("text").get<std::string>(), add);
          require(ids == expected.at("ids").get<std::vector<std::uint32_t>>(), "official encode differs: " + row.at("name").get<std::string>());
          require(decode(raw, ids, false) == expected.at("decoded_keep_special").get<std::string>(), "official decode keep differs");
          require(decode(raw, ids, true) == expected.at("decoded_skip_special").get<std::string>(), "official decode skip differs");
          ++compared;
        }
      }
      std::set<std::uint32_t> eos_ids;
      for (const auto& row : oracle.at("special_tokens")) {
        const auto id = row.at("id").get<std::uint32_t>();
        const auto ids = encode(raw, row.at("content").get<std::string>(), false);
        require(ids == std::vector<std::uint32_t>{id} && ids == row.at("ids").get<std::vector<std::uint32_t>>(), "official special mapping differs");
        std::uint8_t eos = 0;
        require(mirage_text_is_eos(raw, id, &eos) == MIRAGE_TEXT_OK && bool(eos) == row.at("is_eos").get<bool>(), "official EOS differs");
        if (eos) eos_ids.insert(id);
      }
      require(eos_ids == std::set<std::uint32_t>{154820, 154827, 154829} &&
                  oracle.at("eos_token_ids") == Json::array({154820, 154827, 154829}), "official EOS set differs");
    }
    require(mirage_text_destroy(frontend.release()) == MIRAGE_TEXT_OK, "native destroy failed");
    std::cout << "native_text_literals_passed=true official_encodings_compared=" << compared
              << " unknown_ids_rejected=4\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "native_text_failure=" << error.what() << '\n';
    return 1;
  }
}
