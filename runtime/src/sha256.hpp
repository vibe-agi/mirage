#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <openssl/sha.h>

namespace mirage::detail {

class Sha256 {
 public:
  Sha256();
  void update(const std::byte* input, std::size_t bytes);
  [[nodiscard]] std::array<std::byte, 32> finish();

 private:
  SHA256_CTX state_{};
  std::uint64_t input_bytes_{0};
  bool finished_{false};
};

[[nodiscard]] std::string sha256_hex(std::span<const std::byte> input);
[[nodiscard]] std::string sha256_hex(const std::string& input);

}  // namespace mirage::detail
