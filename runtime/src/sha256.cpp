// Intentional OpenSSL 3.x low-level API: a real SDK stack context avoids the
// per-digest provider allocation in EVP. See native-sha256-d5-decision.md.
#define OPENSSL_SUPPRESS_DEPRECATED
#include "sha256.hpp"

#include <stdexcept>

namespace mirage::detail {

Sha256::Sha256() {
  if (SHA256_Init(&state_) != 1) {
    throw std::runtime_error("SHA-256 initialization failed");
  }
}

void Sha256::update(const std::byte* input, const std::size_t bytes) {
  if (finished_) {
    throw std::logic_error("SHA-256 update after finish");
  }
  constexpr auto maximum_input_bytes = UINT64_MAX / 8U;
  if (bytes > maximum_input_bytes - input_bytes_) {
    throw std::overflow_error("SHA-256 input is too large");
  }
  if (bytes != 0 && input == nullptr) {
    throw std::invalid_argument("SHA-256 input pointer is null");
  }
  if (bytes == 0) return;
  if (SHA256_Update(&state_, input, bytes) != 1) {
    finished_ = true;
    throw std::runtime_error("SHA-256 update failed");
  }
  input_bytes_ += bytes;
}

std::array<std::byte, 32> Sha256::finish() {
  if (finished_) {
    throw std::logic_error("SHA-256 finish called twice");
  }
  finished_ = true;
  std::array<std::byte, 32> output{};
  if (SHA256_Final(reinterpret_cast<unsigned char*>(output.data()), &state_) != 1) {
    throw std::runtime_error("SHA-256 finalization failed");
  }
  return output;
}

std::string sha256_hex(const std::span<const std::byte> input) {
  Sha256 digest;
  digest.update(input.data(), input.size());
  const auto bytes = digest.finish();
  constexpr char digits[] = "0123456789abcdef";
  std::string output(bytes.size() * 2, '0');
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    const auto value = std::to_integer<unsigned char>(bytes[index]);
    output[index * 2] = digits[value >> 4U];
    output[index * 2 + 1] = digits[value & 0x0fU];
  }
  return output;
}

std::string sha256_hex(const std::string& input) {
  return sha256_hex(std::as_bytes(std::span(input.data(), input.size())));
}

}  // namespace mirage::detail
