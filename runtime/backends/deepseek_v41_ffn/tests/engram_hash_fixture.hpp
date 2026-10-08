#pragma once
// Literal hash fixtures are original DeepSeek oracle inputs/outputs, SHA-bound
// to the recovered receipt. SHA-256 code is from v41_fp8_gemv_test.cu (FIPS180-4).
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::backends::deepseek_v41_ffn::tests {

inline std::string sha256_hex(const std::vector<unsigned char>& data) {
  static constexpr std::array<std::uint32_t, 64> k{
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
      0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
      0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
      0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
      0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
      0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
      0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
      0xc67178f2};
  std::array<std::uint32_t, 8> h{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::vector<unsigned char> message(data);
  const std::uint64_t bits = static_cast<std::uint64_t>(data.size()) * 8;
  message.push_back(0x80);
  while (message.size() % 64 != 56) message.push_back(0);
  for (int shift = 56; shift >= 0; shift -= 8)
    message.push_back(static_cast<unsigned char>(bits >> shift));
  const auto rotr = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  for (std::size_t offset = 0; offset < message.size(); offset += 64) {
    std::array<std::uint32_t, 64> w{};
    for (int i = 0; i < 16; ++i)
      w[i] = static_cast<std::uint32_t>(message[offset + 4 * i]) << 24 |
             static_cast<std::uint32_t>(message[offset + 4 * i + 1]) << 16 |
             static_cast<std::uint32_t>(message[offset + 4 * i + 2]) << 8 |
             static_cast<std::uint32_t>(message[offset + 4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    auto v = h;
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
      const std::uint32_t choose = (v[4] & v[5]) ^ (~v[4] & v[6]);
      const std::uint32_t t1 = v[7] + s1 + choose + k[i] + w[i];
      const std::uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
      const std::uint32_t majority = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
      v = {t1 + s0 + majority, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
    }
    for (int i = 0; i < 8; ++i) h[i] += v[i];
  }
  std::string hex;
  for (const auto word : h) {
    char buffer[9];
    std::snprintf(buffer, sizeof(buffer), "%08x", word);
    hex += buffer;
  }
  return hex;
}

struct HashFixtureArtifact {
  const char* name;
  std::size_t bytes;
  const char* sha256;
};
inline constexpr std::array<HashFixtureArtifact, 11> hash_fixture_artifacts{{
    {"receipt.json", 3160, "2c882d2594248377a89643773a6b257d32bddf803b80ab2f5d017a1c96433536"},
    {"token_map.i32", 517120, "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"},
    {"primes.i64", 384, "ed542f58c4b3593c4120e899620231785b695dfc61bcc3d04b61b113abd9cf9e"},
    {"offsets.i64", 384, "edf229962df441c86f9c20cbc126579dd548421e231250b146ee6f5bea0b2f8b"},
    {"multipliers.i64", 64, "7345f44ec93e965df6581af59c78a5dd6efba7be2e855486450a6594d7ebd7c6"},
    {"prefill_ids.i64", 64, "11143adf30547d8798217f635853e76f02b6a97c8d85c7d451012360385544bb"},
    {"prefill_mask.u8", 8, "e59c494f3c0b8cc550233754184883d5358672bf26e92e6c8b867924c2c0fc7a"},
    {"prefill_hashes.i64", 3072, "d9a10544e478cbb304cbc47d2888e90fbf2df9ee0e2db5c34ad0e9e15af3c423"},
    {"decode_ids.i64", 24, "0314300bd989a13fc4b61efceea796e8c4dc1f2c7594935c336c03dfd6ad8a0c"},
    {"decode_mask.u8", 3, "75c8fd04ad916aec3e3d5cb76a452b116b3d4d0912a0a485e9fb8e3d240e210c"},
    {"decode_hashes.i64", 1152, "1da77ccdb9f08b85999dcfcb2d2739eb4661796e37021a2abcceac1ae4f16521"},
}};

inline std::vector<unsigned char> read_hash_fixture_artifact(
    const std::filesystem::path& root, const HashFixtureArtifact& record) {
  const auto path = root / record.name;
  if (std::filesystem::is_symlink(std::filesystem::symlink_status(path)) ||
      !std::filesystem::is_regular_file(path))
    throw std::runtime_error("missing or symlink fixture: " + path.string());
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() != static_cast<std::streamoff>(record.bytes))
    throw std::runtime_error("fixture size mismatch: " + path.string());
  std::vector<unsigned char> data(record.bytes);
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(data.data()), data.size()) ||
      sha256_hex(data) != record.sha256)
    throw std::runtime_error("fixture SHA-256 mismatch: " + path.string());
  return data;
}

template <class T>
inline std::vector<T> hash_fixture_values(const std::vector<unsigned char>& bytes) {
  static_assert(std::endian::native == std::endian::little);
  if (bytes.size() % sizeof(T)) throw std::runtime_error("invalid fixture element size");
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

struct HashFixtureCall {
  int start;
  std::vector<std::int64_t> ids, expected_hashes;
  std::vector<std::uint8_t> mask;
};
struct HashFixture {
  std::vector<std::int32_t> token_map;
  std::vector<std::int64_t> primes, offsets, multipliers;
  std::array<HashFixtureCall, 2> calls;
};

inline HashFixture load_hash_fixture(const std::filesystem::path& root) {
  std::array<std::vector<unsigned char>, 11> data;
  for (std::size_t i = 0; i < data.size(); ++i)
    data[i] = read_hash_fixture_artifact(root, hash_fixture_artifacts[i]);
  HashFixture result{
      hash_fixture_values<std::int32_t>(data[1]),
      hash_fixture_values<std::int64_t>(data[2]),
      hash_fixture_values<std::int64_t>(data[3]),
      hash_fixture_values<std::int64_t>(data[4]),
      {{{0, hash_fixture_values<std::int64_t>(data[5]),
           hash_fixture_values<std::int64_t>(data[7]), data[6]},
        {8, hash_fixture_values<std::int64_t>(data[8]),
           hash_fixture_values<std::int64_t>(data[10]), data[9]}}}};
  for (const auto& call : result.calls) {
    if (call.ids.empty() || call.ids.size() != call.mask.size() ||
        call.expected_hashes.size() != call.ids.size() * 2 * 24)
      throw std::runtime_error("invalid or empty original hash fixture call");
    for (std::size_t i = 0; i < call.ids.size(); ++i)
      if (call.ids[i] < 0 || static_cast<std::size_t>(call.ids[i]) >= result.token_map.size() ||
          call.mask[i] > 1)
        throw std::runtime_error("original hash fixture ID/mask is invalid");
  }
  return result;
}

}  // namespace mirage::backends::deepseek_v41_ffn::tests
