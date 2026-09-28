#include "attention_output_tp_runtime.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>

#include <sys/stat.h>

namespace d = mirage::experiments::glm_moe_dsa::dual_node;
namespace t = mirage::expert_transport;

namespace {
constexpr std::size_t kWeightBytes = 50'331'648;
constexpr std::size_t kScaleBytes = 393'216;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
t::Digest pattern(std::byte value) {
  t::Digest result{};
  result.fill(value);
  return result;
}
t::Digest zeros(std::size_t bytes) {
  std::array<std::byte, 64 * 1024> block{};
  mirage::detail::Sha256 digest;
  while (bytes != 0) {
    const auto count = std::min(bytes, block.size());
    digest.update(block.data(), count);
    bytes -= count;
  }
  return digest.finish();
}
void sparse(const std::filesystem::path& path, std::size_t bytes) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  require(file.good() && bytes != 0, "cannot create sparse test input");
  file.seekp(static_cast<std::streamoff>(bytes - 1));
  file.put('\0');
  file.close();
  require(file.good(), "cannot finish sparse test input");
}
struct Temp final {
  std::filesystem::path root;
  Temp() {
    std::array<char, 64> name{};
    constexpr char value[] = "/tmp/mirage-oproj-tp-digest.XXXXXX";
    std::copy(std::begin(value), std::end(value), name.begin());
    const auto* created = ::mkdtemp(name.data());
    require(created != nullptr, "cannot create digest test directory");
    root = created;
  }
  ~Temp() {
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
  }
};
void rejected(const d::AttentionOutputTpWorkerInput& input,
              const char* expected) {
  try {
    (void)d::run_attention_output_tp_worker(input);
  } catch (const std::runtime_error& error) {
    require(std::string(error.what()) == expected, "wrong digest rejection changed");
    return;
  }
  throw std::runtime_error("wrong operand digest was accepted");
}
}  // namespace

int main() {
  Temp temp;
  const auto key = temp.root / "key";
  const auto weight = temp.root / "weight";
  const auto scale = temp.root / "scale";
  const auto half = temp.root / "half.cubin";
  const auto quant = temp.root / "quant.cubin";
  {
    std::ofstream file(key, std::ios::binary | std::ios::trunc);
    const std::array<std::byte, 32> bytes = pattern(std::byte{1});
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    require(file.good(), "cannot write digest test key");
  }
  require(::chmod(key.c_str(), 0600) == 0, "cannot protect digest test key");
  sparse(weight, kWeightBytes);
  sparse(scale, kScaleBytes);
  sparse(half, 1);
  sparse(quant, 1);
  d::AttentionOutputTpWorkerInput input;
  input.local_ip = "10.0.0.1";
  input.peer_ip = "10.0.0.2";
  input.port = 12345;
  input.half_cubin_path = half;
  input.quant_cubin_path = quant;
  input.key_path = key;
  input.rank1_weight_path = weight;
  input.rank1_scale_path = scale;
  input.deployment = pattern(std::byte{2});
  input.connection = pattern(std::byte{3});
  input.half_cubin_sha256 = pattern(std::byte{6});
  input.quant_cubin_sha256 = pattern(std::byte{7});
  input.rank1_weight_sha256 = pattern(std::byte{4});
  input.rank1_scale_sha256 = zeros(kScaleBytes);
  rejected(input,
           "attention-output TP2 Worker rank1 weight SHA-256 differs");
  input.rank1_weight_sha256 = zeros(kWeightBytes);
  input.rank1_scale_sha256 = pattern(std::byte{5});
  rejected(input,
           "attention-output TP2 Worker rank1 scale SHA-256 differs");
  input.rank1_scale_sha256 = zeros(kScaleBytes);
  rejected(input,
           "attention-output TP2 Worker native preload/digest failed");
}
