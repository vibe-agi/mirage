#include "shared_fixture.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace mirage::backends::glm_moe_dsa_resident::acceptance {
namespace {

void require(bool condition, const char* reason) {
  if (!condition) throw std::runtime_error(reason);
}

std::vector<std::byte> read(const std::filesystem::path& filename, std::size_t maximum) {
  require(std::filesystem::is_regular_file(std::filesystem::symlink_status(filename)),
          "fixture artifact must be a regular non-symlink file");
  const auto size = std::filesystem::file_size(filename);
  require(size > 0 && size <= maximum, "fixture artifact size differs");
  std::vector<std::byte> data(size);
  std::ifstream stream(filename, std::ios::binary);
  stream.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
  require(static_cast<std::size_t>(stream.gcount()) == data.size() && stream.peek() == EOF,
          "fixture artifact changed or could not be read");
  return data;
}

float bf16(const std::span<const std::byte> bytes, const std::size_t index) {
  const auto lo = std::to_integer<std::uint32_t>(bytes[index * 2]);
  const auto hi = std::to_integer<std::uint32_t>(bytes[index * 2 + 1]);
  return std::bit_cast<float>((lo | (hi << 8U)) << 16U);
}

struct Spec {
  const char* key;
  const char* view;
  const char* dtype;
  std::vector<int> shape;
  std::vector<int> stride;
  std::size_t bytes;
};

Fixture load_subset(const std::filesystem::path& root, const std::string& digest,
                    const std::span<const Spec> specs) {
  require(!std::filesystem::is_symlink(root) && std::filesystem::is_directory(root),
          "fixture root must be a non-symlink directory");
  const auto bytes = read(root / "receipt.json", 128 * 1024);
  const auto* begin = reinterpret_cast<const char*>(bytes.data());
  Fixture result{digest, nlohmann::json::parse(begin, begin + bytes.size()), {}};
  require(detail::sha256_hex(result.receipt.dump()) == digest,
          "fixture canonical receipt hash differs");
  const auto& j = result.receipt;
  require(j.at("schema_version") == 1 &&
          j.at("kind") == "glm-moe-dsa-layer3-routed-mlp-bridge-fixture" &&
          j.at("target").at("model_id") == "zai-org/GLM-5.3" &&
          j.at("target").at("revision") == "187fb9fff6319062325ff825627ef6db084d9bc6" &&
          j.at("input").at("capture_layer_id") == 3 &&
          j.at("bitwise_repeatable") == true,
          "fixture does not bind the official repeated layer-3 capture");
  require(j.at("resident_oracle").at("comparison") == "native-physical-storage-byte-exact" &&
          j.at("resident_oracle").at("verified_views") == 6 &&
          j.at("resident_oracle").at("capture_passes") == 2,
          "fixture final Resident operands lack native equality evidence");
  for (const auto& spec : specs) {
    const auto& row = spec.view == nullptr ? j.at("artifacts").at(spec.key) : j.at("resident_views").at(spec.view);
    require(row.at("dtype") == spec.dtype && row.at("shape") == spec.shape &&
            row.at("element_strides") == spec.stride && row.at("bytes") == spec.bytes,
            "fixture artifact physical descriptor differs");
    const auto filename = row.at("file").get<std::string>();
    require(!filename.empty() && filename != "." && filename != ".." &&
            filename.find('/') == std::string::npos && filename.find('\\') == std::string::npos,
            "fixture artifact is not a safe basename");
    auto payload = read(root / filename, spec.bytes);
    require(payload.size() == spec.bytes && detail::sha256_hex(payload) == row.at("sha256").get<std::string>(),
            "fixture artifact content hash differs");
    result.artifacts.emplace(spec.key, std::move(payload));
  }
  return result;
}

}  // namespace

Fixture load_fixture(const std::filesystem::path& root, const std::string& digest) {
  const std::array specs{
      Spec{"ffn_input",nullptr,"bf16",{1,6144},{6144,1},12288},
      Spec{"routed_output",nullptr,"bf16",{1,6144},{6144,1},12288},
      Spec{"shared_output",nullptr,"bf16",{1,6144},{6144,1},12288},
      Spec{"combined_output",nullptr,"bf16",{1,6144},{6144,1},12288},
      Spec{"w13","resident.layer.3.shared.gate_up.weight","fp8_e4m3",{4096,6144},{6144,1},25165824},
      Spec{"s13","resident.layer.3.shared.gate_up.inverse_scale","int32",{4096,12},{1,4096},196608},
      Spec{"w2","resident.layer.3.shared.down.weight","fp8_e4m3",{6144,2048},{2048,1},12582912},
      Spec{"s2","resident.layer.3.shared.down.inverse_scale","int32",{6144,4},{1,6144},98304}};
  return load_subset(root, digest, specs);
}

Fixture load_router_fixture(const std::filesystem::path& root,
                            const std::string& digest) {
  const std::array specs{
      Spec{"ffn_input",nullptr,"bf16",{1,6144},{6144,1},12288},
      Spec{"router_logits",nullptr,"fp32",{1,256},{256,1},1024},
      Spec{"route_ids",nullptr,"int32",{1,8},{8,1},32},
      Spec{"route_weights",nullptr,"fp32",{1,8},{8,1},32},
      Spec{"weight","resident.layer.3.router.weight","bf16",{256,6144},{6144,1},3145728},
      Spec{"bias","resident.layer.3.router.correction_bias","fp32",{256},{1},1024}};
  return load_subset(root, digest, specs);
}

nlohmann::json compare_bf16(const std::span<const std::byte> actual,
                           const std::span<const std::byte> expected) {
  require(actual.size() == expected.size() && actual.size() != 0 && actual.size() % 2 == 0,
          "BF16 comparison extents differ");
  double dot=0, aa=0, bb=0, error=0, max_abs=0;
  std::size_t exact=0; bool finite=true;
  for (std::size_t i=0; i<actual.size()/2; ++i) {
    const double a=bf16(actual,i), b=bf16(expected,i);
    finite = finite && std::isfinite(a) && std::isfinite(b);
    dot += a*b; aa += a*a; bb += b*b;
    error += (a-b)*(a-b); max_abs=std::max(max_abs,std::fabs(a-b));
    if (actual[2*i]==expected[2*i] && actual[2*i+1]==expected[2*i+1]) ++exact;
  }
  const double cosine=aa==0 && bb==0 ? 1 : aa==0 || bb==0 ? 0 : dot/std::sqrt(aa*bb);
  const double nrmse=bb==0 ? (error==0 ? 0 : std::numeric_limits<double>::infinity()) : std::sqrt(error/bb);
  return {{"all_finite",finite},{"bitwise_equal",exact==actual.size()/2},
          {"exact_elements",exact},{"cosine",cosine},{"normalized_rmse",nrmse},{"max_abs",max_abs},
          {"passed",finite && cosine>=0.9999 && nrmse<=0.01}};
}

}  // namespace mirage::backends::glm_moe_dsa_resident::acceptance
