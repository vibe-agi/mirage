#include "target_manifest.hpp"
#include "strict_json.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace mirage::experiments::deepseek_v41::serve {
namespace fs = std::filesystem;
namespace {
void require(bool value, const char* reason) {
  if (!value) throw std::runtime_error(reason);
}
}
TargetManifestV1 read_target_manifest(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  require(static_cast<bool>(stream) && fs::is_regular_file(path), "target manifest is not a regular file");
  const std::string payload((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
  const auto value = mirage::detail::parse_strict_json(payload);
  require(value.is_object() && value.contains("schema_version") &&
          value.at("schema_version").is_number_integer(), "target manifest schema differs");
  const auto schema = value.at("schema_version").get<std::int64_t>();
  require((schema == 1 && value.size() == 16 && !value.contains("release_build_id")) ||
          (schema == 2 && value.size() == 17 && value.contains("release_build_id")),
          "target manifest field set differs");
  for (const auto* name : {"schema_version", "kind", "source_revision", "overlay_sha256",
       "build_id", "layout_sha256", "package_sha256", "activation_sha256", "model_id",
       "kernel_id", "target_sm", "code_arch", "quantization_id", "served_model",
       "block_bytes", "workspace_bytes_per_token"})
    require(value.contains(name), "target manifest missing field");
  require(value.at("kind") == "mirage.v41.target", "target manifest kind differs");
  const auto hex = [](const std::string& s) { return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }); };
  TargetManifestV1 result{value.at("source_revision"), value.at("overlay_sha256"), value.at("build_id"), value.at("layout_sha256"), {}, {}, value.at("model_id"), value.at("kernel_id"), value.at("target_sm"), value.at("code_arch"), value.at("quantization_id"), value.at("served_model"), value.at("block_bytes"), value.at("workspace_bytes_per_token"), 0, {}};
  result.schema_version = static_cast<std::uint32_t>(schema);
  if (schema == 2) {
    require(value.at("release_build_id").is_string(), "target manifest release ID is not a string");
    result.release_build_id = value.at("release_build_id").get<std::string>();
    require(hex(*result.release_build_id), "target manifest release ID differs");
  }
  require(result.source_revision == "3431dde3247c13b5957f682b1e3c6fcae2566079" &&
              result.overlay_sha256 == "5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5" &&
              hex(result.overlay_sha256) &&
              hex(result.build_id) && hex(result.layout_sha256),
          "target manifest source/build/hash identity differs");
  for (const auto& [name, target] : {std::pair{"package_sha256", &result.package_sha256}, std::pair{"activation_sha256", &result.activation_sha256}}) { require(value.at(name).is_array() && value.at(name).size() == 2, "target manifest rank hash count differs"); for (std::size_t i=0;i<2;++i) { target->at(i)=value.at(name).at(i); require(hex(target->at(i)), "target manifest rank hash differs"); } }
  require(result.model_id == "nvidia/DeepSeek-V4.1-Flash-NVFP4" && result.kernel_id == "deepseek_v41.nvfp4_routed_expert.v1" && result.target_sm == "sm_121" && result.code_arch == "sm_121a" && result.quantization_id == "nvfp4-e2m1-e4m3-group16-w4a4-v1" && result.block_bytes == 19'910'656 && result.workspace_bytes_per_token == 11'149'568 && result.layout_sha256 == "297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510" && result.served_model == "deepseek-v4.1-flash", "target manifest identity differs");
  return result;
}
}
