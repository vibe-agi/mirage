#include "fixed_routed_expert_contract.hpp"
#include "fixed_routed_expert_cuda.hpp"

#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"
#include "sha256.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::json;
using mirage::experiments::glm_moe_dsa::CudaExecutionResult;
using mirage::experiments::glm_moe_dsa::EvidenceGate;
using mirage::experiments::glm_moe_dsa::FixedInputPayload;
using mirage::experiments::glm_moe_dsa::PackageSelection;
using mirage::experiments::glm_moe_dsa::SelectionRequest;
using mirage::experiments::glm_moe_dsa::evidence_gate_name;
using mirage::experiments::glm_moe_dsa::fixed_route_count;
using mirage::experiments::glm_moe_dsa::load_and_select_package;
using mirage::experiments::glm_moe_dsa::make_fixed_input;
using mirage::experiments::glm_moe_dsa::run_fixed_routed_expert_cuda;
using mirage::experiments::glm_moe_dsa::verify_pack_integrity;

struct Arguments {
  std::filesystem::path package;
  std::filesystem::path report;
  SelectionRequest selection{3, {0, 1, 2, 3, 4, 5, 6, 7}, std::nullopt};
};

[[noreturn]] void usage_error(const std::string& message) {
  throw std::runtime_error(
      message +
      "\nusage: mirage_glm_moe_dsa_fixed_routed_expert_harness "
      "--package DIR --layer N [--route-experts 0,1,2,3,4,5,6,7] "
      "[--weak-alias-source-expert N] --report FILE.json");
}

std::uint32_t parse_uint32(const std::string_view text, const char* label) {
  std::uint32_t result = 0;
  const auto* first = text.data();
  const auto* last = first + text.size();
  const auto parsed = std::from_chars(first, last, result);
  if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != last) {
    usage_error(std::string("invalid ") + label + ": " + std::string(text));
  }
  return result;
}

std::array<std::uint32_t, fixed_route_count> parse_route_ids(
    const std::string_view text) {
  std::array<std::uint32_t, fixed_route_count> result{};
  std::size_t begin = 0;
  for (std::size_t index = 0; index < result.size(); ++index) {
    const auto end = text.find(',', begin);
    if ((end == std::string_view::npos) != (index + 1 == result.size())) {
      usage_error("--route-experts must contain exactly eight IDs");
    }
    const auto token = text.substr(
        begin, end == std::string_view::npos ? text.size() - begin : end - begin);
    result[index] = parse_uint32(token, "route Expert ID");
    begin = end == std::string_view::npos ? text.size() : end + 1;
  }
  return result;
}

Arguments parse_arguments(const int argc, char** argv) {
  Arguments result;
  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if (option == "--help") usage_error("fixed routed Expert numerical harness");
    if (index + 1 >= argc) usage_error("missing value for " + std::string(option));
    const std::string_view value(argv[++index]);
    if (option == "--package") {
      result.package = value;
    } else if (option == "--report") {
      result.report = value;
    } else if (option == "--layer") {
      result.selection.layer_id = parse_uint32(value, "layer ID");
    } else if (option == "--route-experts") {
      result.selection.route_expert_ids = parse_route_ids(value);
    } else if (option == "--weak-alias-source-expert") {
      result.selection.weak_alias_source_expert =
          parse_uint32(value, "weak alias source Expert ID");
    } else {
      usage_error("unknown option: " + std::string(option));
    }
  }
  if (result.package.empty() || result.report.empty()) {
    usage_error("--package and --report are required");
  }
  return result;
}

std::string sha256(const std::span<const std::byte> bytes) {
  return mirage::detail::sha256_hex(bytes);
}

template <typename Value>
std::span<const std::byte> bytes_of(const std::vector<Value>& values) {
  return std::as_bytes(std::span(values));
}

template <typename Value, std::size_t Size>
std::span<const std::byte> bytes_of(const std::array<Value, Size>& values) {
  return std::as_bytes(std::span(values));
}

void write_atomic(const std::filesystem::path& path,
                  const std::span<const std::byte> payload) {
  std::filesystem::create_directories(path.parent_path().empty()
                                          ? std::filesystem::path(".")
                                          : path.parent_path());
  const auto temporary = path.parent_path() /
                         ("." + path.filename().string() + ".partial");
  {
    std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
    if (!stream) throw std::runtime_error("cannot create " + temporary.string());
    stream.write(reinterpret_cast<const char*>(payload.data()),
                 static_cast<std::streamsize>(payload.size()));
    if (!stream) throw std::runtime_error("cannot write " + temporary.string());
    stream.flush();
    if (!stream) throw std::runtime_error("cannot flush " + temporary.string());
  }
  std::filesystem::rename(temporary, path);
}

void write_atomic_text(const std::filesystem::path& path,
                       const std::string& payload) {
  write_atomic(path, std::as_bytes(std::span(payload)));
}

float bf16_to_float(const std::uint16_t value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

Json output_statistics(const std::vector<std::uint16_t>& output) {
  bool finite = true;
  double sum = 0.0;
  double squared_l2 = 0.0;
  double minimum = std::numeric_limits<double>::infinity();
  double maximum = -std::numeric_limits<double>::infinity();
  for (const auto bits : output) {
    const auto value = static_cast<double>(bf16_to_float(bits));
    finite = finite && std::isfinite(value);
    sum += value;
    squared_l2 += value * value;
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  return Json{{"all_finite", finite},
              {"sum_fp64", sum},
              {"squared_l2_fp64", squared_l2},
              {"min", minimum},
              {"max", maximum}};
}

Json make_report(const Arguments& arguments, const PackageSelection& selection,
                 const FixedInputPayload& input,
                 const CudaExecutionResult& execution,
                 const std::filesystem::path& input_path,
                 const std::filesystem::path& output_path) {
  Json routes = Json::array();
  for (const auto& route : selection.routes) {
    routes.push_back(Json{{"route_index", route.route_index},
                          {"route_expert_id", route.route_expert_id},
                          {"source_expert_id", route.source_expert_id},
                          {"source_block_sha256", route.block_sha256},
                          {"pack_offset", route.pack_offset},
                          {"block_bytes", route.block_bytes},
                          {"unique_block_index", route.unique_block_index},
                          {"aliased",
                           route.route_expert_id != route.source_expert_id}});
  }
  const auto strong =
      selection.gate == EvidenceGate::bounded_eight_distinct_experts;
  const auto output_digest = sha256(bytes_of(execution.output_bf16));
  return Json{
      {"schema_version", 1},
      {"kind", "glm-moe-dsa-fixed-routed-expert-result"},
      {"status", "completed-not-compared"},
      {"target",
       Json{{"model_id", "zai-org/GLM-5.3"},
            {"revision", "187fb9fff6319062325ff825627ef6db084d9bc6"},
            {"config_sha256",
             "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"},
            {"source_layout_sha256",
             "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb"}}},
      {"evidence_gate",
       Json{{"name", evidence_gate_name(selection.gate)},
            {"weak", !strong},
            {"distinct_block_count", selection.distinct_block_count},
            {"p4_numerical_candidate", strong},
            {"official_top8_router_closure", false},
            {"note",
             strong
                 ? "eight real Blocks; fixed manual routes still require pinned upstream comparison"
                 : "one real Block aliased across eight route IDs; weak math/layout gate only"}}},
      {"package",
       Json{{"index_sha256", selection.package_index_sha256},
            {"pack_sha256", selection.pack_sha256},
            {"pack_bytes", selection.pack_bytes},
            {"kernel_id", "glm_moe_dsa.fp8_routed_expert.v1"},
            {"quantization_id", "glm-moe-dsa-fp8-block128-e8m0-v1"},
            {"target_sm", "sm_121"}}},
      {"fixed_input",
       Json{{"generator_id", "affine-mod257-qdiv64-bf16-v1"},
            {"byte_order", "little"},
            {"hidden",
             Json{{"dtype", "BF16"},
                  {"shape", {1, 6'144}},
                  {"bytes", input.hidden_bf16.size() * sizeof(std::uint16_t)},
                  {"sha256", input.hidden_sha256},
                  {"raw_file", input_path.filename().string()}}},
            {"route_ids",
             Json{{"dtype", "I32"},
                  {"shape", {1, 8}},
                  {"values", input.route_ids},
                  {"sha256", input.route_ids_sha256}}},
            {"route_weights",
             Json{{"dtype", "F32"},
                  {"shape", {1, 8}},
                  {"values", input.route_weights},
                  {"sha256", input.route_weights_sha256}}}}},
      {"routes", std::move(routes)},
      {"plugin",
       Json{{"abi_version", 1},
            {"plugin_id", execution.plugin_id},
            {"implementation", "scalar-cuda-correctness-reference"},
            {"online_python", false},
            {"online_pytorch", false},
            {"online_vllm_runtime", false},
            {"online_repack", false},
            {"online_jit", false},
            {"launch_time_cuda_malloc", false}}},
      {"execution",
       Json{{"tokens", 1},
            {"route_count", 8},
            {"workspace_bytes", 12'582'912},
            {"workspace_preallocated", true},
            {"blocks_materialized_before_launch", true},
            {"launch_milliseconds", execution.launch_milliseconds},
            {"free_bytes_before_launch", execution.free_bytes_before_launch},
            {"free_bytes_after_launch", execution.free_bytes_after_launch}}},
      {"hardware",
       Json{{"cuda_device", execution.cuda_device},
            {"compute_capability",
             {execution.compute_capability_major,
              execution.compute_capability_minor}},
            {"cuda_driver_version", execution.cuda_driver_version},
            {"cuda_runtime_version", execution.cuda_runtime_version},
            {"total_device_bytes", execution.total_device_bytes}}},
      {"output",
       Json{{"dtype", "BF16"},
            {"shape", {1, 6'144}},
            {"bytes", execution.output_bf16.size() * sizeof(std::uint16_t)},
            {"sha256", output_digest},
            {"raw_file", output_path.filename().string()},
            {"statistics", output_statistics(execution.output_bf16)}}},
      {"comparison",
       Json{{"pinned_upstream_oracle", "pending"},
            {"cosine_similarity", nullptr},
            {"normalized_rmse", nullptr},
            {"acceptance", "not-evaluated"}}},
      {"invocation",
       Json{{"layer_id", arguments.selection.layer_id},
            {"weak_alias_requested",
             arguments.selection.weak_alias_source_expert.has_value()}}},
  };
}

}  // namespace

int main(const int argc, char** argv) {
  try {
    static_assert(std::endian::native == std::endian::little,
                  "fixed numerical artifacts require little endian");
    const auto arguments = parse_arguments(argc, argv);
    const auto selection =
        load_and_select_package(arguments.package, arguments.selection);
    // Hash the complete bounded pack before a CUDA context can consume it.
    verify_pack_integrity(selection);
    const auto input = make_fixed_input(arguments.selection);
    const auto execution = run_fixed_routed_expert_cuda(selection, input);

    auto report_path = std::filesystem::absolute(arguments.report);
    const auto stem = report_path.stem().string();
    const auto input_path = report_path.parent_path() / (stem + ".input.bf16");
    const auto output_path = report_path.parent_path() / (stem + ".output.bf16");
    write_atomic(input_path, bytes_of(input.hidden_bf16));
    write_atomic(output_path, bytes_of(execution.output_bf16));
    const auto report = make_report(arguments, selection, input, execution,
                                    input_path, output_path);
    const auto encoded = report.dump(2) + "\n";
    write_atomic_text(report_path, encoded);
    std::cout << report.dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << Json{{"schema_version", 1},
                      {"kind", "glm-moe-dsa-fixed-routed-expert-error"},
                      {"status", "error"},
                      {"message", error.what()}}
                         .dump()
              << '\n';
    return 1;
  }
}
