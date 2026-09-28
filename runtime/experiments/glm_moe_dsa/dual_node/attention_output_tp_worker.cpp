#include "attention_output_tp_runtime.hpp"
#include "peer_connection.hpp"

#include <charconv>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
std::uint32_t parse_u32(std::string_view text, const char* message) {
  std::uint32_t value{};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
    throw std::runtime_error(message);
  return value;
}
}  // namespace

int main(int argc, char** argv) {
  namespace d = mirage::experiments::glm_moe_dsa::dual_node;
  try {
    if (argc != 15 && argc != 17)
      throw std::runtime_error(
          "usage: attention_output_tp_worker LOCAL_IP PEER_IP PORT HALF_CUBIN "
          "QUANT_CUBIN KEY DEPLOYMENT_HEX CONNECTION_HEX RANK1_WEIGHT "
          "RANK1_SCALE RANK1_WEIGHT_SHA256 RANK1_SCALE_SHA256 "
          "HALF_CUBIN_SHA256 QUANT_CUBIN_SHA256 [FIRST_LAYER LAYER_COUNT]");
    std::string_view port_text(argv[3]);
    unsigned port{};
    const auto parsed = std::from_chars(port_text.data(),
                                        port_text.data() + port_text.size(), port);
    if (parsed.ec != std::errc{} || parsed.ptr != port_text.data() + port_text.size() ||
        port < 1024 || port > 65535)
      throw std::runtime_error("invalid TP2 Worker port");
    d::AttentionOutputTpWorkerInput input;
    input.local_ip = argv[1];
    input.peer_ip = argv[2];
    input.port = static_cast<std::uint16_t>(port);
    input.half_cubin_path = argv[4];
    input.quant_cubin_path = argv[5];
    input.key_path = argv[6];
    input.deployment = d::parse_digest(argv[7]);
    input.connection = d::parse_digest(argv[8]);
    input.rank1_weight_path = argv[9];
    input.rank1_scale_path = argv[10];
    input.rank1_weight_sha256 = d::parse_digest(argv[11]);
    input.rank1_scale_sha256 = d::parse_digest(argv[12]);
    input.half_cubin_sha256 = d::parse_digest(argv[13]);
    input.quant_cubin_sha256 = d::parse_digest(argv[14]);
    if (argc == 17) {
      input.first_layer = parse_u32(argv[15], "invalid TP2 Worker first layer");
      input.layer_count = parse_u32(argv[16], "invalid TP2 Worker layer count");
    }
    return d::run_attention_output_tp_worker(input);
  } catch (const std::exception& error) {
    std::cerr << "attention_output_tp_worker_failed=" << error.what() << '\n';
    return 1;
  }
}
