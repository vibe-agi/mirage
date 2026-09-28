#include "lm_head_tp_runtime.hpp"
#include "peer_connection.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
  namespace d = mirage::experiments::glm_moe_dsa::dual_node;
  try {
    if (argc != 9)
      throw std::runtime_error(
          "usage: lm_head_tp_worker LOCAL_IP PEER_IP PORT KEY DEPLOYMENT_HEX "
          "CONNECTION_HEX RANK1_WEIGHT RANK1_WEIGHT_SHA256");
    std::string_view port_text(argv[3]);
    unsigned port{};
    const auto parsed = std::from_chars(
        port_text.data(), port_text.data() + port_text.size(), port);
    if (parsed.ec != std::errc{} ||
        parsed.ptr != port_text.data() + port_text.size() || port < 1024 ||
        port > 65535)
      throw std::runtime_error("invalid LM-head TP2 Worker port");
    d::LmHeadTpWorkerInput input;
    input.local_ip = argv[1];
    input.peer_ip = argv[2];
    input.port = static_cast<std::uint16_t>(port);
    input.key_path = argv[4];
    input.deployment = d::parse_digest(argv[5]);
    input.connection = d::parse_digest(argv[6]);
    input.rank1_weight_path = argv[7];
    input.rank1_weight_sha256 = d::parse_digest(argv[8]);
    return d::run_lm_head_tp_worker(input);
  } catch (const std::exception& error) {
    std::cerr << "lm_head_tp_worker_failed=" << error.what() << '\n';
    return 1;
  }
}
