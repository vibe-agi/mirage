#pragma once

#include "transport.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace mirage::expert_transport {

struct PeerEndpoint {
  std::string local_ip;
  std::string peer_ip;
  std::uint16_t port{};
};

class PeerConnection final {
 public:
  PeerConnection(bool server, const PeerEndpoint&, Deadline,
                 const std::atomic_bool& cancelled);
  ~PeerConnection();
  PeerConnection(const PeerConnection&) = delete;
  PeerConnection& operator=(const PeerConnection&) = delete;

  [[nodiscard]] int fd() const noexcept { return fd_; }
  void close() noexcept;

 private:
  int fd_{-1};
};

[[nodiscard]] Digest private_key(const std::filesystem::path&);
[[nodiscard]] Digest parse_digest(std::string_view);
[[nodiscard]] std::string read_regular_file(const std::filesystem::path&,
                                            std::size_t maximum_bytes);

}  // namespace mirage::expert_transport
