#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace mirage::k31 {

// One-way, bounded transfers between consecutive pipeline stages.
// Setup uses the same stdin/stdout channels as ordinary worker commands.
class BulkLink {
public:
  explicit BulkLink(unsigned rank);
  ~BulkLink();
  void* buffer() const;
  void receive(std::uint32_t position, std::size_t bytes);
  void send(std::uint32_t position, std::size_t bytes);

private:
  struct State;
  std::unique_ptr<State> state;
};
} // namespace mirage::k31
