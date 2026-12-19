#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <utility>

namespace mirage::k31::v2 {

// Worker-local transient images, separate from graph and NVMe storage.
// Rejected admissions are misses and never shorten a prompt.
class TurnCache {
  struct Entry {
    std::unique_ptr<uint8_t[]> data;
    std::string key;
    size_t bytes = 0;
  };
  std::array<Entry, 2> entries;

 public:
  static constexpr size_t budget = 896ull << 20;
  static constexpr size_t reserve = 8ull << 30;

  bool has(size_t slot, const std::string& key, size_t bytes) const {
    const auto& e = entries.at(slot);
    return e.data && e.bytes == bytes && e.key == key;
  }

  template <typename Copy>
  bool put(size_t slot, const std::string& key, size_t bytes, size_t available, Copy copy) {
    auto& e = entries.at(slot);
    const size_t old = e.bytes;
    e = {};
    if (!bytes || bytes > budget - entries[1 - slot].bytes ||
        available < reserve || bytes > available - reserve + old) return false;
    std::unique_ptr<uint8_t[]> data(new (std::nothrow) uint8_t[bytes]);
    if (!data || !copy(data.get())) return false;
    e = {std::move(data), key, bytes};
    return true;
  }

  template <typename Copy>
  bool take(size_t slot, const std::string& key, size_t bytes, Copy copy) {
    if (!has(slot, key, bytes)) return false;
    auto& e = entries.at(slot);
    const bool ok = copy(e.data.get());
    e = {};
    return ok;
  }
};

}  // namespace mirage::k31::v2
