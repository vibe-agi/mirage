#pragma once

#include <cstddef>
#include <cstdint>

namespace mirage {

struct DevicePageEntry {
  std::uintptr_t address;
  std::uint64_t generation;
  std::uint32_t ready;
};

static_assert(sizeof(DevicePageEntry) == 24);
static_assert(offsetof(DevicePageEntry, address) == 0);
static_assert(offsetof(DevicePageEntry, generation) == 8);
static_assert(offsetof(DevicePageEntry, ready) == 16);

}  // namespace mirage
