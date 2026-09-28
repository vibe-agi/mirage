#pragma once
#include <cstddef>
#include <cstdint>
namespace mirage::backends::qwen3_moe_resident::resident_data {
struct ExpectedBinding {
  std::uint64_t page_index;
  std::uint64_t generation;
  std::uint64_t address;
};
static_assert(sizeof(ExpectedBinding)==24 && offsetof(ExpectedBinding,generation)==8 && offsetof(ExpectedBinding,address)==16);
inline constexpr std::size_t expert_count=128,projection_map_bytes=32768,metadata_offset=65536,image_bytes=68608;
enum Status : std::uint32_t {
  invalid_id=1,duplicate_id=2,invalid_page=4,not_ready=8,stale_generation=16,address_mismatch=32,invalid_arguments=64,
};
}
