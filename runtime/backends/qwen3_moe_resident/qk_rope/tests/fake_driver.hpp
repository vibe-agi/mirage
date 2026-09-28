#pragma once
#include <cuda.h>
#include <array>
#include <cstdint>
namespace qwen_qk_fake {
enum class Api { none, current, module_load, function, function_load, launch };
struct State {
  CUcontext current{reinterpret_cast<void*>(0x1000)}, previous{};
  Api fail{Api::none};
  unsigned fail_at{1};
  int major{12}, minor{1}, sms{48};
  bool module_live{}, pending{}, prepared{};
  std::array<bool, 2> modules{};
  unsigned loads{}, unloads{}, function_loads{}, launches{}, launch_attempts{}, threads{}, grid{};
  CUstream stream{}, prepare_stream{};
  std::array<std::uintptr_t, 7> arguments{};
  std::array<std::uintptr_t, 3> prepare_arguments{};
  std::uint64_t position{};
  std::uintptr_t device_cursor{};
  std::uint32_t q_rows{}, k_rows{}, prepare_rows{};
  std::uintptr_t global_scratch{}, profile_scratch{};
};
extern State state;
void reset();
} // namespace qwen_qk_fake
