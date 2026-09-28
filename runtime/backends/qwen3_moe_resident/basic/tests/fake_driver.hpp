#pragma once
#include <cuda.h>
#include <array>
#include <cstddef>
#include <cstdint>
namespace qwen_basic_fake {
enum class Api { init, current, device, attribute, push, pop, module_load, module_unload,
                 function, function_load, launch, stream_create, synchronize,
                 stream_destroy, allocate, release, zero, handle_create, handle_destroy,
                 math_mode, pointer_mode, bind_stream, bind_workspace, gemm, none };
struct State {
  CUcontext current{reinterpret_cast<void*>(0x1000)}, previous{};
  std::array<unsigned, static_cast<std::size_t>(Api::none)> calls{};
  Api fail{Api::none};
  unsigned fail_at{1};
  int major{12}, minor{1}, sms{48};
  bool module_live{}, stream_live{}, memory_live{}, pending{}, handle_live{};
  CUfunction last_function{};
  CUstream last_stream{};
  std::array<std::uintptr_t, 4> arguments{};
  unsigned mode{}, threads{}, blocks{}, validation_tokens{};
  std::uintptr_t validation_input{}, validation_workspace{};
  std::size_t allocation_bytes{};
  int gemm_width{}, gemm_tokens{};
  std::array<bool, 1025> warmed_gate_tokens{};
  void* gemm_workspace{};
  const void* gemm_input{}, *gemm_weight{};
  void* gemm_output{};
  CUstream bound_stream{};
  void* bound_workspace{};
  unsigned count(Api api) const { return calls[static_cast<std::size_t>(api)]; }
  bool ok(Api api) { return ++calls[static_cast<std::size_t>(api)] != fail_at || fail != api; }
};
extern State state;
void reset();
} // namespace qwen_basic_fake
