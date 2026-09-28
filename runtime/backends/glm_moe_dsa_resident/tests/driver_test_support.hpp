#pragma once

#include "mirage/backends/deepgemm_aot/driver_bundle.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace shared_test {

struct Launch final {
  std::string role;
  std::array<std::uintptr_t, 3> pointers{};
  unsigned blocks{};
  void* stream{};
};

struct State final {
  void* context{reinterpret_cast<void*>(0x1000)};
  void* saved_context{};
  int major{12};
  int minor{1};
  int sms{48};
  int driver{13000};
  int init_calls{};
  int loaded_modules{};
  int unloaded_modules{};
  int children{};
  int load_attempts{};
  int function_attempts{};
  int file_reads{};
  int fail_load_at{-1};
  int fail_function_at{-1};
  int fail_launch_at{-1};
  bool bad_child{};
  bool fail_second_child{};
  bool fail_context_push{};
  std::vector<Launch> launches;
  std::vector<mirage::backends::deepgemm_aot::OperandM1ProjectionLaunch> projections;
  std::vector<std::string> activated_paths;
};

State& state();
void reset();
bool record(Launch launch);

}  // namespace shared_test
