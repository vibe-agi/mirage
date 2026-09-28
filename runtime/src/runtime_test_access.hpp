#pragma once

#include "mirage/package_runtime.hpp"
#include "runtime_state.hpp"

#include <memory>

namespace mirage::detail {

struct RuntimeTestAccess {
  static std::shared_ptr<RuntimeState> state(PackageRuntime& runtime) {
    return runtime.state_;
  }
};

}  // namespace mirage::detail
