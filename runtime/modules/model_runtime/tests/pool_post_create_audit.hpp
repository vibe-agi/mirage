#pragma once

#include <cstddef>
#include <memory>
#include <string_view>
#include <nlohmann/json_fwd.hpp>

namespace mirage::experiments::pool_post_create {

// Private, single-activation experiment. All wrapped calls and context callbacks
// must have completed before finish/destruction. The caller, not this observer,
// owns the Runtime/Registry and must destroy them before finish. No CUDA or
// process-wide allocation accounting is implied by this direct-call ledger.
class Audit {
 public:
  explicit Audit(std::string_view mode);
  ~Audit();
  Audit(const Audit&) = delete;
  Audit& operator=(const Audit&) = delete;
  void pool_created(std::size_t ordinal, void* context) noexcept;
  void pool_destroyed(std::size_t ordinal, void* context) noexcept;
  bool injected() const noexcept;
  nlohmann::json finish();

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace mirage::experiments::pool_post_create
