#pragma once

#include "activated_model.hpp"
#include "runtime_ports.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::model_runtime_candidate {

enum class ModelRuntimeErrorCode : std::uint8_t {
  invalid_plan,
  unsupported_plugin,
  resource_exhausted,
  unavailable_expert,
  invalid_route,
  io_failure,
  stale_generation,
  launch_failure,
  cancelled,
  position_overflow,
  poisoned_session,
  shutting_down,
};

class ModelRuntimeError final : public std::runtime_error {
 public:
  ModelRuntimeError(ModelRuntimeErrorCode code, std::string message);
  [[nodiscard]] ModelRuntimeErrorCode code() const noexcept { return code_; }

 private:
  ModelRuntimeErrorCode code_;
};

struct BufferView {
  void* device{nullptr};
  void* host{nullptr};
  std::size_t bytes{0};
  ScalarType dtype{ScalarType::unknown};
  std::uint32_t rank{0};
  std::int64_t shape[4]{};
  std::int64_t element_strides[4]{};
};

struct ModelRuntimeSnapshot {
  std::size_t max_sessions{0};
  std::size_t active_sessions{0};
  std::size_t reserved_session_bytes{0};
  std::uint64_t successful_steps{0};
  std::uint64_t failed_steps{0};
  std::uint64_t cancellations{0};
  bool shutting_down{false};
};

struct ModelSessionSnapshot {
  std::uint64_t position{0};
  std::size_t reserved_bytes{0};
  bool cancelled{false};
  bool poisoned{false};
  // The already-admitted Plan limit, not a caller-supplied generation budget.
  // Zero denotes an empty/moved-from session. Reading it requires no Plan parser.
  std::uint64_t max_positions{0};
};

namespace detail {
struct ModelRuntimeState;
}

class ModelSession;

// Candidate deep module interface. ActivatedModel is produced by a future
// native activation adapter after portable and local package verification.
class ModelRuntime final {
 public:
  static std::unique_ptr<ModelRuntime> activate(
      ActivatedModel model, KernelRegistry& kernels,
      std::shared_ptr<ExecutionPlatform> platform,
      std::vector<std::shared_ptr<ExpertStorePort>> expert_stores);

  ~ModelRuntime();
  ModelRuntime(const ModelRuntime&) = delete;
  ModelRuntime& operator=(const ModelRuntime&) = delete;
  ModelRuntime(ModelRuntime&&) = delete;
  ModelRuntime& operator=(ModelRuntime&&) = delete;

  [[nodiscard]] ModelSession open_session();
  [[nodiscard]] ModelRuntimeSnapshot snapshot() const noexcept;
  void shutdown() noexcept;

 private:
  explicit ModelRuntime(std::shared_ptr<detail::ModelRuntimeState> state) noexcept;
  std::shared_ptr<detail::ModelRuntimeState> state_;

  friend class ModelSession;
};

class ModelSession final {
 public:
  ModelSession() noexcept = default;
  ~ModelSession() noexcept;
  ModelSession(const ModelSession&) = delete;
  ModelSession& operator=(const ModelSession&) = delete;
  ModelSession(ModelSession&& other) noexcept;
  ModelSession& operator=(ModelSession&& other) noexcept;

  [[nodiscard]] std::size_t input_count() const noexcept;
  [[nodiscard]] BufferView input(std::size_t ordinal) const;
  [[nodiscard]] std::size_t output_count() const noexcept;
  [[nodiscard]] BufferView output(std::size_t ordinal) const;

  void run(std::size_t tokens);
  // Run the same stateful Plan prefix without its terminal output-only nodes.
  // The skipped suffix is derived from validated Plan storage, per Session.
  [[nodiscard]] bool supports_state_only() const noexcept;
  void run_state_only(std::size_t tokens);
  // Optional T1 native graph preparation before inference. Same Plan/Plugins,
  // stable private cursor, no position commit or model step during capture.
  // Requires every Resident kernel to admit device_position and every Expert
  // node to have a prepared device route. Ordinary T>1 uses the normal Plan.
  // Explicit pre-inference allocation: a separate U64 cursor plus opaque
  // platform Graph ownership, outside reserved_bytes (the original Plan's
  // preallocated session payload). Caller must reserve/observe this overhead;
  // the API does not claim a complete Driver/physical memory ledger.
  void prepare_device_graph();
  void cancel() noexcept;
  void reset();
  [[nodiscard]] ModelSessionSnapshot snapshot() const noexcept;

 private:
  ModelSession(std::shared_ptr<detail::ModelRuntimeState> state,
               std::size_t slot) noexcept;
  void run_impl(std::size_t tokens, bool state_only);
  void close() noexcept;

  std::shared_ptr<detail::ModelRuntimeState> state_;
  std::size_t slot_{0};

  friend class ModelRuntime;
};

}  // namespace mirage::model_runtime_candidate
