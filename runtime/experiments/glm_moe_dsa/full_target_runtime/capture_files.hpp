#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

#include <nlohmann/json_fwd.hpp>

namespace mirage::experiments::full_target_runtime {
using Json = nlohmann::json;

// Private F6 diagnostic admission for the four explicitly pinned published
// control files. This does not replace production Local Binding validation and
// never reads weight packs, source checkpoints, or Oracle payloads.
[[nodiscard]] Json load_capture_plan(const std::filesystem::path& activation);
// Explicit caller-approved Activation identity; all other fixed pins remain.
[[nodiscard]] Json load_capture_plan(const std::filesystem::path& activation,
                                    std::string_view expected_activation_sha256);

// Single writer, after the caller has completed/drained the real step. No CUDA
// or launch-time I/O. Writes diagnostic bytes only, never numerical acceptance.
// Raw budget: <=128 * 16 MiB (2 GiB). Metadata adds <=129 * 2 MiB (258 MiB).
class CaptureFiles final {
 public:
  CaptureFiles(const std::filesystem::path& directory, std::size_t frame_bytes,
               std::size_t maximum_frames, const Json& layout_metadata);
  ~CaptureFiles();
  CaptureFiles(const CaptureFiles&) = delete;
  CaptureFiles& operator=(const CaptureFiles&) = delete;

  // Ordinals are continuous from zero. Argument errors leave the next ordinal
  // retryable; actual I/O failure preserves partial evidence and poisons writes.
  void write_frame(std::size_t ordinal, std::span<const std::byte> exact_frame,
                   const Json& actual_step_metadata);
  [[nodiscard]] std::size_t completed_frames() const noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};
}  // namespace mirage::experiments::full_target_runtime
