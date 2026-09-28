#pragma once

#include "transport.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace mirage::experiments::glm_moe_dsa::dual_node {

// Worker-only native shared-Expert execution over an offline CUDA-ready pack.
// Activation validates/hashes/uploads once; execution performs no file access,
// hash, allocation, JIT, repack, Python, Torch, or vLLM call. begin/complete
// allow the caller's independent routed stream to run between enqueue and join.
class SharedWorkerExecutor final {
 public:
  SharedWorkerExecutor(
      const std::filesystem::path& package_root,
      const expert_transport::Digest& receipt_sha256,
      const std::filesystem::path& w13_bundle_root,
      const std::filesystem::path& w2_bundle_root,
      std::span<const std::uint32_t> allowed_layers);
  ~SharedWorkerExecutor();
  SharedWorkerExecutor(const SharedWorkerExecutor&) = delete;
  SharedWorkerExecutor& operator=(const SharedWorkerExecutor&) = delete;

  void begin(std::uint32_t layer, std::span<const std::byte> hidden,
             const std::atomic_bool& cancelled);
  void complete(std::span<std::byte> output,
                const std::atomic_bool& cancelled);
  void cancel() noexcept;
  void execute(std::uint32_t layer, std::span<const std::byte> hidden,
               std::span<std::byte> output,
               const std::atomic_bool& cancelled);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
